# d1-Omni-2B を torch なしで動かす：ONNX Runtime（decoder_q4 + audio_encoder）＋ numpy ＋ tokenizers（Rust のトークナイザーの Python 版）
# 行の組み立て・答えの読み方は、ONNX リポジトリの torch を使わない部品（d1code/：prompt.py など、写したまま）を使い、
# torch を使っている所（runner の行の詰め方・log-mel・media の展開・readouts）だけをここで numpy に書き直した。
#   e = D1Onnx(); e.noul([clip], ["文1", "文2"])  → [P(yes), ...]
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from d1code import prompt as pr
from d1code.calibration import Calibration
from d1code.media import Media

def _repo():
    """モデルの置き場：D1_ONNX_DIR があればそこ、なければ Hugging Face から必要なファイルだけ落とす（HF_HOME の下）"""
    if os.environ.get("D1_ONNX_DIR"):
        return Path(os.environ["D1_ONNX_DIR"])
    from huggingface_hub import snapshot_download
    return Path(snapshot_download("LiquidAI/d1-Omni-2B-ONNX", revision="2552a495cd0fc6d82f7911110f07bca7a05c11c6", allow_patterns=[
        "*.json", "LICENSE", "onnx/audio_encoder.onnx*", f"onnx/{os.environ.get('D1_DECODER', 'decoder_q4')}.onnx*"]))


REPO = _repo()


class _Added:
    def __init__(self, content, special):
        self.content, self.special = content, special


class Tok:
    """prompt.py が使う分だけの、transformers の tokenizer の代わり（encode・all_special_tokens・added_tokens_decoder・bos_token）"""

    def __init__(self, path: Path):
        self.t = Tokenizer.from_file(str(path / "tokenizer.json"))
        cfg = json.loads((path / "tokenizer_config.json").read_text())
        self.bos_token = cfg.get("bos_token")
        self.pad_token_id = self.t.token_to_id(cfg.get("pad_token") or "<|pad|>")
        added = json.loads((path / "tokenizer.json").read_text())["added_tokens"]
        self.added_tokens_decoder = {a["id"]: _Added(a["content"], a.get("special", False)) for a in added}
        self.all_special_tokens = [a["content"] for a in added if a.get("special")]
        self.d1_codes, self.d1_numbers, self.d1_prompt, self.d1_box_edges = 2, True, 1, "median"   # config.json の d1_*

    def encode(self, text, add_special_tokens=False):
        return self.t.encode(text, add_special_tokens=add_special_tokens).ids

    def convert_tokens_to_ids(self, s):
        return self.t.token_to_id(s)


# ---- log-mel（feature_extraction_lfm3_omni.py と同じ式。torch.stft(center=False)・周期的な Hann・slaney の mel）
def _hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    log = f >= 1000.0
    return np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), mel)


def _mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    f = 200.0 * m / 3.0
    log = m >= 15.0
    return np.where(log, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), f)


def mel_filters(n_freq=201, n_mels=128, sr=16000):
    """transformers.audio_utils.mel_filter_bank(..., norm="slaney", mel_scale="slaney") と同じ [n_freq, n_mels]"""
    fft_freqs = np.linspace(0, sr // 2, n_freq)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2)
    filt_freqs = _mel_to_hz(mel_pts)
    diff = np.diff(filt_freqs)
    slopes = filt_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0, np.minimum(down, up))
    enorm = 2.0 / (filt_freqs[2:n_mels + 2] - filt_freqs[:n_mels])
    return fb * enorm[None, :]


class LogMel:
    def __init__(self, n_fft=400, hop=160, n_mels=128, sr=16000, floor=-12.0, off=4.0, div=4.0, stride=8):
        self.n_fft, self.hop, self.floor, self.off, self.div, self.stride = n_fft, hop, floor, off, div, stride
        self.window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float64)   # torch.hann_window（periodic）
        self.fb = mel_filters(n_fft // 2 + 1, n_mels, sr)

    def pad_length(self, n):
        return self.n_fft if n < self.n_fft else n + (-(n - self.n_fft) % self.hop)

    def __call__(self, clip):
        x = np.asarray(clip, dtype=np.float32)
        x = np.pad(x, (0, self.pad_length(len(x)) - len(x)))
        frames = 1 + (len(x) - self.n_fft) // self.hop
        idx = np.arange(self.n_fft)[None, :] + self.hop * np.arange(frames)[:, None]
        spec = np.fft.rfft(x[idx].astype(np.float64) * self.window, axis=1)          # [frames, 201]
        power = (spec.real ** 2 + spec.imag ** 2)
        mel = np.log10(np.maximum(self.fb.T @ power.T, 1e-30)).clip(min=self.floor)  # [128, frames]
        return ((mel + self.off) / self.div).astype(np.float32)

    def tokens(self, frames):
        return -(frames // -self.stride)


def pack_set(tok, prefix, suffixes, header="", offsets=None):
    """attention.pack_set の写し（torch を使わない部分だけ）：ids・状態の長さ・各トークンの問い・各問いの答えの位置"""
    offsets = offsets or [[0] for _ in suffixes]
    ids = tok.encode(prefix + suffixes[0])
    state = len(ids) - len(tok.encode(suffixes[0]))
    question = [-1] * state + [1] * (len(ids) - state)
    ends = [[len(ids) - 1 + o for o in offsets[0]]]
    for k, suffix in enumerate(suffixes[1:], 2):
        own = tok.encode(header + suffix)
        ids, question = ids + own, question + [k] * len(own)
        ends.append([len(ids) - 1 + o for o in offsets[k - 1]])
    return ids, state, question, ends


class D1Onnx:
    def __init__(self, repo=REPO, decoder="decoder_q4", providers=("CPUExecutionProvider",), set_size=16, audio_providers=None):
        """WebGPU では README のとおり decoder_q4f16 と 32bit の audio_encoder を組にする"""
        self.tok = Tok(repo)
        self.cal = Calibration.load(repo / "calibration.json")
        self.mel = LogMel()
        self.set_size = set_size
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.time()
        self.audio = ort.InferenceSession(str(repo / "onnx/audio_encoder.onnx"), so, providers=list(audio_providers or providers))
        self.dec = ort.InferenceSession(str(repo / f"onnx/{decoder}.onnx"), so, providers=list(providers))
        self.load_s = time.time() - t0
        self.lead = pr.LEADS.get("lfm3_omni", "<think></think>")   # lfm3.py が登録する前置き（ここでは lfm3.py を読まないので同じ値を入れる）
        self.audio_id = self.tok.convert_tokens_to_ids("<|audio|>")

    def audio_markup(self, clip):
        """processing_lfm3_omni：<|vision_start|> + <|audio|>×N + <|vision_end|>（N = ceil(フレーム数 / 8)）と、その特徴量"""
        feats = self.mel(clip)
        n = self.mel.tokens(feats.shape[1])
        return "<|vision_start|>" + "<|audio|>" * n + "<|vision_end|>", feats, n

    def rows(self, state, questions, clips):
        """runner.SlotReader._sequences（set）の numpy 版。state=None で clips が状態の頭に並ぶ"""
        markups, feats = [], []
        for c in clips:
            m, f, _ = self.audio_markup(c)
            markups.append(m); feats.append(f)
        prefix = pr.prefix_text(self.tok, state, self.tok.bos_token, pr.DEFAULT_STATE_STYLE, pr.DEFAULT_SYSTEM, "".join(markups))
        layouts = [pr.suffix_layout(self.tok, q, self.lead, "desc") for q in questions]
        out = []
        for k in range(0, len(questions), self.set_size):
            part = layouts[k:k + self.set_size]
            ids, state_len, qids, ends = pack_set(self.tok, prefix, [t for t, _ in part], pr.question_header(self.tok, state),
                                                  [o for _, o in part])
            out.append((ids, qids, ends, k))
        return out, feats

    def probs(self, state, qdicts, clips):
        """各問いの選択肢の確率（noul は [P(yes), P(no)]）。timing は秒"""
        t0 = time.time()
        qs = [pr.as_question(q) for q in qdicts]
        rows, feats = self.rows(state, qs, clips)
        t1 = time.time()
        afeat = [self.audio.run(None, {"input_features": f[None]})[0] for f in feats]
        audio_features = np.concatenate(afeat) if afeat else np.zeros((0, 2048), np.float32)
        t2 = time.time()
        res = [None] * len(qs)
        empty = np.zeros((0, 2048), np.float32)
        for ids, qids, ends, k in rows:
            T = len(ids)
            n_audio = sum(1 for i in ids if i == self.audio_id)
            assert n_audio == audio_features.shape[0], (n_audio, audio_features.shape)
            slots = [e for group in ends for e in group]
            logits = self.dec.run(["logits"], {
                "input_ids": np.array([ids], np.int64), "attention_mask": np.ones((1, T), np.int64),
                "position_ids": np.arange(T, dtype=np.int64)[None], "image_features": empty, "video_features": empty,
                "audio_features": audio_features, "question_ids": np.array([qids], np.int64),
                "slot_positions": np.array(slots, np.int64)})[0].astype(np.float64)
            logz = logits - (logits.max(-1, keepdims=True) + np.log(np.exp(logits - logits.max(-1, keepdims=True)).sum(-1, keepdims=True)))
            at = 0
            for j, group in enumerate(ends):
                q = qs[k + j]
                # 1 問 1 スロット（noul・choice・score）。prompt.readout は logz に .tolist があれば readout_table で読む
                res[k + j] = pr.readout(self.tok, q, logz[at], None if pr.typed(q) else self.cal)
                at += len(group)
        t3 = time.time()
        self.last_timing = {"build": t1 - t0, "audio": t2 - t1, "decoder": t3 - t2, "tokens": sum(len(r[0]) for r in rows)}
        return res

    def noul(self, clips, texts, wording="Did the speaker convey this information (the wording may differ): 「{}」"):
        """d1_server.py の /judge と同じ問い"""
        qd = [{"type": "noul", "instructions": wording.format(t)} for t in texts]
        return [p[0] for p in self.probs(None, qd, clips)]
