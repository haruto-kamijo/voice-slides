# 声でスライドを動かす部品：発話の切り出し（VAD）・音声認識（mlx-whisper）・台本の読み終わり判定
import os
import re
import time

import numpy as np

os.environ.setdefault("HF_HOME", os.path.expanduser("~/Playground/_shared/models/hf"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

RATE = 16000
FRAME = 480  # 30ms
STT_MODEL = "mlx-community/whisper-large-v3-turbo"


class Segmenter:
    """音量で発話を切り出す。無音が silence_s 続くか max_s を超えたら1区切りとして返す。
    最初の calib_s 秒で周りの雑音の大きさを測り、その ratio 倍を「声」とみなす"""

    def __init__(self, silence_s=0.6, max_s=8.0, min_s=0.4, ratio=3.0, calib_s=1.0):
        self.silence_n = int(silence_s * RATE / FRAME)
        self.max_n = int(max_s * RATE / FRAME)
        self.min_n = int(min_s * RATE / FRAME)
        self.ratio, self.calib_n = ratio, int(calib_s * RATE / FRAME)
        self.noise, self.calib = [], True
        self.buf, self.voiced, self.quiet = [], 0, 0
        self.pending = np.zeros(0, dtype=np.float32)

    def feed(self, samples):
        """samples: float32 mono 16kHz。区切れた発話を (audio, ended_by_silence) のリストで返す"""
        out = []
        self.pending = np.concatenate([self.pending, samples])
        while len(self.pending) >= FRAME:
            f, self.pending = self.pending[:FRAME], self.pending[FRAME:]
            rms = float(np.sqrt(np.mean(f * f)) + 1e-9)
            if self.calib:
                self.noise.append(rms)
                if len(self.noise) >= self.calib_n:
                    self.th = max(np.median(self.noise) * self.ratio, 0.004)
                    self.calib = False
                continue
            speech = rms > self.th
            if self.buf or speech:
                self.buf.append(f)
                self.voiced += speech
                self.quiet = 0 if speech else self.quiet + 1
                if self.quiet >= self.silence_n or len(self.buf) >= self.max_n:
                    by_silence = self.quiet >= self.silence_n
                    if self.voiced >= self.min_n:
                        out.append((np.concatenate(self.buf), by_silence))
                    self.buf, self.voiced, self.quiet = [], 0, 0
        return out


class HaasSTT:
    """音声認識を speech.cpp の Haas-ja-v1.0（127.0.0.1:8767、OpenAI 互換の口）で行う。1 発話 20ms 前後（Mac の GPU）。
    keywords（スライドの題名・拡大できるものの名前など）を渡すと当たりやすくなる（HTTP では keywords[] に 1 語ずつ）"""

    def __init__(self, url="http://127.0.0.1:8767", keywords=()):
        self.url, self.keywords = url.rstrip("/"), [k for k in keywords if k]

    def __call__(self, audio, prompt=None):
        import io, uuid, wave as _wave
        t0 = time.time()
        buf = io.BytesIO()
        with _wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        b = uuid.uuid4().hex
        fields = [("model", "Haas-ja-v1.0"), ("language", "ja"), ("response_format", "json")] + [("keywords[]", k) for k in self.keywords]
        body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in fields)
        body += f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode() + buf.getvalue() + f"\r\n--{b}--\r\n".encode()
        req = _ur.Request(self.url + "/v1/audio/transcriptions", body, {"Content-Type": f"multipart/form-data; boundary={b}"})
        with _ur.urlopen(req, timeout=10) as r:
            text = _json.load(r)["text"].strip()
        text = REPEAT.sub(r"\1", text)
        return ("" if HALLU.search(text) else text), time.time() - t0


# 無音や雑音で whisper がよく作る文
HALLU = re.compile(r"ご視聴ありがとうございました|チャンネル登録|字幕|^\W*$")
# 同じ字（か8字までの並び）を延々と繰り返す聞き取り（「停止つつつつ…」「お気に入りのお気に入りの…」が出た、2026-10-29）。10回以上続いたら1つにする（数字の 0 の並びは残す）
REPEAT = re.compile(r"(.{1,8}?)\1{9,}")


class STT:
    def __init__(self, model=STT_MODEL):
        import mlx_whisper
        self.mw, self.model = mlx_whisper, model
        self.mw.transcribe(np.zeros(RATE, dtype=np.float32), path_or_hf_repo=model, language="ja")  # 読み込みと暖機

    def __call__(self, audio, prompt=None):
        t0 = time.time()
        r = self.mw.transcribe(audio, path_or_hf_repo=self.model, language="ja", initial_prompt=prompt,
                               condition_on_previous_text=False, temperature=0.0)
        text = REPEAT.sub(r"\1", r["text"].strip())
        return ("" if HALLU.search(text) else text), time.time() - t0


_KATA = str.maketrans({chr(c): chr(c - 0x60) for c in range(0x30A1, 0x30F7)})   # カタカナ → ひらがな（「レンガ」と「れんが」をそろえる）


def _norm(s):
    s = s.translate(str.maketrans("０１２３４５６７８９．，", "0123456789.,")).translate(_KATA)
    return re.sub(r"[\s、。，,．・「」『』（）()：:！!？?〜ー—-]", "", s)


def bigrams(s):
    s = _norm(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


class Tracker:
    """今のステップの台本を、話した内容がどれだけ覆ったか（文字の2つ組の再現率）で読み終わりを判定する"""

    def __init__(self, threshold=0.5, last_threshold=0.6):
        self.threshold, self.last_threshold = threshold, last_threshold
        self.key, self.target, self.last, self.heard = None, set(), set(), set()

    def enter(self, key, text):
        sents = [s for s in re.split(r"(?<=[。！？])", text or "") if s.strip()]
        self.key, self.target, self.heard = key, bigrams(text or ""), set()
        self.last = bigrams(sents[-1]) if sents else set()

    def add(self, text):
        self.heard |= bigrams(text)
        return self.coverage()

    def coverage(self):
        return len(self.target & self.heard) / len(self.target) if self.target else 0.0

    def last_coverage(self):
        return len(self.last & self.heard) / len(self.last) if self.last else 0.0

    def done(self):
        """全体の threshold 以上を話し、かつ最後の文の last_threshold 以上を話した（＝言い終えた）"""
        return bool(self.target) and self.coverage() >= self.threshold and self.last_coverage() >= self.last_threshold


# ---- 言い換えに強い判定（2026-10-28 追加）。文字の重なり（Tracker）は台本どおりなら 14/14 だが、言い換えると 2/11 だった
import json as _json
import urllib.request as _ur

# 判定の埋め込み：VOICE_SLIDES_EMBED=ruri で Ruri v3（ruri_server.py、8769）、既定は LFM2.5-Embedding-350M（llama-server --embeddings、8092）。
# モデルで cos の出方が違う（Ruri は関係ない文どうしでも 0.7 台）ので、基準もモデルごとに持つ（2026-11-08 に本番の記録・台本・言い換え・雑談で合わせた）
EMBED_KIND = os.environ.get("VOICE_SLIDES_EMBED", "lfm")
EMB_URL = {"lfm": "http://localhost:8092/v1/embeddings", "ruri": "http://localhost:8769/v1/embeddings"}[EMBED_KIND]
TH = {
    #       情報を話した  つないだ窓  最後の文の終わり  追いつき（次の枚 ≥ tau+add・今より margin 上）  台本に近い発話は命令にしない  質疑で中身から枚を選ぶ（≥・2 番目との差）
    "lfm":  dict(tau=0.42, concat=0.50, tail=0.50, next_add=0.08, next_margin=0.10, script=0.60, page=0.30, page_margin=0.10),
    "ruri": dict(tau=0.87, concat=0.90, tail=0.90, next_add=0.04, next_margin=0.04, script=0.92, page=0.80, page_margin=0.03),
}[EMBED_KIND]
LLM_URL = "http://localhost:8091/v1/chat/completions"


def _sents(text):
    return [s.strip() for s in re.split(r"(?<=[。！？])", text or "") if s.strip()]


def embed(texts, prefix):
    body = _json.dumps({"input": [prefix + t for t in texts]}).encode()
    with _ur.urlopen(_ur.Request(EMB_URL, body, {"Content-Type": "application/json"})) as r:
        v = np.array([d["embedding"] for d in _json.load(r)["data"]])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class SemTracker:
    """台本の各文が、話した内容のどれかと意味で近ければ（cos ≥ tau）「話した」とみなす。
    最後の文を話し、かつ文の半分以上を話したら言い終わり。次のステップの文に強く当たったら、話が先に進んだとみなす"""

    def __init__(self, tau=None, share=0.5):
        self.tau, self.share = (TH["tau"] if tau is None else tau), share
        self.cache = {}

    def _doc(self, text):
        if text not in self.cache:
            ss = _sents(text)
            self.cache[text] = (ss, embed(ss, "document: ") if ss else np.zeros((0, 1)))
        return self.cache[text]

    def enter(self, key, text, next_text=None):
        self.key, self.text, self.next_text = key, text or "", next_text or ""
        self.sents, self.E = self._doc(self.text)
        self.covered = np.zeros(len(self.sents), dtype=bool)
        self.heard = []

    def add(self, text):
        """返り値：次のステップの話がもう始まっているなら True"""
        qs = _sents(text) or [text]
        Q = embed(qs, "query: ")
        self.heard.append(text)
        if len(self.sents):
            self.covered |= (Q @ self.E.T).max(axis=0) >= self.tau
        if self.next_text:
            ns, NE = self._doc(self.next_text)
            nxt = float((Q @ NE.T).max()) if len(ns) else 0.0
            cur = float((Q @ self.E.T).max()) if len(self.sents) else 0.0
            return nxt >= self.tau + TH["next_add"] and nxt > cur + TH["next_margin"]
        return False

    def near_script(self, text):
        """発話が今か次のステップの台本の文にどれだけ近いか（cos の最大）。台本を読んでいる発話を命令と取り違えないために使う。
        台本の文は自分のステップと比べて中央値 0.80・5% 点 0.57、命令はどのステップと比べても 0.49 以下だった（2026-10-29）"""
        Q = embed(_sents(text) or [text], "query: ")
        best = float((Q @ self.E.T).max()) if len(self.sents) else 0.0
        if self.next_text:
            ns, NE = self._doc(self.next_text)
            if len(ns):
                best = max(best, float((Q @ NE.T).max()))
        return best

    def coverage(self):
        return float(self.covered.mean()) if len(self.covered) else 0.0

    def last_coverage(self):
        return float(self.covered[-1]) if len(self.covered) else 0.0

    def done(self):
        return len(self.covered) > 0 and self.covered[-1] and self.coverage() >= self.share


class LLMJudge(SemTracker):
    """言い終わりの判定だけを LFM3 に任せる（台本と、そのステップで話した内容を見比べて、finished / not_yet を選ばせる）"""

    def done(self):
        if not self.heard:
            return False
        tools = [{"type": "function", "function": {"name": n, "description": d, "parameters": {"type": "object", "properties": {}}}}
                 for n, d in (("finished", "台本の内容を最後まで話し終えた"), ("not_yet", "まだ台本の途中で、話していない内容が残っている"))]
        body = {"messages": [
                    {"role": "system", "content": "発表者が、このステップの台本の内容を最後まで話し終えたかを判定する。言い回しが違っても、内容が同じなら話したとみなす。"},
                    {"role": "user", "content": f"台本：{self.text}\n\n話した内容：{''.join(self.heard)}"}],
                "tools": tools, "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 64}
        with _ur.urlopen(_ur.Request(LLM_URL, _json.dumps(body).encode(), {"Content-Type": "application/json"})) as r:
            m = _json.load(r)["choices"][0]["message"]
        calls = m.get("tool_calls") or []
        return bool(calls) and calls[0]["function"]["name"] == "finished"


# ---- 情報で見る判定（2026-10-29 追加）。本人の希望：一言一句でなく「説明するべき情報を全部話したら」送る
_KNUM = {c: i for i, c in enumerate("〇一二三四五六七八九")}


def _kanji_num(m):
    """漢数字（九千九百九十九まで）を算用数字にする。「三匹」→「3匹」"""
    s, total, cur = m.group(0), 0, 0
    for c in s:
        if c in _KNUM:
            cur = _KNUM[c]
        else:
            total += (cur or 1) * {"十": 10, "百": 100, "千": 1000}[c]; cur = 0
    return str(total + cur)


def numbers(text):
    """文の中の数（「2,400」「3.5」「三」）を正規化した集合"""
    t = text.translate(str.maketrans("０１２３４５６７８９．，", "0123456789.,"))
    t = re.sub(r"(\d+)\s*千(?!\d)", lambda m: str(int(m.group(1)) * 1000), t)   # 「3 千円」と「3000円」を同じにする
    t = re.sub(r"[〇一二三四五六七八九十百千]+", _kanji_num, t)
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", t)}


MARK = re.compile(r"\{mark:([^}|]+)[^}]*\}")


def units(text):
    """台本の1ステップを情報のまとまりに分ける：[(印の id か None, 文)]。
    {mark:ID} があればそこで区切る（印の後ろがその要素の説明）。印の中が長ければさらに文で区切る（id は最初の文に付ける）"""
    text = re.sub(r"\{(?!mark:)([^}|]*)\|[^}]*\}", r"\1", text or "").replace("{cue}", "")
    out, parts = [], MARK.split(text)
    # parts = [印の前, id1, 後ろ1, id2, 後ろ2, …]
    segs = [(None, parts[0])] + [(parts[j], parts[j + 1]) for j in range(1, len(parts) - 1, 2)]
    for mid, seg in segs:
        for j, s in enumerate(_sents(seg)):
            out.append((mid if j == 0 else None, s))
    return out


class InfoTracker(SemTracker):
    """台本の情報のまとまり（文か {mark} の区切り）ごとに、話したかを見る。順番は問わない。
    まとまりを話したとみなす条件：意味が近い（直前の発話か、続く2発話をつないだものと cos ≥ tau）か、文字の2つ組が half 以上重なる。
    そのうえで、まとまりの中の数がそのステップで話した内容に出ていること（2つ以上なら半分以上）。全部のまとまりを話し、黙ったら送る"""

    def __init__(self, tau=None, half=0.5):
        super().__init__(tau=TH["tau"] if tau is None else tau)
        self.half = half

    def enter(self, key, text, next_text=None):
        self.key, self.text, self.next_text = key, text or "", next_text or ""
        self.units = units(self.text)
        self.sents = [u for _, u in self.units]
        self.marks = [m for m, _ in self.units]
        self.E = embed(self.sents, "document: ") if self.sents else np.zeros((0, 1))
        self.nums = [numbers(u) for u in self.sents]
        self.grams = [bigrams(u) for u in self.sents]
        self.covered = np.zeros(len(self.sents), dtype=bool)
        self.heard, self.new_marks = [], []
        self.cue_idx = []

    def set_cues(self, cues):
        """[合図] の文（pages.parse_notes）。そのまとまりは、判定モデルや意味の近さでは埋めず、文字で確かめる"""
        nc = [_norm(c) for c in cues if c]
        self.cue_idx = [j for j, u in enumerate(self.sents) if any(c and (c in _norm(u) or _norm(u) in c) for c in nc)]

    CUE_SHARE = 0.7
    CONCAT_TAU = TH["concat"]
    TAIL_SHARE, TAIL_TAU = 0.4, TH["tail"]

    def _check_tail(self, before, text):
        """最後の文は、文の終わり（後ろの 4 割）まで言ったときだけ「話した」にする。途中まで言ったところで、2 つ組の半分や意味の近さで
        埋まって送っていた（2026-11-08 本番：「ほかにもパンフレットづくりなどの手立てを用意し」で 6 枚目を送った）。
        終わりの部分が直前 2 回の発話の文字に 4 割出ているか、今の発話と意味が近い（cos ≥ 0.5）ときだけ。短い文（12 字未満）は見ない"""
        j = len(self.sents) - 1
        if j < 0 or before[j] or not self.covered[j] or j in self.cue_idx:
            return
        core_ = re.sub(r"[、。「」『』\s]", "", self.sents[j])
        if len(core_) < 12:
            return
        tail = core_[-max(6, len(core_) * 2 // 5):]
        g = bigrams(tail)
        recent = "".join(self.heard[-2:])
        if g and len(g & bigrams(recent)) / len(g) >= self.TAIL_SHARE:
            return
        if float((embed([text], "query: ") @ embed([tail], "document: ").T).max()) >= self.TAIL_TAU:
            return
        self.covered[j] = False

    def cue_pending(self):
        """[合図] の文がまだ言われていない（その枚から自動では出ない）"""
        return any(not self.covered[j] for j in self.cue_idx)

    def _apply_cues(self, before):
        """合図のまとまりは、直前の 2 回の発話の文字に、その文の文字の 2 つ組が 7 割以上出たときだけ「話した」にする"""
        if not self.cue_idx:
            return
        heard = bigrams("".join(self.heard[-2:]))
        for j in self.cue_idx:
            g = bigrams(self.sents[j])
            said = bool(g) and len(g & heard) / len(g) >= self.CUE_SHARE
            self.covered[j] = before[j] or said

    def _doc(self, text):   # 次のステップも同じ区切りで比べる
        if text not in self.cache:
            ss = [u for _, u in units(text)]
            self.cache[text] = (ss, embed(ss, "document: ") if ss else np.zeros((0, 1)))
        return self.cache[text]

    def add(self, text, clip=None):
        self.heard.append(text)
        windows = [text] + ([self.heard[-2] + text] if len(self.heard) > 1 else [])
        # 1 回の発話で何文か続けて話したときのために、「。」で区切ったかけらも 1 つの窓にする
        pieces = [x for x in re.split(r"(?<=[。！？])", text) if len(x.strip()) >= 4]
        windows += pieces if len(pieces) > 1 else []
        Q = embed(windows, "query: ")
        heard_all, heard_nums, heard_grams = "".join(self.heard), numbers("".join(self.heard)), bigrams("".join(self.heard))
        before = self.covered.copy()
        if len(self.sents):
            # 意味の近さで埋めるのは、窓ごとにいちばん近い 1 文だけ（2026-11-05 本番の練習で、表紙の
            # 1 つの発話が自分の文 0.64 と、まだ話していない次の文 0.52 の両方を埋めて早く送った）
            S = Q @ self.E.T
            if len(windows) > 1 and len(self.heard) > 1:
                # 直前の発話とつないだ窓は、別々の短い発話（名前だけの一言＋「皆さん、こんにちは。」）が別の文に 0.47 で当たった
                # （2026-11-08、本番の練習の表紙）。つないだ窓だけ基準を CONCAT_TAU に上げる（下げた分を引いておく）
                S[1] -= self.CONCAT_TAU - self.tau
            sim = np.where(S == S.max(axis=1, keepdims=True), S, -1).max(axis=0)
            for j in range(len(self.sents)):
                g = self.grams[j]
                near = sim[j] >= self.tau or (g and len(g & heard_grams) / len(g) >= self.half)
                # 数は全部そろうこと。2つ以上あるときは半分以上でよい（「2 万円」が「にまん延」になって止まった、2026-10-29）
                need = self.nums[j]
                if near and (need <= heard_nums or (len(need) > 1 and 2 * len(need & heard_nums) >= len(need))):
                    self.covered[j] = True
        self._apply_cues(before)
        self._check_tail(before, text)
        self.new_marks = [self.marks[j] for j in np.flatnonzero(self.covered & ~before) if self.marks[j]]
        if self.next_text and not self.cue_pending():
            ns, NE = self._doc(self.next_text)
            nxt = float((Q[:1] @ NE.T).max()) if len(ns) else 0.0
            cur = float((Q[:1] @ self.E.T).max()) if len(self.sents) else 0.0
            return nxt >= self.tau + TH["next_add"] and nxt > cur + TH["next_margin"]
        return False

    def missing(self):
        """まだ話していないまとまり（記録に出す）"""
        return [u for u, c in zip(self.sents, self.covered) if not c]

    def done(self):
        return len(self.covered) > 0 and bool(self.covered.all())


# ---- d1-Omni-2B で見る判定（2026-10-29 追加）。文字起こしを通さず、発話の音声のまま「この情報を話したか」を聞く（d1_server.py、8093）
import base64 as _b64

D1_URL = "http://localhost:8093/judge"


def d1_judge(clips, units, nxt=()):
    body = {"clips": [_b64.b64encode((np.clip(c, -1, 1) * 32767).astype(np.int16).tobytes()).decode() for c in clips],
            "units": list(units), "next": list(nxt)}
    with _ur.urlopen(_ur.Request(D1_URL, _json.dumps(body).encode(), {"Content-Type": "application/json"})) as r:
        return _json.load(r)


class D1Tracker(InfoTracker):
    """情報のまとまり（InfoTracker と同じ区切り）ごとに、発話の音声を d1 に聞いて P(話した) ≥ th なら話したとみなす。
    まだ話していないまとまりのうち、直前の発話でも少し当たっていた（P ≥ near）ものだけ、直前の発話とつないだ2本でもう一度聞く
    （まとまりを2回に分けて話したとき）。2026-10-29 のマイク試験で、台本と関係のない発話を20回ほど聞くうちに、つないだ聞き直しも含めて
    P が 0.43→0.47 と上がり、0.5 を超えて誤って送った。そのため th を 0.5 → 0.6 にし（say の声で話したときの最小 0.63・0.68、
    隣のステップの最大 0.52）、聞き直しを絞った。
    次のステップのまとまりに P ≥ th_next で当たり、今のステップより高ければ、話が先に進んだとみなす（追いつき）。
    文字（whisper）は命令の判定と、台本の文を命令と取り違えないための近さ（near_script）にだけ使う"""

    NEXT_TEXT_SHARE = 0.3   # 追いつきの文字の裏づけ：次の枚のまとまりの文字の 2 つ組のうち、発話に出ている割合

    def __init__(self, th=0.6, th_next=0.7, near=0.25):
        super().__init__()
        self.th, self.th_next, self.near = th, th_next, near

    def enter(self, key, text, next_text=None):
        super().enter(key, text, next_text)
        self.next_units = [u for _, u in units(self.next_text)] if self.next_text else []
        self.clips, self.p, self.ms, self.prevp = [], np.zeros(len(self.sents)), 0, None

    def add(self, text, clip=None):
        self.heard.append(text)
        self.new_marks = []
        if clip is None or not (self.sents or self.next_units):
            return False
        self.clips.append(clip)
        before = self.covered.copy()
        r = d1_judge([clip], self.sents, self.next_units)
        p, self.ms = np.array(r["mine"]), r["ms"]
        rest = [j for j in range(len(self.sents)) if not self.covered[j] and p[j] < self.th
                and self.prevp is not None and self.prevp[j] >= self.near]
        self.prevp = np.array(r["mine"])
        if rest and len(self.clips) > 1:
            r2 = d1_judge(self.clips[-2:], [self.sents[j] for j in rest])
            for j, q in zip(rest, r2["mine"]):
                p[j] = max(p[j], q)
            self.ms += r2["ms"]
        if len(self.sents):
            self.p = np.maximum(self.p, p)
            self.covered |= p >= self.th
        self._apply_cues(before)
        self.new_marks = [self.marks[j] for j in np.flatnonzero(self.covered & ~before) if self.marks[j]]
        if self.next_units and not self.cue_pending():
            nxt, cur = max(r["next"]), max(r["mine"]) if len(r["mine"]) else 0.0
            # 2026-11-04：d1 だけだと、実演中のアドリブ（「見えますか」「あ、失敗しました」）や今の枚の文にまで次の枚への当たりが出て、
            # 6-1 の試験で 20 回中 20 回、合図の前に 6-2 へ飛んだ。当たった次の枚のまとまりと、発話の文字が重なっていることも条件にする
            if nxt >= self.th_next and nxt > cur + 0.1:
                k = int(np.argmax(r["next"]))
                g = bigrams(self.next_units[k])
                return bool(g) and len(g & bigrams(text)) / len(g) >= self.NEXT_TEXT_SHARE
        return False
