# d1np.py（torch なし）の前処理が、公式の Python コード（torch・transformers 版）と同じかを確かめる。ここだけ torch を使う
#   ids（行の組み立て）・question_ids・答えの位置・log-mel 特徴量・mel のフィルター
#   HF_HOME=~/Playground/_shared/models/hf HF_HUB_OFFLINE=1 ../../.venv-d1/bin/python oracle_check.py
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import d1np

REPO = d1np.REPO
tmp = Path(tempfile.mkdtemp())
shutil.copytree(REPO, tmp / "d1ref", ignore=shutil.ignore_patterns("onnx", "*.onnx*"), symlinks=False)
(tmp / "d1ref" / "__init__.py").write_text("")
sys.path.insert(0, str(tmp))

from transformers import AutoProcessor, AutoTokenizer  # noqa: E402
from transformers.audio_utils import mel_filter_bank  # noqa: E402

import d1ref.lfm3  # noqa: E402,F401  LEADS を登録する
from d1ref import prompt as rp  # noqa: E402
from d1ref.runner import SlotReader  # noqa: E402

rng = np.random.default_rng(0)
clip = (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)
clip2 = (rng.standard_normal(16000 * 2 + 123) * 0.05).astype(np.float32)

# mel のフィルター
fb = mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0.0, max_frequency=8000,
                     sampling_rate=16000, norm="slaney", mel_scale="slaney")
print("mel filter max diff", float(np.abs(fb - d1np.mel_filters()).max()))

from d1ref.processing_lfm3_omni import Lfm3OmniProcessor  # noqa: E402
import d1ref.native_lfm3_omni  # noqa: E402,F401  画像・動画の処理器も登録される
proc = Lfm3OmniProcessor.from_pretrained(str(REPO))
tok = AutoTokenizer.from_pretrained(str(REPO))
ref = proc.feature_extractor(clip, sampling_rate=16000)["input_features"][0]
mine = d1np.LogMel()(clip)
print("log-mel shape", ref.shape, mine.shape, "max diff", float(np.abs(ref - mine).max()))

# 行の組み立て（set、state=None、音声 2 本、問い 3 つ）
r = SlotReader.__new__(SlotReader)
r.tokenizer, r.processor = tok, proc
tok.d1_codes, tok.d1_numbers, tok.d1_box_edges, tok.d1_prompt = 2, True, "median", 1
r.max_pixels, r.attention, r.set_size = 1638400, "set", 16
r.bos, r.lead, r.state_style, r.system, r.option_style = tok.bos_token, rp.default_lead("lfm3_omni", tok), rp.DEFAULT_STATE_STYLE, rp.DEFAULT_SYSTEM, "desc"
qd = [{"type": "noul", "instructions": f"Did the speaker convey this information (the wording may differ): 「{t}」"}
      for t in ["わらの家は、1 日・千円。", "木の家は、3 日・5 千円。", "れんがの家は、10 日・2 万円。"]]
qs = [rp.as_question(q) for q in qd]
media = [rp.as_media({"type": "audio", "audio": c, "sampling_rate": 16000}) for c in (clip, clip2)]
seqs = r._sequences([(None, qs, media)])
_, _, ids_ref, state_ref, q_ref, ends_ref, inputs = seqs[0]

e = d1np.D1Onnx.__new__(d1np.D1Onnx)
e.tok, e.mel, e.set_size, e.lead = d1np.Tok(REPO), d1np.LogMel(), 16, "<think></think>"
rows, feats = e.rows(None, [d1np.pr.as_question(q) for q in qd], [clip, clip2])
ids, qids, ends, _ = rows[0]
print("lead", repr(r.lead))
print("ids same", ids == list(ids_ref), len(ids), len(ids_ref))
print("question_ids same", qids == list(q_ref), "ends", ends, ends_ref)
f_ref = inputs["input_features"].numpy()
print("features", f_ref.shape, [f.shape for f in feats],
      "max diff", max(float(np.abs(f_ref[i, :, :f.shape[1]] - f).max()) for i, f in enumerate(feats)))
