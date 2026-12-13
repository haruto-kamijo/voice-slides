# d1-Omni-2B（LFM3-Omni の判定専用版。音声＋状態＋問いを1回の計算で答え、文字起こしはしない）を、この PoC の2つの判定に当ててみる。
#   1. 命令：1発話の音声が「次・前・飛ぶ・暗く・なし」のどれか（台本の文67件＋命令32件。router_eval.py と同じ文）
#   2. 情報を話したか：1ステップの音声（台本どおり・言い換え）に対し、そのステップの情報のまとまりと、次のステップのまとまりを「話したか」と聞く
# 音声は macOS の say（Kyoko）で作る（cache/d1/ に置く）。モデルは transformers で動かす（trust_remote_code。LiquidAI の公式リポジトリのコード）
#   VOICE_SLIDES_EVAL_DECK=デッキのフォルダ .venv-d1/bin/python d1_probe.py [cmd|info|all]
#   （.venv-d1 は d1 専用の環境：uv venv -p 3.11 .venv-d1 && VIRTUAL_ENV=.venv-d1 uv pip install torch==2.14.1 torchvision transformers==5.21.0 pillow numpy）
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

import narration
from core import units

HERE = Path(__file__).parent
CACHE = HERE / "cache/d1"
CACHE.mkdir(parents=True, exist_ok=True)
if not os.environ.get("VOICE_SLIDES_EVAL_DECK"):
    sys.exit("当時のデッキを VOICE_SLIDES_EVAL_DECK で指定してください。")
DECK = Path(os.environ["VOICE_SLIDES_EVAL_DECK"]).expanduser()
slides = narration.load(DECK / "narration.md")
titles = [s["title"] for s in slides]


def literal(path, name):
    """ほかのスクリプトの一覧（命令の言い回し・言い換え）を、そのスクリプトを動かさずに読む"""
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)


def tts(text):
    p = CACHE / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
    if not p.exists():
        subprocess.run(["say", "-v", "Kyoko", "-r", "210", "-o", str(p), "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def load_model():
    import torch
    from transformers import AutoModel
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t0 = time.time()
    m = AutoModel.from_pretrained("LiquidAI/d1-Omni-2B", trust_remote_code=True, dtype=torch.bfloat16 if dev != "cpu" else torch.float32).to(dev)
    print(f"読み込み {time.time() - t0:.0f}s（{dev}）", flush=True)
    return m


def ask(model, state, questions, clip):
    t0 = time.time()
    out = model.system_one(state, questions, media=[{"type": "audio", "audio": clip, "sampling_rate": 16000}])
    return out["answers"], time.time() - t0


CMD_Q = {
    "cmd": {"type": "choice", "instructions": "The recording is one utterance by a presenter giving a slide talk. Is the presenter asking the slide operator to do something, and what?",
            "criteria": {"none": "No request: the presenter is just presenting the content of the talk",
                         "next": "Asks to go forward to the next slide or page",
                         "prev": "Asks to go back to the previous slide or page",
                         "goto": "Asks to show a specific slide by its topic or number",
                         "blackout": "Asks to darken, blank, or restore the screen"}},
}


def run_cmd(model):
    commands = literal(HERE / "router_eval.py", "COMMANDS") + literal(HERE / "router_eval.py", "HOLDOUT")
    negatives = [s for sl in slides for t in sl["steps"].values() for s in narration.sentences(t)]
    q = dict(CMD_Q, target={"type": "choice", "instructions": "If the presenter asks for a specific slide, which one?",
                            "criteria": {str(i + 1): t for i, t in enumerate(titles)}})
    state = {"slides": titles}
    fp, ok, bad, dts = [], 0, [], []
    for s in negatives:
        a, dt = ask(model, state, q, tts(s)); dts.append(dt)
        if a["cmd"]["choice"] != "none":
            fp.append((s, a["cmd"]["choice"], round(a["cmd"]["confidence"], 2)))
    for text, cmd, slide in commands:
        a, dt = ask(model, state, q, tts(text)); dts.append(dt)
        good = a["cmd"]["choice"] == cmd and (slide is None or a["target"]["choice"] == str(slide))
        ok += good
        if not good:
            bad.append((text, cmd, slide, a["cmd"]["choice"], a["target"]["choice"], round(a["cmd"]["confidence"], 2)))
    print(f"\n[命令] 1発話 {np.median(dts) * 1000:.0f}ms（中央値）")
    print(f"台本の文を命令と取り違え：{len(fp)}/{len(negatives)}")
    for x in fp: print("  ✗", *x)
    print(f"命令を正しく（行き先も）：{ok}/{len(commands)}")
    for x in bad: print("  ✗", *x)


def run_info(model):
    para = literal(HERE / "sim.py", "PARA")
    steps = [(str(i), k, t) for i, s in enumerate(slides[:4]) for k, t in s["steps"].items()]
    rows = []   # (読み方, 正解, P(yes))
    dts = []
    for n, (i, k, t) in enumerate(steps):
        nxt = steps[n + 1][2] if n + 1 < len(steps) else None
        mine = [u for _, u in units(t)]
        other = [u for _, u in units(nxt)] if nxt else []
        q = {f"m{j}": {"type": "noul", "instructions": f"Did the speaker convey this information (the wording may differ): 「{u}」"} for j, u in enumerate(mine)}
        q |= {f"o{j}": {"type": "noul", "instructions": f"Did the speaker convey this information (the wording may differ): 「{u}」"} for j, u in enumerate(other)}
        for how, spoken in (("台本どおり", t), ("言い換え", para.get((i, k)))):
            if not spoken:
                continue
            a, dt = ask(model, None, q, tts(spoken)); dts.append(dt)
            rows += [(how, True, a[f"m{j}"]["noul"]) for j in range(len(mine))]
            rows += [(how, False, a[f"o{j}"]["noul"]) for j in range(len(other))]
    print(f"\n[情報を話したか] 1ステップ {np.median(dts) * 1000:.0f}ms（中央値）")
    for how in ("台本どおり", "言い換え"):
        pos = [p for h, y, p in rows if h == how and y]
        neg = [p for h, y, p in rows if h == how and not y]
        print(f"{how}：話した {len(pos)} 件 P(yes) 中央値 {np.median(pos):.2f}・最小 {min(pos):.2f}／隣のステップ {len(neg)} 件 中央値 {np.median(neg):.2f}・最大 {max(neg):.2f}")
        for th in (0.5, 0.7):
            print(f"   しきい値 {th}：話したのに no {sum(p < th for p in pos)}/{len(pos)}、話していないのに yes {sum(p >= th for p in neg)}/{len(neg)}")
    (CACHE / "info_rows.json").write_text(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    model = load_model()
    if what in ("cmd", "all"):
        run_cmd(model)
    if what in ("info", "all"):
        run_info(model)
