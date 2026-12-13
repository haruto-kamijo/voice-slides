# d1-Omni-2B（ONNX、torch なし）の速さを、実行の口（CPU・DirectML・WebGPU）ごとに測る。Mac・Windows 共通
#   python bench_d1.py --ep cpu        （onnxruntime）
#   python bench_d1.py --ep dml        （onnxruntime-directml。Windows のみ）
#   python bench_d1.py --ep webgpu     （onnxruntime-webgpu）
# 音声は ../stt/audio の台本の文 16 発話。1 回＝1 発話に「その文を話したか」「別の文を話したか」の 2 問（voice-slides の判定と同じ形）
# 測るもの：1 回の時間（中央値・90% 点。最初の 1 回は温め運転）、うち音声の符号化と判定、自分の文の P と別の文の P（答えが壊れていないかの確かめ）
# 結果は results/<機械の名前>.jsonl。python bench_d1.py --table で表
import argparse
import json
import os
import platform
import socket
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).parent
STT = HERE.parent / "stt"
RESULTS = HERE / "results"
EPS = {"cpu": ["CPUExecutionProvider"], "dml": ["DmlExecutionProvider", "CPUExecutionProvider"],
       "webgpu": ["WebGpuExecutionProvider", "CPUExecutionProvider"]}


def load(path):
    import numpy as np
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def bench(ep, threads):
    # WebGPU は q4f16 の判定部分と組にする（モデルの README）。CPU・DirectML は q4
    os.environ.setdefault("D1_DECODER", "decoder_q4f16" if ep == "webgpu" else "decoder_q4")
    import onnxruntime as ort
    import d1np
    t0 = time.time()
    e = d1np.D1Onnx(decoder=os.environ["D1_DECODER"], providers=EPS[ep])
    load_s = time.time() - t0
    used = e.dec.get_providers()
    print(f"読み込み {load_s:.1f}s  使われている口 {used}  onnxruntime {ort.__version__}", flush=True)
    refs = json.loads((STT / "refs.json").read_text(encoding="utf-8"))
    items = [(f, r["text"]) for f, r in sorted(refs.items()) if r["kind"] == "script"]
    rows = []
    for k, (f, text) in enumerate([items[0]] + items):
        other = items[(k + 5) % len(items)][1]
        clip = load(STT / "audio" / f)
        t = time.time()
        p_own, p_other = e.noul([clip], [text, other])
        dt = time.time() - t
        if k == 0:
            continue
        rows.append({"file": f, "ms": dt * 1000, "audio_ms": e.last_timing["audio"] * 1000, "decoder_ms": e.last_timing["decoder"] * 1000,
                     "tokens": e.last_timing["tokens"], "p_own": p_own, "p_other": p_other})
        print(f"{f} {dt * 1000:6.0f}ms（音声 {rows[-1]['audio_ms']:.0f}・判定 {rows[-1]['decoder_ms']:.0f}）P 自分 {p_own:.2f}・別 {p_other:.2f}", flush=True)
    ms = sorted(r["ms"] for r in rows)
    res = {"machine": socket.gethostname(), "os": f"{platform.system()} {platform.release()}", "ep": ep, "providers": used,
           "decoder": os.environ["D1_DECODER"], "ort": ort.__version__, "load_s": load_s, "n": len(rows),
           "ms_median": ms[len(ms) // 2], "ms_p90": ms[int(len(ms) * 0.9) - 1],
           "p_own_mean": sum(r["p_own"] for r in rows) / len(rows), "p_other_mean": sum(r["p_other"] for r in rows) / len(rows),
           "date": time.strftime("%Y-%m-%d %H:%M"), "rows": rows}
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"{res['machine']}.jsonl", "a", encoding="utf-8") as fp:
        fp.write(json.dumps(res, ensure_ascii=False) + "\n")
    table()


def table():
    print("\n| 機械 | 口 | 実際に使われた口 | 1回の中央値 | 90%点 | P 自分 | P 別 | 読み込み |\n|---|---|---|---|---|---|---|---|")
    for p in sorted(RESULTS.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            print(f"| {r['machine']} | {r['ep']}（{r['decoder']}） | {r['providers'][0]} | {r['ms_median']:.0f}ms | {r['ms_p90']:.0f}ms | "
                  f"{r['p_own_mean']:.2f} | {r['p_other_mean']:.2f} | {r['load_s']:.0f}s |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", choices=list(EPS), default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    table() if a.table else bench(a.ep, a.threads)
