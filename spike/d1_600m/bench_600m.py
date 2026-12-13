# d1-omni-600M（PyTorch、transformers）を、bench/d1 と同じ音声・同じ問い（その文を話したか／別の文を話したか）で測る。CPU と MPS
#   HF_HOME=~/Playground/_shared/models/hf ../../.venv-d1/bin/python bench_600m.py [cpu|mps] [d1-omni-600M|d1-Omni-2B]
import json, sys, time, wave
from pathlib import Path
import numpy as np, torch
from transformers import AutoModel
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
name = sys.argv[2] if len(sys.argv) > 2 else "d1-omni-600M"
STT = Path(__file__).resolve().parents[2] / "bench/stt"
refs = json.loads((STT / "refs.json").read_text(encoding="utf-8"))
items = [(f, r["text"]) for f, r in sorted(refs.items()) if r["kind"] == "script"]
t0 = time.time()
m = AutoModel.from_pretrained(f"LiquidAI/{name}", trust_remote_code=True, dtype=torch.float32 if dev == "cpu" else torch.bfloat16).to(dev)
print(f"{name} {dev} 読み込み {time.time() - t0:.0f}s", flush=True)
q = lambda t: {"type": "noul", "instructions": f"Did the speaker convey this information (the wording may differ): 「{t}」"}
rows = []
for k, (f, text) in enumerate([items[0]] + items):
    other = items[(k + 5) % len(items)][1]
    with wave.open(str(STT / "audio" / f)) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    t = time.time()
    if "600M" in name:   # 600M は audio= に 16kHz の int16 を渡す（2B は media=）
        res = m.system_one(None, {"own": q(text), "other": q(other)}, audio=(a * 32767).astype(np.int16))
    else:
        res = m.system_one(None, {"own": q(text), "other": q(other)}, media=[{"type": "audio", "audio": a, "sampling_rate": 16000}])
    out = res.get("answers", res) if isinstance(res, dict) else res
    pv = lambda x: x["noul"] if isinstance(x, dict) and "noul" in x else (x.get("p_yes", x.get("probability")) if isinstance(x, dict) else float(x))
    out = {"own": {"noul": pv(out["own"])}, "other": {"noul": pv(out["other"])}}
    if k == 0: print("返り値の形：", str(res)[:300], flush=True)
    dt = time.time() - t
    if k: rows.append((dt * 1000, out["own"]["noul"], out["other"]["noul"])); print(f"{f} {dt*1000:6.0f}ms P 自分 {out['own']['noul']:.2f}・別 {out['other']['noul']:.2f}", flush=True)
ms = sorted(r[0] for r in rows)
own, oth = [r[1] for r in rows], [r[2] for r in rows]
print(f"\n{name} {dev}: 中央値 {ms[len(ms)//2]:.0f}ms 90%点 {ms[int(len(ms)*.9)-1]:.0f}ms  P 自分 平均 {np.mean(own):.2f} 最小 {min(own):.2f}／別 平均 {np.mean(oth):.2f} 最大 {max(oth):.2f}  "
      f"@0.6 自分を落とす {sum(p < .6 for p in own)}/{len(own)}・別を拾う {sum(p >= .6 for p in oth)}/{len(oth)}")
