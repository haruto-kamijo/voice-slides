# ONNX 版（torch なし）と PyTorch 版（d1_server.py、127.0.0.1:8093）の P(話した) を、同じ音声・同じ問いで並べる
# 設定は d1_probe.py の run_info と同じ：見本デッキ（pitch-fictional）の 4 枚 14 ステップ、say の声で「台本どおり」と「言い換え」、
# 各ステップの音声に、そのステップのまとまり（話した）と次のステップのまとまり（話していない）を聞く
#   ../../.venv-d1/bin/python compare.py [cpu|coreml]
import ast
import base64
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
POC = HERE.parent.parent
sys.path.insert(0, str(POC))
sys.path.insert(0, str(HERE))
import narration  # noqa: E402
from core import units  # noqa: E402  （core は numpy と標準ライブラリだけを読み込む）

import d1np  # noqa: E402

CACHE = POC / "cache/d1"
CACHE.mkdir(parents=True, exist_ok=True)
slides = narration.load(Path(os.environ["VOICE_SLIDES_EVAL_DECK"]).expanduser() / "narration.md")


def literal(path, name):
    for node in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)


def tts(text):   # d1_probe.py と同じ（同じ cache/d1 を使う）
    p = CACHE / (hashlib.sha1(text.encode()).hexdigest()[:16] + ".wav")
    if not p.exists():
        subprocess.run(["say", "-v", "Kyoko", "-r", "210", "-o", str(p), "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
    with wave.open(str(p)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


def server(clips, mine, nxt):
    body = {"clips": [base64.b64encode((np.clip(c, -1, 1) * 32767).astype(np.int16).tobytes()).decode() for c in clips],
            "units": mine, "next": nxt}
    with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8093/judge", json.dumps(body).encode(),
                                                       {"Content-Type": "application/json"})) as r:
        return json.load(r)


def check_port():
    try:
        with urllib.request.urlopen("http://127.0.0.1:8093/health", timeout=3) as response:
            if response.read() == b"voice-slides d1_server":
                return
    except OSError:
        pass
    sys.exit("127.0.0.1:8093 で d1_server.py を起動してください。")


if __name__ == "__main__":
    ep = sys.argv[1] if len(sys.argv) > 1 else "cpu"
    providers = {"coreml": ["CoreMLExecutionProvider", "CPUExecutionProvider"],
                 "webgpu": ["WebGpuExecutionProvider", "CPUExecutionProvider"]}.get(ep, ["CPUExecutionProvider"])
    decoder = "decoder_q4f16" if ep == "webgpu" else "decoder_q4"
    check_port()
    e = d1np.D1Onnx(decoder=decoder, providers=providers)
    print(f"読み込み {e.load_s:.1f}s  providers={e.dec.get_providers()}", flush=True)
    para = literal(POC / "sim.py", "PARA")
    steps = [(str(i), k, t) for i, s in enumerate(slides[:4]) for k, t in s["steps"].items()]
    rows, t_onnx, t_srv, timings = [], [], [], []
    for n, (i, k, t) in enumerate(steps):
        nxt = steps[n + 1][2] if n + 1 < len(steps) else None
        mine = [u for _, u in units(t)]
        other = [u for _, u in units(nxt)] if nxt else []
        for how, spoken in (("台本どおり", t), ("言い換え", para.get((i, k)))):
            if not spoken:
                continue
            clip = tts(spoken)
            p_onnx = e.noul([clip], mine + other)   # 1 回目は暖機を含む
            t0 = time.time(); p_onnx = e.noul([clip], mine + other); t_onnx.append(time.time() - t0); timings.append(dict(e.last_timing))
            t0 = time.time(); r = server([clip], mine, other); t_srv.append(r["ms"] / 1000)
            p_srv = r["mine"] + r["next"]
            for j, (a, b) in enumerate(zip(p_onnx, p_srv)):
                rows.append({"step": f"{i}:{k}", "how": how, "truth": j < len(mine), "onnx": a, "torch": b,
                             "q": len(mine + other), "sec": round(len(clip) / 16000, 1)})
            print(f"{i}:{k:5s} {how} 問い{len(mine + other):2d} ONNX {t_onnx[-1]*1000:5.0f}ms torch {t_srv[-1]*1000:5.0f}ms  "
                  f"差の最大 {max(abs(a - b) for a, b in zip(p_onnx, p_srv)):.3f}", flush=True)
    d = np.array([abs(r["onnx"] - r["torch"]) for r in rows])
    flip = [r for r in rows if (r["onnx"] >= 0.6) != (r["torch"] >= 0.6)]
    flip5 = [r for r in rows if (r["onnx"] >= 0.5) != (r["torch"] >= 0.5)]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # macOS は bytes
    torch_loaded = "torch" in sys.modules
    summary = {"ep": e.dec.get_providers()[0], "decoder": decoder, "n": len(rows), "diff_max": float(d.max()), "diff_mean": float(d.mean()),
               "diff_p90": float(np.percentile(d, 90)), "flip_0.6": len(flip), "flip_0.5": len(flip5),
               "onnx_ms_median": float(np.median(t_onnx) * 1000), "torch_ms_median": float(np.median(t_srv) * 1000),
               "onnx_audio_ms_median": float(np.median([t["audio"] for t in timings]) * 1000),
               "onnx_decoder_ms_median": float(np.median([t["decoder"] for t in timings]) * 1000),
               "tokens_median": float(np.median([t["tokens"] for t in timings])),
               "maxrss_gb": round(rss, 2), "torch_in_sys_modules": torch_loaded}
    for how in ("台本どおり", "言い換え"):
        pos = [r for r in rows if r["how"] == how and r["truth"]]
        neg = [r for r in rows if r["how"] == how and not r["truth"]]
        for eng in ("onnx", "torch"):
            summary[f"{how}_{eng}"] = {"話した_min": round(min(r[eng] for r in pos), 3), "話した_median": round(float(np.median([r[eng] for r in pos])), 3),
                                       "隣_max": round(max(r[eng] for r in neg), 3), "隣_median": round(float(np.median([r[eng] for r in neg])), 3),
                                       "誤り@0.6": sum(r[eng] < 0.6 for r in pos) + sum(r[eng] >= 0.6 for r in neg)}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for r in flip:
        print("判定が変わる(0.6)", r)
    (HERE / f"compare_{ep}.json").write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=1))
