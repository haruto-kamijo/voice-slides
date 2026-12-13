# d1-Omni-2B（LiquidAI。音声＋問い → 確率。文字起こしはしない）を、台本の判定のためのローカルのサーバーにする（127.0.0.1:8093）
#   POST /judge  {"clips": [16kHz の int16 を base64], "units": [台本の情報のまとまり], "next": [次のステップのまとまり]}
#             → {"mine": [P(話した)], "next": [P(話した)], "ms": 計算の時間}
# torch が要るので .venv-d1 で動かす（run.sh が立てる）：
#   HF_HOME=~/Playground/_shared/models/hf HF_HUB_OFFLINE=1 .venv-d1/bin/python d1_server.py
# 2026-10-29 の d1_probe.py（say の声）：そのステップのまとまりは P 中央値 0.92・最小 0.63、隣のステップのまとまりは 中央値 0.18・最大 0.52
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from transformers import AutoModel

PORT = 8093
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModel.from_pretrained("LiquidAI/d1-Omni-2B", trust_remote_code=True,
                                  dtype=torch.bfloat16 if DEV != "cpu" else torch.float32).to(DEV)
lock = threading.Lock()


def question(u):
    return {"type": "noul", "instructions": f"Did the speaker convey this information (the wording may differ): 「{u}」"}


def judge(clips, units, nxt):
    qs = {f"m{j}": question(u) for j, u in enumerate(units)} | {f"n{j}": question(u) for j, u in enumerate(nxt)}
    if not qs:
        return [], []
    media = [{"type": "audio", "audio": c, "sampling_rate": 16000} for c in clips]
    with lock:
        a = model.system_one(None, qs, media=media)["answers"]
    return [a[f"m{j}"]["noul"] for j in range(len(units))], [a[f"n{j}"]["noul"] for j in range(len(nxt))]


class H(BaseHTTPRequestHandler):
    def do_GET(self):   # /health
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        clips = [np.frombuffer(base64.b64decode(c), dtype=np.int16).astype(np.float32) / 32768 for c in body["clips"]]
        t0 = time.time()
        mine, nxt = judge(clips, body.get("units", []), body.get("next", []))
        out = json.dumps({"mine": mine, "next": nxt, "ms": round((time.time() - t0) * 1000)}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(out)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"d1-Omni-2B（{DEV}）を http://127.0.0.1:{PORT} で待つ", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
