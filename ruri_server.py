# 判定の埋め込みを Ruri v3（cl-nagoya/ruri-v3-130m、Apache-2.0）で返すサーバー（127.0.0.1:8769、OpenAI 互換の /v1/embeddings）。
# .venv-d1（torch・sentence-transformers）で動かす：.venv-d1/bin/python ruri_server.py [モデル名]
# 2026-11-08：LFM2.5-Embedding（LFM Open License。年 1,000 万ドル以上の法人の商用は許諾の外）と比べて、精度はほぼ同じ・言い換えが 1 問多く通った（CLAUDE.md）
# Ruri v3 は用途ごとに頭に付ける語が決まっている。文どうしの意味の近さは「」（何も付けない）なので、core.embed の prefix（query: / document:）は捨てる
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from sentence_transformers import SentenceTransformer

NAME = sys.argv[1] if len(sys.argv) > 1 else "cl-nagoya/ruri-v3-130m"
PORT = 8769
M = SentenceTransformer(NAME, device="mps")
M.encode(["準備"], normalize_embeddings=True)
LOCK = threading.Lock()   # MPS は同時に呼ぶと危ないので 1 本ずつ


class H(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/v1/models"):   # pg-port --expect はここの id を見る
            self._send({"data": [{"id": f"{NAME} (Ruri v3, voice-slides ruri_server)"}]})
        elif self.path.startswith("/health"):
            self._send({"status": "ok"})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        if not self.path.startswith("/v1/embeddings"):
            return self._send({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        texts = body.get("input", [])
        texts = [texts] if isinstance(texts, str) else texts
        texts = [t.removeprefix("query: ").removeprefix("document: ") for t in texts]
        t0 = time.time()
        with LOCK:
            v = M.encode(texts, normalize_embeddings=True) if texts else []
        self._send({"model": NAME, "data": [{"index": i, "embedding": [float(x) for x in e]} for i, e in enumerate(v)],
                    "ms": round((time.time() - t0) * 1000, 1)})

    def log_message(self, *a):
        pass


print(f"Ruri v3 の埋め込み：{NAME} を 127.0.0.1:{PORT} で", flush=True)
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
