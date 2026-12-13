# 台本ファイルの「> 」の行（声に出す順）を macOS の say で声にして、1本の wav（16kHz）にする。マイクなしで通しを試すため
#   uv run python demo_wav.py demo/narration.md out.wav
#   VOICE_SLIDES_NARRATION=demo/narration.md VOICE_SLIDES_WAV=out.wav uv run python app.py <デッキのフォルダ>
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

RATE = 16000
src, dst = Path(sys.argv[1]), sys.argv[2]
lines = [re.sub(r"〔.*?〕", "", l[2:]).strip() for l in src.read_text(encoding="utf-8").splitlines() if l.startswith("> ")]


def tts(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        subprocess.run(["say", "-v", "Kyoko", "-r", "210", "-o", str(p), "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
        with wave.open(str(p)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


rng = np.random.default_rng(0)
noise = lambda s: (rng.standard_normal(int(s * RATE)) * 0.002 * 32768).astype(np.int16)   # 黙っている間の小さな雑音
parts = [noise(2.0)]   # 最初の1秒で周りの音量を測るので、黙って始める
for l in lines:
    parts += [tts(l), noise(2.0)]
a = np.concatenate(parts)
with wave.open(dst, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE); w.writeframes(a.tobytes())
print(f"{len(lines)} 行、{len(a) / RATE:.0f} 秒 → {dst}")
