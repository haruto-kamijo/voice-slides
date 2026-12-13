# マイクを使わずに通しで試す：macOS の読み上げ（say）で台本を声にして、発話の切り出し → 音声認識 → 命令の判定・自動送り を流す。
# 正解は「各ステップの台本を言い終えた時刻」。自動送りがそれより前なら「早すぎ」、来なければ「送られない」。
#   uv run python sim.py [スライド数=4] [--prompt] [--mode=bigram|embed|info|d1|llm] [--paraphrase] [--reverse]   --prompt: 音声認識に今のステップの題名を手がかりとして渡す
import os
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

import narration
from core import RATE, STT, D1Tracker, InfoTracker, LLMJudge, Segmenter, SemTracker, Tracker
from router import route

if "--paraphrase" in sys.argv and not os.environ.get("VOICE_SLIDES_EVAL_DECK"):
    sys.exit("--paraphrase には当時のデッキを VOICE_SLIDES_EVAL_DECK で指定してください。")
DECK = Path(os.environ.get("VOICE_SLIDES_EVAL_DECK") or Path(__file__).resolve().parent / "decks/three-pigs").expanduser()
args = [a for a in sys.argv[1:] if not a.startswith("--")]
n_slides = int(args[0]) if args else 4
use_prompt = "--prompt" in sys.argv
mode = next((a.split("=")[1] for a in sys.argv if a.startswith("--mode=")), "bigram")

slides = narration.load(DECK / "narration.md")
titles = [s["title"] for s in slides]
steps = [(i, k, t) for i, s in enumerate(slides[:n_slides]) for k, t in s["steps"].items()]
# --paraphrase：台本どおりに読まず、言い回しを変えて話す（判定は元の台本と比べる）
PARA = {
    ("1", "0"): "えー、まずは月報にどれくらい時間を使っているのか見ていきます。社員の40人に聞いてみました。",
    ("1", "1"): "月報1本で、平均3.5時間かかっています。文章を書いている時間はそのうちの一部で、ほとんどは数字を集めて表に貼り付ける作業なんですね。",
    ("1", "2"): "それから、提出までに平均して2.4回書き直していて、多くは上司からの差し戻しです。",
    ("1", "3"): "で、出してから承認まで4日待たされています。",
    ("1", "concl"): "要するに、書くことよりも、集めたり直したりすることに時間が取られている、ということです。",
    ("2", "0"): "では、今の書き方を流れで見てみます。",
    ("2", "1"): "売上とか勤怠、案件のデータを、手作業で表に写しています。数字の誤りはここで入ってしまいます。",
    ("2", "2"): "その表を見ながら文章を書いて、",
    ("2", "3"): "上司がチェックして、数字が合わないと差し戻し。この往復が2回、3回と続くわけです。",
    ("2", "4"): "往復が終わってやっと提出になります。",
    ("2", "concl"): "最初の転記で入った誤りが、あとの差し戻しの原因になっているんです。",
}
spoken = {(str(i), k): t for i, k, t in steps}
if "--paraphrase" in sys.argv:
    spoken.update(PARA)
if "--reverse" in sys.argv:   # 各ステップの文を逆の順で話す（情報は同じ。順番に頼る判定かを見る）
    spoken = {k: "".join(reversed(narration.sentences(t))) for k, t in spoken.items()}


def tts(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.wav"
        subprocess.run(["say", "-v", "Kyoko", "-r", "210", "-o", str(p), "--file-format=WAVE", "--data-format=LEI16@16000", text], check=True)
        with wave.open(str(p)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768


rng = np.random.default_rng(0)
def gap(s):
    return (rng.standard_normal(int(s * RATE)) * 0.002).astype(np.float32)


audio, ends = [gap(1.5)], []
for i, k, t in steps:
    audio.append(tts(spoken[(str(i), k)]))
    ends.append(sum(len(a) for a in audio) / RATE)
    audio.append(gap(1.2))
audio = np.concatenate(audio)
print(f"{len(steps)} ステップ、音声 {len(audio) / RATE:.0f} 秒")

stt = STT()
seg, tr = Segmenter(), {"bigram": Tracker, "embed": SemTracker, "info": InfoTracker, "d1": D1Tracker, "llm": LLMJudge}[mode]()
pos = 0
def enter(p):
    nt = steps[p + 1][2] if p + 1 < len(steps) else None
    tr.enter(steps[p][1], steps[p][2], nt) if mode != "bigram" else tr.enter(steps[p][1], steps[p][2])
enter(0)
events, texts = [], []
t_audio = 0.0
CH = 1600
for off in range(0, len(audio), CH):
    for clip, by_silence in seg.feed(audio[off:off + CH]):
        t_end = (off + CH) / RATE
        prompt = titles[steps[pos][0]] if use_prompt else None
        text, dt = stt(clip, prompt)
        if not text:
            continue
        r = route(text, titles, steps[pos][0] + 1)
        jumped = False
        if not r["cmd"]:
            res = tr.add(text, clip) if mode == "d1" else tr.add(text)
            jumped = mode != "bigram" and res is True and pos < len(steps) - 1
        cov = tr.coverage()
        texts.append((t_end, pos, text, round(cov, 2), round(tr.last_coverage(), 2), r["cmd"], round(dt, 2)))
        if r["cmd"]:
            events.append((t_end, pos, "cmd:" + r["cmd"]))
        elif jumped:
            # 話が先に進んでいた：遅れて送り、この発話は次のステップの分として数える
            events.append((t_end + dt, pos, "auto-late"))
            pos += 1
            enter(pos)
            tr.add(text, clip) if mode == "d1" else tr.add(text)
            if by_silence and tr.done() and pos < len(steps) - 1:
                events.append((t_end + dt, pos, "auto")); pos += 1; enter(pos)
        elif by_silence and tr.done() and pos < len(steps) - 1:
            events.append((t_end + dt, pos, "auto"))
            pos += 1
            enter(pos)

for t_end, p, text, cov, last, cmd, dt in texts:
    print(f"{t_end:6.1f}s step{p:>2} cov={cov:.2f} last={last:.2f} stt={dt:.2f}s {cmd or ''} | {text[:50]}")
print()
early = late = missed = 0
adv = {p: (t, e) for t, p, e in events if e.startswith("auto")}
for p, end in enumerate(ends[:-1]):
    t, kind = adv.get(p, (None, None))
    if t is None:
        missed += 1; tag = "送られない"
    elif t < end - 0.05:
        early += 1; tag = f"早すぎ {end - t:.1f}s 前"
    else:
        late += 1; tag = f"OK（言い終えて {t - end:.1f}s 後）" + ("　※次の話で気づいて追いついた" if kind == "auto-late" else "")
    print(f"step{p:>2} {slides[steps[p][0]]['title'][:14]}[{steps[p][1]}] 言い終え {end:6.1f}s → {tag}")
print(f"\nmode={mode}  送り {len(ends) - 1} 回中：OK {late}・早すぎ {early}・送られない {missed}。誤って出た命令 {sum(1 for e in events if e[2].startswith('cmd'))} 回")
