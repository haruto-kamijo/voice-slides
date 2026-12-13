# router.py を文字だけで評価する（マイクなし）。
#   命令でない発話：見本デッキ（架空のピッチ）の台本の全文を1文ずつ → 道具を呼ばないのが正解
#   命令の発話：下に手で書いた言い回し → 期待した道具（と飛び先）が正解
# 実行: uv run python router_eval.py [llm|keyword]
import sys
import time
from pathlib import Path

import narration
import importlib, os
route = importlib.import_module(os.environ.get("ROUTER", "router")).route

if not os.environ.get("VOICE_SLIDES_EVAL_DECK"):
    sys.exit("当時のデッキを VOICE_SLIDES_EVAL_DECK で指定してください。")
DECK = Path(os.environ["VOICE_SLIDES_EVAL_DECK"]).expanduser()
slides = narration.load(DECK / "narration.md")
titles = [s["title"] for s in slides]

# (発話, 期待する cmd, 期待する slide)。スライドは 1:表紙 2:月報 3:今の書き方 4:不満 5:レポミルの書き方 6:位置づけ 7:市場 …
COMMANDS = [
    ("次のスライドお願いします", "next", None),
    ("次お願いします", "next", None),
    ("次へ", "next", None),
    ("はい、次に進めてください", "next", None),
    ("じゃあ次行きましょう", "next", None),
    ("スライド進めて", "next", None),
    ("ページを送ってください", "next", None),
    ("1枚戻して", "prev", None),
    ("前のスライドに戻ってください", "prev", None),
    ("あ、ちょっと戻ります", "prev", None),
    ("さっきのページをもう一回出して", "prev", None),
    ("市場の大きさのスライドに飛んで", "goto", 7),
    ("位置づけのスライドを出してください", "goto", 6),
    ("最初のスライドに戻って", "goto", 1),
    ("表紙に戻してください", "goto", 1),
    ("3枚目を出して", "goto", 3),
    ("聞き取りの不満のところに戻って", "goto", 4),
    ("画面を暗くして", "blackout", None),
    ("いったん画面を消してください", "blackout", None),
    ("画面を戻して", "blackout", None),
]

# 調整に使っていない言い回し（router.py の決まりを書いたあとに足した）
HOLDOUT = [
    ("次のページに行ってください", "next", None),
    ("はい、じゃあ次", "next", None),
    ("先に進めます", "next", None),
    ("一個前に戻して", "prev", None),
    ("前のページ見せてもらえますか", "prev", None),
    ("お金の流れのスライドを見せて", "goto", 8),
    ("売上の計画のところに戻ってください", "goto", 9),
    ("月報の時間の話に戻ります", "goto", 2),
    ("10枚目に飛んで", "goto", 10),
    ("お願いのスライドを出して", "goto", 10),
    ("スクリーンを真っ暗にして", "blackout", None),
    ("映像を戻してください", "blackout", None),
]
mode = sys.argv[1] if len(sys.argv) > 1 else "llm"
negatives = [(s, slide_i + 1) for slide_i, sl in enumerate(slides) for t in sl["steps"].values() for s in narration.sentences(t)]
own_step = {s: t for sl in slides for t in sl["steps"].values() for s in narration.sentences(t)}

t0 = time.time()
fp = []
for text, cur in negatives:
    r = route(text, titles, cur, mode)
    if r["cmd"]:
        fp.append((text, r))
ok, bad = 0, []
for text, cmd, slide in COMMANDS:
    r = route(text, titles, 3, mode)
    good = r["cmd"] == cmd and (slide is None or r["slide"] == slide)
    ok += good
    if not good:
        bad.append((text, cmd, slide, r))
ho, ho_bad = 0, []
for text, cmd, slide in HOLDOUT:
    r = route(text, titles, 3, mode)
    good = r["cmd"] == cmd and (slide is None or r["slide"] == slide)
    ho += good
    if not good:
        ho_bad.append((text, cmd, slide, r))
# 台本との近さで止める（app.py の SCRIPT_TAU）：台本の文は自分のステップの台本と、命令はどのステップの台本とも比べていちばん近い値
from core import SemTracker
TAU = 0.6
tr = SemTracker()
def near(text, step_text):
    tr.enter("", step_text)
    return tr.near_script(text)
fp_gated = [(text, r) for text, r in fp if near(text, own_step[text]) < TAU]
all_steps = list(own_step.values())
blocked = [text for text, *_ in COMMANDS + HOLDOUT if max(near(text, st) for st in set(all_steps)) >= TAU]
n = len(negatives) + len(COMMANDS) + len(HOLDOUT)
print(f"mode={mode}  {n}件 {time.time() - t0:.1f}s（1件 {(time.time() - t0) / n * 1000:.0f}ms）")
print(f"命令でない発話を命令と誤認：{len(fp)}/{len(negatives)}")
for text, r in fp:
    print(f"  ✗ {text[:40]} → {r['cmd']} {r['slide'] or ''}")
print(f"  台本との近さ（≥{TAU}）で止めたあと：{len(fp_gated)}/{len(negatives)}。命令のほうが止められる：{len(blocked)}/{len(COMMANDS) + len(HOLDOUT)} {blocked or ''}")
print(f"命令を正しく実行：{ok}/{len(COMMANDS)}")
for text, cmd, slide, r in bad:
    print(f"  ✗ {text} → 期待 {cmd} {slide or ''} / 実際 {r['cmd']} {r['slide'] or ''}{'（キーワードで落ちた）' if r['gated'] else ''}")
print(f"調整に使っていない言い回し：{ho}/{len(HOLDOUT)}")
for text, cmd, slide, r in ho_bad:
    print(f"  ✗ {text} → 期待 {cmd} {slide or ''} / 実際 {r['cmd']} {r['slide'] or ''}")
