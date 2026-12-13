# Canva の発表画面で、声で動かしたときの動き（ページ送り・飛ぶ・拡大・マジックショートカット）を順に見せるデモ（声は使わない）
# 左下の表示に「声で言ったつもりの言葉」を出す。拡大の位置は Canva のコネクタで読んだ要素の位置（1920×1080 の座標）から決めた
#   uv run python canva_demo.py [デザイン ID]   （Chrome で発表を始め、Chrome の窓を前に出しておく）
import sys
import time

import canva

c = canva.Canva(sys.argv[1] if len(sys.argv) > 1 else "DAHZpBjFO3M")
W, H = 1920, 1080


def at(left, top, width, height):
    """要素の中心（ページの左上を 0・右下を 1）"""
    return [(left + width / 2) / W, (top + height / 2) / H]


STEPS = [   # (声で言ったつもりの言葉, 指示, 引数, 待つ秒)
    ("🎤 デモを始めます", "goto", 1, 2.5),
    ("🎤「表のスライドに飛んで」", "goto", 2, 3),
    ("🎤「れんがの行を大きくして」", "zoom", at(84, 821, 1067, 172), 4),
    ("🎤「元に戻して」", "unzoom", None, 2),
    ("🎤「次お願いします」", "next", None, 3),
    ("🎤「オオカミを大きくして」", "zoom", at(1527, 0, 393, 622), 3.5),
    ("🎤「元に戻して」", "unzoom", None, 1.5),
    ("🎤「れんがの棒を大きくして」", "zoom", at(71, 806, 1015, 165), 3.5),
    ("🎤「元に戻して」", "unzoom", None, 1.5),
    ("🎤「ドラムロールお願いします」", "effect", "ドラムロール", 4),
    ("🎤「次お願いします」", "next", None, 3),
    ("🎤「結論を大きくして」", "zoom", at(75, 326, 943, 265), 3),
    ("🎤「紙吹雪」", "effect", "紙吹雪", 4),
    ("🎤「元に戻して」", "unzoom", None, 2),
    ("🎤「表紙に戻って」", "goto", 1, 3),
    ("🎤「カーテンコール」", "effect", "カーテンコール", 5),
    ("デモはここまで", "hud", "デモはここまで", 0),
]

if canva._osa("JSON.stringify(document.hidden)", c.design) == "true":
    sys.exit("Chrome の Canva の窓が見えていない（隠れている）。前に出してからもう一度")
for say, cmd, arg, wait in STEPS:
    c.call("hud", say)
    time.sleep(1.2)   # 言葉を読んでから動く
    if cmd != "hud":
        r = c.effect(arg) if cmd == "effect" else c.call(cmd, arg)
        print(f"{say:24s} → {cmd} {arg if arg is not None else ''} {r}", flush=True)
        c.call("hud", say)   # 指示の表示で上書きされるので、言葉を出し直す
    time.sleep(wait)
