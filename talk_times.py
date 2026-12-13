"""発表の記録（cache/talk-logs/*.log）から、枚ごとに何秒いたか・何秒話したか・台本の外の話が何秒かを出す（2026-11-19）
  uv run python talk_times.py [記録] [台本の narration.md]   記録を省くといちばん新しいもの。台本を渡すと題名を出す
数え方：
  - いた時間：その枚に移った時刻から次の枚に移った時刻まで（最初の発話より前は数えない。最後の枚は最後の行まで）
  - 話した：発話の長さ（無音で区切った音声の長さ）の合計
  - 台本：その発話で台本のまとまりが新しく埋まった（app.py の adv）。台本の外：埋めなかった発話（言い直し・余談・命令も入る）
"""
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import narration

LINE = re.compile(r"^(\d\d:\d\d:\d\d) \[([^\]]+)\] (.*)$")
UTT = re.compile(r"^\((\d+\.\d)s(・台本)?\) (.*?)  → (\S+)")


def main():
    logs = sorted((Path(__file__).parent / "cache/talk-logs").glob("*.log"))
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else logs[-1]
    titles = {}
    if len(sys.argv) > 2:
        titles = {s["id"]: s["title"] for s in narration.load(Path(sys.argv[2]))}
    day = datetime(2000, 1, 1)
    ev = []   # (時刻, 枚, 発話 or None)
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        t = datetime.combine(day, datetime.strptime(m[1], "%H:%M:%S").time())
        if ev and t < ev[-1][0]:   # 日をまたいだ
            day += timedelta(days=1)
            t += timedelta(days=1)
        slide = m[2].rsplit(":", 1)[0]
        u = UTT.match(m[3])
        ev.append((t, slide, (float(u[1]), bool(u[2]), u[3], u[4]) if u else None))
    utts = [e for e in ev if e[2]]
    if not utts:
        sys.exit(f"{path} に発話が 1 つも無い（マイクの音が届いていない？）")
    start = utts[0][0] - timedelta(seconds=utts[0][2][0])
    end = ev[-1][0]
    order, stay, said, inscript, offs = [], {}, {}, {}, {}
    cur, since = None, start
    for t, slide, u in ev:
        if slide != cur:
            if cur is not None and t > since:
                stay[cur] = stay.get(cur, 0) + (t - since).total_seconds()
            cur, since = slide, max(t, start)
            if slide not in order:
                order.append(slide)
        if u:
            dur, adv, text, cmd = u
            said[slide] = said.get(slide, 0) + dur
            if adv:
                inscript[slide] = inscript.get(slide, 0) + dur
            else:
                offs.setdefault(slide, []).append((dur, text, cmd))
    stay[cur] = stay.get(cur, 0) + max(0, (end - since).total_seconds())
    order = [s for s in order if stay.get(s, 0) > 0 or s in said]
    print(f"記録：{path}\n通し：{start:%H:%M:%S} 〜 {end:%H:%M:%S}（{(end - start).total_seconds() / 60:.1f} 分）\n")
    print("| 枚 | いた | 話した | 台本 | 台本の外 |\n|---|---|---|---|---|")
    for i, s in enumerate(order, 1):
        off = sum(d for d, _, _ in offs.get(s, []))
        print(f"| {i} {titles.get(s, s)} | {stay.get(s, 0):.0f}s | {said.get(s, 0):.0f}s | {inscript.get(s, 0):.0f}s | {off:.0f}s |")
    print("\n台本の外の発話（長い順に 3 つ）")
    for i, s in enumerate(order, 1):
        top = sorted(offs.get(s, []), reverse=True)[:3]
        if top:
            print(f"- {i} {titles.get(s, s)}：" + "／".join(f"{d:.0f}s「{x[:30]}」" + ("" if c == "-" else f"（{c}）") for d, x, c in top))


if __name__ == "__main__":
    main()
