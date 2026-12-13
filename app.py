# 声でスライドを動かす本体。ブラウザで http://127.0.0.1:8766 を開くとスライドが出て、マイクの声で動く。
#   - 話し終えたら自動で次へ（台本の各ステップを情報のまとまりに分け、全部話したら送る。判定は d1-Omni-2B（音声のまま。既定）か whisper の文字：VOICE_SLIDES_JUDGE=d1|text）。{mark:ID} の所を話し終えたら、その要素を光らせる
#   - 判定の対象（2026-11-04 の仕様 A3＋B＋D）：メモがあればメモ、無ければスライドの文字（※・出典などは除く）。動画のある枚・[手動] の枚は自動で送らない（pages.py）
#   - 発表者用の画面：http://127.0.0.1:8766/presenter（今の枚・話した所／残り・聞き取った言葉・経過時間）
#   - 「次お願いします」「1枚戻して」「市場のスライドに飛んで」「画面を暗くして」「この表を大きくして」「元に戻して」などの命令（router.py。行き先だけ LFM3）
# 前提：LFM3（8091）と埋め込み（8092）の llama-server が動いていること（run.sh が立てる）
#   uv run python app.py <デッキのフォルダ>   （フォルダに out/deck.html と narration.md がある）
#   Canva を動かすとき：VOICE_SLIDES_CANVA=<デザインID> uv run python app.py <台本のフォルダ>
#     （フォルダに narration.md（発表者メモ。1ページ＝1ステップ、見出しの {#pN}）と targets.json（「〇〇を大きくして」の〇〇と四角）がある。
#      Chrome で Canva の発表を始めておく。今のページは 0.5 秒おきに読む。左下に聞き取った言葉と動きを出す。canva.py）
import asyncio
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
from aiohttp import web

import narration
import pages
import qa
from core import FRAME, RATE, STT, TH, D1Tracker, InfoTracker, Segmenter
from router import route

# 記録：各行の頭に時刻を付け、cache/talk-logs/ にも残す（枚ごとに何秒話したかを talk_times.py で見る。cache/ は git に入れない。2026-11-19）
LOG_PATH = Path(__file__).parent / "cache/talk-logs" / time.strftime("%Y%m%d-%H%M%S.log")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
_print = print


def print(*a, **kw):
    line = time.strftime("%H:%M:%S ") + " ".join(map(str, a))
    _print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line + "\n")


CANVA = os.environ.get("VOICE_SLIDES_CANVA")   # Canva のデザイン ID（あれば Egatari の代わりに Chrome の Canva を動かす）

DECK_DIR = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "Projects/egatari-studio/examples/pitch-fictional").expanduser()
DECK_HTML = Path(os.environ.get("VOICE_SLIDES_DECK_HTML") or DECK_DIR / "out/deck.html").expanduser()   # 書き出した .ega.html を直接使うときは VOICE_SLIDES_DECK_HTML
# 流して見せる画像：「ステップの鍵=CSS セレクタ@秒」をカンマで並べる（例 s-o52alv:3=img.strip@14）。そのステップに来たら、
# 画像を本文の高さいっぱいに大きくして左から右へゆっくり流す。スライドが変わるか「元に戻して」で消す（2026-11-19）
PAN = {}
for _p in filter(None, os.environ.get("VOICE_SLIDES_PAN", "").split(",")):
    _k, _v = _p.split("=", 1)
    _sel, _, _sec = _v.partition("@")
    PAN[_k.strip()] = {"sel": _sel.strip(), "sec": float(_sec or 14)}
QA = os.environ.get("VOICE_SLIDES_QA", "1") != "0"   # 0 なら質疑モードに入らない（声・言い終わり・ボタンのどれでも。2026-11-19）
# 台本は既定でデッキの narration.md。VOICE_SLIDES_NARRATION で別の台本（短い見本など）にできる。見出しはデッキと同じ並びで全部書く
slides = narration.load(Path(os.environ.get("VOICE_SLIDES_NARRATION", DECK_DIR / "narration.md")).expanduser())
titles = [s["title"] for s in slides]


def _gist(s):
    """行き先を選ぶ候補に添える、その枚のメモの最初の文（題名に無い言葉、「試作品」などでも選べるように。2026-11-05）"""
    txt = re.sub(r"[\[〔［][^\]〕］]*[\]〕］]", "", " ".join(s["steps"].values()))
    ss = [x.strip() for x in re.split(r"(?<=[。！？])", txt) if x.strip()]
    f = ss[0] if ss else ""
    if len(f) < 12 and len(ss) > 1:
        f += ss[1]
    return f[:40]


# 聞き違いの直し表（デッキのフォルダの fixes.txt。「誤 => 正」、誤は正規表現）。聞き取った直後に置きかえる（2026-11-08）
FIXES = []
_fx = DECK_DIR / "fixes.txt"
if _fx.exists():
    for _ln in _fx.read_text(encoding="utf-8").splitlines():
        if "=>" in _ln and not _ln.lstrip().startswith("#"):
            _a, _b = _ln.split("=>", 1)
            FIXES.append((re.compile(_a.strip()), _b.strip()))


try:   # 読みで直す（readfix.py、fugashi＋unidic-lite）。入っていなければ直し表だけ
    from readfix import ReadFix
    READFIX = ReadFix("。".join(s["title"] + "。" + pages.parse_notes(list(s["steps"].values())[0])[0] for s in slides))
except Exception as e:
    print(f"読みで直す仕組みは使わない：{e}", flush=True)
    READFIX = None


def fix_text(t):
    for a, b in FIXES:
        t = a.sub(b, t)
    return READFIX(t) if READFIX and t else t


labels = [f"{t}：{_gist(s)}" if _gist(s) else t for t, s in zip(titles, slides)]
order = [f"{s['id']}:{k}" for s in slides for k in s["steps"]]          # 台本にあるステップの並び
script = {f"{s['id']}:{k}": t for s in slides for k, t in s["steps"].items()}

cv = targets = None
if CANVA:
    import canva
    cv = canva.Canva(CANVA)
    tp = DECK_DIR / "targets.json"
    targets = json.loads(tp.read_text(encoding="utf-8")) if tp.exists() else {"size": [1920, 1080], "pages": {}}

state = {"key": None, "slide": 1, "auto": True, "cov": 0.0, "last": "", "cmd": "", "level": 0.0, "stt": 0.0,
         "title": "", "source": "", "manual": False, "units": [], "dropped": [], "t0": None, "mode": "発表", "log": []}
# 聴衆側（スライドの画面）の表示。2026-11-04 本人：発表モードでは聴衆に出さない（発表者の画面 /presenter にだけ出す）。
# 試験のときだけ VOICE_SLIDES_HUD=1 で Canva の左下に出せる（判定の内部の数字まで出る試作の表示）
HUD = os.environ.get("VOICE_SLIDES_HUD", "0") == "1"
PORT = int(os.environ.get("VOICE_SLIDES_PORT", "8766"))
clients = set()
loop = None
audio_q = queue.Queue()
# 台本の判定：d1（既定。発話の音声のまま d1-Omni-2B に「この情報を話したか」を聞く。d1_server.py が要る）か
# text（whisper の文字を埋め込み・文字の重なり・数で比べる）。どちらも情報のまとまりを全部話したら送る（順番・言い回しは問わない）
JUDGE = os.environ.get("VOICE_SLIDES_JUDGE", "d1")
tracker = D1Tracker() if JUDGE == "d1" else InfoTracker()
cooldown_until = 0.0
SCRIPT_TAU = TH["script"]   # （LFM は 0.6） 今か次のステップの台本にこれ以上近い発話は、命令の言葉を含んでいても命令にしない（core.SemTracker.near_script）


def send(msg):
    """スレッドからブラウザへ送る"""
    if loop:
        for ws in list(clients):
            asyncio.run_coroutine_threadsafe(ws.send_json(msg), loop)


def status():
    units = list(zip(getattr(tracker, "sents", []) or [], [bool(c) for c in getattr(tracker, "covered", [])]))
    nxt = titles[state["slide"]] if 0 < state["slide"] < len(titles) else ""
    send({"type": "status", **{k: state[k] for k in ("key", "auto", "cov", "last", "cmd", "level", "stt", "title", "source", "manual", "dropped", "mode", "log")},
          "slide": state["slide"], "total": len(slides), "units": units, "next": nxt,
          "cues": [getattr(tracker, "sents", [])[j] for j in getattr(tracker, "cue_idx", [])],
          "elapsed": round(time.time() - state["t0"]) if state["t0"] else 0})


def canva_cmd(cmd, kw):
    """Canva への指示（osascript で 0.1〜0.3 秒かかるので、呼ぶ側は別のスレッドで）"""
    try:
        if cmd == "goto":
            cv.call("goto", kw["i"] + 1)
        elif cmd == "zoom":
            if cv.call("zoom", kw.get("box")) == "no-video":   # その枚に動画が見つからなければ中央を拡大する
                print("この枚に動画が見つからないので、中央を拡大", flush=True)
                cv.call("zoom", None)
        elif cmd in ("effect", "blackout"):
            cv.effect(kw.get("name") or "ぼかし")   # Canva に暗転は無いので、ぼかしで代える
        elif cmd == "hud":
            cv.call("hud", kw["text"])
        elif cmd == "qa":
            cv.call("qa", kw["a"])
        elif cmd in ("next", "prev", "unzoom"):
            cv.call(cmd)
        elif cmd == "video":
            cv.call("video", kw.get("action", "play"))
    except Exception as e:
        print(f"Canva への指示に失敗：{cmd} {e}", flush=True)


def ui(cmd, **kw):
    """表示だけを変える指示（送った直後の数えない時間は作らない）"""
    if CANVA:
        threading.Thread(target=canva_cmd, args=(cmd, kw), daemon=True).start()
    else:
        send({"type": "deck", "cmd": cmd, **kw})


def find_target(text, page):
    """「〇〇を大きくして」の〇〇を targets.json から探す（長い名前を優先）。四角をページの割合で返す。無ければ None（中央を拡大）"""
    W, H = targets["size"]
    best = None
    for names, (l, t, w, h) in targets["pages"].get(str(page), {}).items():
        for n in names.split("|"):
            if n and n in text and (best is None or len(n) > best[0]):
                best = (len(n), [l / W, t / H, w / W, h / H])
    return best[1] if best else None


def page_info(key, slide_i):
    """この枚の判定の対象（pages.page_target：A3＋B＋D）。Canva ではスライドの文字と動画の数をその場で読む"""
    lines, videos = cv.slide_text() if CANVA else ([], 0)
    return pages.page_target(script.get(key), lines, videos)


def next_script(key):
    """次のステップのメモ（追いつきの判定用）。次の枚にメモが無ければ None"""
    i = order.index(key) if key in order else -1
    if 0 <= i < len(order) - 1:
        return pages.parse_notes(script.get(order[i + 1]))[0] or None
    return None


def set_mode(mode, why, show=True):
    """発表／質疑の切り替え。質疑では聴衆の画面に帯を出し（呼びかけ → 質問 → 回答の字幕）、発表に戻ったら消す（2026-11-08）"""
    if mode == "質疑" and not QA:
        return
    state["mode"], state["cmd"] = mode, why
    state["question"], state["qa_buf"], state["qa_phase"], state["qa_ans"] = "", [], "待機", []
    if mode == "質疑":
        # どの入り方でも、今の枚では「言い終えたら質疑へ」をもう使わない（2026-11-08 本番：声で入って閉じたあと、
        # 講評の「ありがとうございました」で最後の枚が言い終わった扱いになり、質疑がまた開いた）。枚が変われば元に戻る
        state["sent_key"] = state["key"]
        ui("qa", a={"show": True, "question": "", "answer": "", "caption": "", "label": "質疑応答"})
    elif show:   # 閉じるボタンのときは、もう消えている
        ui("qa", a={"show": False})


def qa_open(why):
    """質問を受け付ける（呼びかけ・次の質問・取り消しのあと）。今の質問を消す"""
    state["question"], state["qa_buf"], state["qa_phase"], state["qa_ans"] = "", [], "受付", []
    state["cmd"] = why
    ui("qa", a={"show": True, "question": "", "answer": "", "caption": "", "label": "ご質問をどうぞ"})


_qa_E = None
DECK_CG = qa.content_bigrams("".join(s["title"] + "。" + pages.parse_notes(list(s["steps"].values())[0])[0] for s in slides))


def qa_page(text, by_content):
    """質疑の発話から飛ぶ枚。番号（「9ページ」「3枚目」）と題名は質問でも回答でも、中身の近さは質問だけ（はっきりしたときだけ）"""
    global _qa_E
    m = re.search(r"([0-9０-９]+|[一二三四五六七八九十]+)\s*(?:枚目|ページ目?)|スライドの?\s*([0-9０-９]+)", text)
    if m:
        from router import _num
        n = _num(m.group(1) or m.group(2))
        if n and 1 <= n <= len(slides):
            return n
    for i, t in enumerate(titles):
        keys = [t] + [k for k in re.split(r"[のと・（）()]", t) if len(k) >= 3]
        if any(len(k) >= 3 and k in text for k in keys) and t not in ("表紙", "まとめ"):
            return i + 1
    if by_content:
        from core import embed
        if _qa_E is None:
            _qa_E = embed([s["title"] + "。" + pages.parse_notes(list(s["steps"].values())[0])[0] for s in slides], "document: ")
        sc = (embed([text], "query: ") @ _qa_E.T)[0]
        o = np.argsort(-sc)
        # 本番の練習の 13 問で、0.3 以上・2 番目との差 0.1 以上なら誤りなし（迷う問いは飛ばない）
        if sc[o[0]] >= TH["page"] and sc[o[0]] - sc[o[1]] >= TH["page_margin"]:   # LFM は 0.3・0.1
            return int(o[0]) + 1
    return None


def qa_goto(n, why):
    # ページの読み取り（0.5 秒おき）が追いつく前に同じ行き先をもう一度送ると、Canva では差の回数だけ押すので行き過ぎる。2 秒以内の同じ行き先は送らない
    last = state.get("qa_goto_last", (None, 0))
    if n and n != state["slide"] and not (last[0] == n and time.time() - last[1] < 2):
        state["qa_goto_last"] = (n, time.time())
        state["cmd"] = f"goto {n}（{why}）"; deck("goto", i=n - 1, k=0)


def qa_heard(text):
    """質疑モードで聞いた発話。誰が話したか（発表者か聴衆か）は見分けない。
    待機（入った直後）：字幕だけ。呼びかけ（「質問はありますか」）で受付へ
    受付：文の終わりが質問の形なら、その質問を固定して要約を出す（LFM3、別スレッド）。中身に合う枚があれば飛ぶ
    回答：字幕だけ。終わりは推し量らず、「次の質問」「ほかに質問は」などで受付へ戻る。「今のは質問じゃない」で取り消す"""
    t = qa.clean(text)
    if qa.CANCEL.search(t):
        return qa_open("質問を取り消した")
    if qa.INVITE.search(t) or qa.NEXT_Q.search(t):
        return qa_open("次の質問を受け付け" if state.get("qa_phase") == "回答" else "質問を受け付け")
    phase = state.get("qa_phase", "待機")
    if phase != "回答" and qa.ASK_IN.search(t) and not qa.INVITE.search(t):
        qa_open("質問の切り出しを聞いた")
        qa_goto(qa_page(text, by_content=False), "番号か題名")
        ui("qa", a={"show": True, "caption": text})
        return
    # 呼びかけの前（待機）でも、文の終わりが質問の形なら固定する（2026-11-08 練習で、呼びかけなしで質問が来た）。
    # ただし待機では、発表の中身の言葉（メモ・題名の漢字・カタカナ・英数字の 2 文字）が 1 つ以上あるか、ページの番号を言っているときだけ
    # （2026-11-08：雑談「マジ適当に質問でいいよcないですか」が固定された。本当の質問 12 問はどれも 1 以上、雑談 9 個はどれも 0）
    if phase in ("待機", "受付"):
        buf = state["qa_buf"] = (state.get("qa_buf", []) + [text])[-2:]
        on_topic = bool(qa.content_bigrams(qa.clean("".join(buf))) & DECK_CG) or bool(re.search(r"[0-9０-９一二三四五六七八九十]+\s*(枚目|ページ)", text))
        if qa.is_question_strict(text) and (phase == "受付" or on_topic):
            src = "".join(buf) if len(t) < 15 else text   # 短い質問は直前の発話とつなぐ（「重機ゲームについて」「何人で遊べますか」）
            state["qa_phase"], state["question"] = "回答", qa.clean(src)
            ui("qa", a={"show": True, "question": qa.clean(src), "caption": "", "label": "ご質問"})
            qa_goto(qa_page(src, by_content=True), "質問の中身")

            def run():
                q = qa.summarize(src)
                if state.get("qa_phase") == "回答" and state.get("mode") == "質疑":
                    state["question"] = q; state["cmd"] = f"質問：{q}"
                    print(f"質問：{q}  ←  {src}", flush=True)
                    ui("qa", a={"show": True, "question": q})
                    status()
            threading.Thread(target=run, daemon=True).start()
            return
    # 質問でない発話：番号・題名で飛ぶ（受付の間も。2026-11-08 まで回答中だけだった）
    qa_goto(qa_page(text, by_content=False), "番号か題名")
    if state.get("qa_phase") == "回答":
        # 回答は区切りごとに消さず、ためて出す（直近 110 字）。要点は LFM3 で（新しい発話が来たら古い要約は捨てる）
        ans = state["qa_ans"] = state.get("qa_ans", []) + [text]
        ui("qa", a={"show": True, "caption": "".join(ans)[-110:]})
        state["qa_gen"] = gen = state.get("qa_gen", 0) + 1
        qtext = state.get("question", "")

        def run_ans():
            pt = qa.summarize_answer(qtext, "".join(ans))
            if pt and state.get("qa_gen") == gen and state.get("qa_phase") == "回答":
                print(f"回答の要点：{pt}", flush=True)
                ui("qa", a={"show": True, "answer": pt})
        threading.Thread(target=run_ans, daemon=True).start()
    else:
        ui("qa", a={"show": True, "caption": text})


def on_position(key, slide_i):
    if slide_i + 1 != state["slide"]:
        send({"type": "unmark"}); ui("unzoom")   # 光と拡大はスライドが変わったら消す（ステップでは消さない）
    state["key"], state["slide"] = key, slide_i + 1
    state["sent_key"] = None
    info = page_info(key, slide_i)
    text = info["text"]
    state.update(title=titles[slide_i] if 0 <= slide_i < len(titles) else "", source=info["source"],
                 manual=info["manual"], dropped=info["dropped"])
    tracker.enter(key, text or "", next_script(key))
    tracker.set_cues(info.get("cues", []))
    print(f"[{key}] この枚：判定の対象＝{info['source']}（{len(tracker.sents)} 個）{'・手で進める' if info['manual'] else ''}"
          + (f"・除いた行：{'／'.join(d[:12] for d in info['dropped'])}" if info["dropped"] else ""), flush=True)
    state["cov"] = 0.0
    carry, state["carry"] = state.get("carry"), None
    if carry and text:   # 追いつきで送った発話は、新しいステップの分として数える（sim.py と同じ）
        tracker.add(*carry)
        state["cov"] = tracker.coverage()
        for m in tracker.new_marks:
            send({"type": "mark", "id": m})
        if tracker.done() and not state["manual"]:
            state["cmd"] = "auto（追いつき後）"; deck("next")
    status()


def deck(cmd, **kw):
    global cooldown_until
    cooldown_until = time.time() + 1.0   # 送った直後の発話を前のステップの分として数えない
    if CANVA:
        threading.Thread(target=canva_cmd, args=(cmd, kw), daemon=True).start()
    else:
        send({"type": "deck", "cmd": cmd, **kw})


def canva_poll():
    """Canva の今のページを 0.5 秒おきに読み、変わったら worker に知らせる（台本の判定は worker のスレッドだけで触る）"""
    last = None
    while True:
        p = cv.pos()
        if cv.qa_closed:   # 質疑応答の表示の「閉じる」が押された
            cv.qa_closed = False
            audio_q.put(("qa_closed",))
        if p and p != last and 1 <= p[0] <= len(slides):
            last = p
            audio_q.put(("pos", f"{slides[p[0] - 1]['id']}:0", p[0] - 1))
        time.sleep(0.5)


def worker():
    # 音声認識：VOICE_SLIDES_STT=haas で speech.cpp の Haas-ja（8767、速い）、既定は mlx-whisper
    if os.environ.get("VOICE_SLIDES_STT") == "haas":
        from core import HaasSTT
        kw = list(titles) + ([n for p in targets["pages"].values() for names in p for n in names.split("|")] if targets else [])
        # 長い題名を語彙に入れると、話した文が題名に引っぱられた（「三匹の子ぶたの家を…」→「三匹の子ぶた：どの家が…」）。8 字までの名前だけ
        stt = HaasSTT(keywords=[k for k in dict.fromkeys(kw) if len(k) <= 8])
    else:
        stt = STT()
    seg = Segmenter()
    send({"type": "ready"})
    print("音声認識の準備ができた。話してください（Ctrl-C で終了）", flush=True)
    if CANVA:
        if HUD:
            ui("hud", text="声で動くスライド：話してください")
        # ページの読み取りは HUD と関係なく動かす（2026-11-05 HUD を既定で切ったとき一緒に止まっていた）
        threading.Thread(target=canva_poll, daemon=True).start()
    while True:
        chunk = audio_q.get()
        if isinstance(chunk, tuple):
            if chunk[0] == "pos":   # Canva のページが変わった
                on_position(chunk[1], chunk[2])
            elif chunk[0] == "qa_closed":   # 質疑応答の表示を「閉じる」で消した → 発表モードへ
                set_mode("発表", "閉じるボタンで発表モードへ", show=False)
            elif chunk[0] == "qa_ctl":   # 手で直す（/qa?do=…）
                do = chunk[1]
                if do == "enter":
                    set_mode("質疑", "手で質疑モードへ")
                elif do in ("open", "cancel") and state["mode"] == "質疑":
                    qa_open("手で次の質問へ" if do == "open" else "手で質問を取り消した")
                elif do == "close":
                    set_mode("発表", "手で発表モードへ")
                print(f"[手で] {do}", flush=True)
            status()
            continue
        state["level"] = float(np.sqrt(np.mean(chunk * chunk)))
        segs = seg.feed(chunk)
        # 質疑の間は、話している途中の音声も 0.7 秒ごとに文字にして、ページの番号が出たらすぐ飛ぶ（2026-11-08 本人：言い終わりを待つと遅い）。
        # Haas（1 回 20ms ほど）のときだけ。番号（「9ページ」「3枚目」）だけを見る
        if (not segs and state["mode"] == "質疑" and CANVA and type(stt).__name__ == "HaasSTT"
                and len(seg.buf) * FRAME >= RATE and time.time() - state.get("partial_t", 0) >= 0.7):
            state["partial_t"] = time.time()
            ptext, _ = stt(np.concatenate(seg.buf), None)
            ptext = fix_text(ptext or "")
            m = re.search(r"([0-9０-９]+|[一二三四五六七八九十]+)\s*(?:枚目|ページ目?)", ptext or "")
            if m:
                from router import _num
                n = _num(m.group(1))
                if n and 1 <= n <= len(slides) and n != state["slide"]:
                    print(f"[途中] {ptext} → goto {n}", flush=True)
                    qa_goto(n, "話している途中の番号")
        for clip, by_silence in segs:
            prompt = titles[state["slide"] - 1] if 0 < state["slide"] <= len(titles) else None
            text, dt = stt(clip, prompt)
            text = fix_text(text or "")
            state["stt"] = round(dt, 2)
            if not text:
                continue
            state["last"] = text
            state["t0"] = state["t0"] or time.time()   # 発表の経過時間は、最初に声を聞いたときから
            key = state["key"]
            scripted = getattr(tracker, "sents", None)
            r = route(text, titles, state["slide"], labels=labels)
            why, adv = "", False   # adv：この発話で台本のまとまりが新しく埋まったか（記録の「台本」）
            # 動画の再生・モードの切り替え・自動送りの入切は、台本の中で言う言葉でもあるので止めない
            if r["cmd"] and r["cmd"] not in ("video", "mode", "auto") and scripted:
                near = tracker.near_script(text)
                if near >= SCRIPT_TAU:   # 台本を読んでいる発話の中の「戻ります」などは命令にしない
                    why = f"台本に近い {near:.2f} → {r['cmd']} を止めた"
                    r = {"cmd": None, "slide": None}
            if r["cmd"] and CANVA and state["key"] is None:
                # 発表の画面でない（編集中）ときは動かさない。編集画面で雑談の「戻ってきちゃう」が prev になった（2026-11-05）
                why = f"発表の画面でないので {r['cmd']} を止めた"
                r = {"cmd": None, "slide": None}
            if r["cmd"] == "goto":
                state["cmd"] = f"goto {r['slide']}"; deck("goto", i=r["slide"] - 1, k=0)
            elif r["cmd"] == "zoom" and CANVA:
                # 自動で送った直後はページの読み取り（0.5 秒おき）が追いついていないことがあるので、その場で読む
                page = (cv.pos() or (state["slide"],))[0]
                box = find_target(text, page)
                if box is None and re.search(r"動画|ビデオ|映像", text):   # 一覧に無くても、言ったのが動画ならその枚の動画をねらう
                    box = "video"
                state["cmd"] = f"zoom p{page} " + (box if isinstance(box, str) else str([round(x, 2) for x in box]) if box else "（中央）"); ui("zoom", box=box)
            elif r["cmd"] == "mode":
                if r["mode"] == "質疑" and state["mode"] == "質疑":   # 質疑の中の「ご質問をお受けします」は呼びかけ
                    if not re.search(r"ご(清聴|静聴|成長|せいちょう)", text):
                        qa_open("質問を受け付け")
                else:
                    set_mode(r["mode"], f"{r['mode']}モードへ")
            elif r["cmd"] == "auto":
                state["auto"] = r["on"]; state["cmd"] = "自動送り 入" if r["on"] else "自動送り 切"
            elif r["cmd"] == "video":
                state["cmd"] = "video " + r["action"]
                if CANVA: ui("video", action=r["action"])
            elif r["cmd"] == "effect":
                state["cmd"] = "effect " + r["name"]
                if CANVA: ui("effect", name=r["name"])
            elif r["cmd"] in ("zoom", "unzoom", "blackout"):
                # 表示だけを変える命令。ページは動かないので「送った直後は数えない」時間を作らない
                # （2026-11-01：「元に戻して」の直後に読んだメモの1文目が数えられなかった）
                state["cmd"] = r["cmd"]; ui(r["cmd"])
            elif r["cmd"] in ("next", "prev"):
                state["cmd"] = r["cmd"]; deck(r["cmd"])
            elif not state["auto"]:
                why = why or "自動送り 切"
            elif state["mode"] == "質疑":
                why = why or "質疑応答モード（自動では送らない）"
                if not r["cmd"]:
                    qa_heard(text)
            elif not scripted:
                why = why or "台本なし"
            elif time.time() < cooldown_until:
                why = why or "送った直後なので数えない"
            else:
                n0 = int(np.sum(tracker.covered))
                moved_on = tracker.add(text, clip)
                adv = moved_on or int(np.sum(tracker.covered)) > n0
                state["cov"] = tracker.coverage()
                for m in tracker.new_marks:   # 話し終えた情報の要素を光らせる
                    send({"type": "mark", "id": m})
                if state["manual"] and (moved_on or tracker.done()):
                    why = "手で進める枚（動画・実演・[手動]）なので自動では送らない"
                elif moved_on:
                    state["cmd"] = "auto（追いつき）"; state["carry"] = (text, clip); deck("next"); r["cmd"] = "auto（追いつき）"
                elif by_silence and tracker.done() and state.get("sent_key") == state["key"]:
                    why = "送ったあと、まだ画面の枚が変わっていない"   # 最後の枚で雑談のたびに next を送り直した（2026-11-05 練習）
                elif by_silence and tracker.done() and order and state["key"] == order[-1]:
                    # 台本の最後の枚を言い終えた：次へ送らず質疑応答モードに入る（2026-11-05 本人：発表が終わったら自動で質疑応答に）
                    state["sent_key"] = state["key"]   # 「発表に戻ります」のあと、同じ枚でまた質疑へ入らない
                    set_mode("質疑", "発表が終わったので質疑モードへ"); r["cmd"] = "mode 質疑（発表の終わり）"
                elif by_silence and tracker.done():
                    state["sent_key"] = state["key"]
                    state["cmd"] = "auto"; deck("next"); r["cmd"] = "auto"
                else:
                    cov = "".join("●" if c else "○" for c in tracker.covered)
                    if JUDGE == "d1":
                        cov += " P=" + ",".join(f"{x:.2f}" for x in tracker.p) + f" {tracker.ms}ms"
                    rest = "／".join(u[:12] for u in tracker.missing())
                    why = (why + " " if why else "") + f"話した {cov}" + (f" 残り：{rest}" if rest else "") + ("" if by_silence else "（8秒で区切った）")
            print(f"[{key}] ({len(clip) / RATE:.1f}s{'・台本' if adv else ''}) {text}  → {r['cmd'] or '-'} {r.get('slide') or ''}  {why}".rstrip(), flush=True)
            act = state["cmd"] if r["cmd"] else ("（判定中）" if not why or why.startswith("話した") else why.split("（")[0][:24])
            state["log"] = (state["log"] + [[time.strftime("%H:%M:%S"), text[:60], act]])[-6:]
            if CANVA and HUD:
                ui("hud", text=f"「{text[:40]}」→ {state['cmd'] if r['cmd'] else (why[:40] or '-')}")
            status()


def play_file(path):
    import wave
    time.sleep(12)   # ブラウザが開いて位置を知らせるまで待つ
    with wave.open(path) as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    for off in range(0, len(a), 1600):
        audio_q.put(a[off:off + 1600]); time.sleep(0.1)


def on_audio(indata, frames, t, st):
    audio_q.put(indata[:, 0].copy())


PAGE = """<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>声で動くスライド</title>
<style>html,body{margin:0;height:100%;background:#111}iframe{border:0;width:100%;height:100%}
#hud{position:fixed;left:12px;bottom:12px;font:13px/1.5 system-ui;color:#eee;background:#000a;padding:8px 12px;border-radius:8px;max-width:60vw}
#hud.hide{display:none}
#left{position:fixed;left:14px;bottom:12px;display:none;align-items:center;gap:5px;font:600 18px/1 system-ui;color:#fff;background:#0007;padding:6px 11px 6px 8px;border-radius:999px}#left svg{width:15px;height:15px}#bar{height:4px;background:#4caf50;width:0}#lv{height:3px;background:#2196f3;width:0;margin-top:2px}</style></head>
<body><iframe id="d" src="/deck" allow="autoplay"></iframe>
<div id="hud"><div id="s">準備中…（音声認識を読み込んでいます）</div><div id="bar"></div><div id="lv"></div>
<div style="opacity:.7">a：自動送り 入/切　h：この表示を隠す</div></div>
<div id="left" title="自動送りまでの残り"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 6 6.9V21h2v-3.1A7 7 0 0 0 19 11z"/></svg><span></span></div>
<script>
const d=document.getElementById('d'),hud=document.getElementById('hud'),s=document.getElementById('s');
const ws=new WebSocket('ws://'+location.host+'/ws');
ws.onmessage=e=>{const m=JSON.parse(e.data);
 if(m.type==='deck'){if(m.cmd==='zoom')zoom(true);else if(m.cmd==='unzoom'){zoom(false);unpan()}
  else{zoom(false);deckCmd(m)}}
 if(m.type==='mark')hl(m.id);
 if(m.type==='unmark')unhl();
 if(m.type==='ready'){s.textContent='話してください'}
 if(m.type==='status')showLeft(m);
 if(m.type==='status'){s.innerHTML=`<b>${m.auto?'自動送り 入':'自動送り 切'}</b>　${m.key||''}　認識 ${m.stt}s<br>「${(m.last||'').slice(-60)}」<br>操作：${m.cmd||'-'}`;
  document.getElementById('bar').style.width=Math.round(m.cov*100)+'%';document.getElementById('lv').style.width=Math.min(100,m.level*800)+'%'}};
// デッキを動かす：DECK があれば直接呼ぶ。新しい Egatari は、編集の画面と発表者ビュー以外の親から来た deck-cmd を受けない（2026-11-19）
function deckCmd(m){const W=d.contentWindow,X=W&&W.DECK;
 if(X&&X.next){if(m.cmd==='next')return X.next();if(m.cmd==='prev')return X.prev();if(m.cmd==='goto')return X.go(m.i,m.k||0,true);
  if(m.cmd==='blackout')return W.document.dispatchEvent(new W.KeyboardEvent('keydown',{key:'b',bubbles:true}))}
 W.postMessage({type:'deck-cmd',cmd:m.cmd,i:m.i,k:m.k,animate:true},'*')}
// 位置を受ける：deck:pos（デッキの中のイベント）と、古いデッキの deck-pos（親への postMessage）。同じ鍵は 1 度だけ
let posKey=null;
function onPos(m){if(!m||!m.key||m.key===posKey)return;posKey=m.key;panAt(m.key);if(ws.readyState===1)ws.send(JSON.stringify({type:'pos',key:m.key,i:m.i}))}
d.addEventListener('load',()=>{posKey=null;const D=doc();if(!D)return;D.addEventListener('deck:pos',e=>onPos(e.detail));
 try{const st=d.contentWindow.DECK&&d.contentWindow.DECK.state&&d.contentWindow.DECK.state();if(st&&st.key)onPos({key:st.key,i:st.slide-1})}catch(_){}});
// 話し終えた情報の要素（台本の {mark:ID} の先。id か data-mark）を光らせる。デッキの自動の印（0.9 秒おきに出る）は隠す
function doc(){try{return d.contentDocument}catch(_){return null}}
// 印は残す形で、要素の左に ✓ を付ける（スライドが変わったら消す。2026-11-24 本人）。tr や svg の棒にも付くよう、要素の外に重ねる
let checks=[];
function hl(id){const D=doc();if(!D)return;const s=D.querySelector('section.slide.active')||D;
 const e=s.querySelector('[data-mark="'+CSS.escape(id)+'"]')||s.querySelector('#'+CSS.escape(id));if(!e)return;lastHl=e;
 if(checks.some(c=>c.el===e))return;const S=s.getBoundingClientRect(),E=e.getBoundingClientRect(),u=S.width/s.offsetWidth||1;
 const c=D.createElement('div');c.className='vs-check';c.textContent='✓';
 c.style.left=Math.max(4,(E.left-S.left)/u-36)+'px';c.style.top=((E.top+E.height/2-S.top)/u-14)+'px';s.appendChild(c);checks.push({el:e,c})}
// 自動送りまでの残り：まだ話していない情報のまとまりの数（既定は n だけ。2026-11-24 本人）。自動送りが切・手で進める枚・質疑・台本なしでは出さない
function showLeft(m){const L=document.getElementById('left'),u=m.units||[];
 const on=m.auto&&u.length&&!m.manual&&m.mode!=='質疑';L.style.display=on?'flex':'none';if(on)L.lastChild.textContent=u.filter(x=>!x[1]).length}
// 拡大：直前に光らせた要素を含む、本文の中のまとまり（表・グラフ）を、スライドの中央に大きく出す。無ければいちばん大きいまとまり
let zoomed=null,lastHl=null;
function zoom(on){const D=doc();if(!D)return;
 if(zoomed){zoomed.style.transform='';zoomed.style.maxWidth=zoomed.style.marginLeft=zoomed.style.marginRight='';zoomed.classList.remove('vs-zoom');zoomed=null;D.querySelectorAll('.vs-zoom-bg').forEach(e=>e.remove())}
 if(!on)return;const s=D.querySelector('section.slide.active');if(!s)return;const body=s.querySelector('.body')||s;
 let e=lastHl&&s.contains(lastHl)?lastHl:null;while(e&&e.parentElement!==body)e=e.parentElement;
 if(!e)e=[...body.children].sort((a,b)=>b.offsetWidth*b.offsetHeight-a.offsetWidth*a.offsetHeight)[0];if(!e)return;
 e.style.maxWidth='60%';e.style.marginLeft=e.style.marginRight='auto';   // 横幅いっぱいのまとまりは、幅を縮めてから大きくする（そのままだと1倍前後で止まった）
 const S=s.getBoundingClientRect(),E=e.getBoundingClientRect(),u=S.width/s.offsetWidth;
 const k=Math.min(.92*S.width/E.width,.8*S.height/E.height,3);
 const dx=(S.left+S.width/2-(E.left+E.width/2))/u,dy=(S.top+S.height/2-(E.top+E.height/2))/u;
 const bg=D.createElement('div');bg.className='vs-zoom-bg';s.appendChild(bg);
 e.classList.add('vs-zoom');e.style.transform=`translate(${dx}px,${dy}px) scale(${k})`;zoomed=e}
// 流して見せる画像（VOICE_SLIDES_PAN）：見出しと結論の間を覆う枠に画像を高さいっぱいで入れ、左端から右端までゆっくり動かす
const PAN=__PAN__;let pan=null;
function panAt(key){const id=String(key).split(':')[0];if(pan&&pan.id!==id)unpan();
 const c=PAN[key];if(!c||pan)return;const D=doc();if(!D)return;const s=D.querySelector('section.slide.active');if(!s||s.id!==id)return;
 const src=s.querySelector(c.sel);if(!src)return;const h2=s.querySelector('h2'),cc=s.querySelector('.concl');
 const S=s.getBoundingClientRect(),u=S.width/s.offsetWidth;
 const t=h2?(h2.getBoundingClientRect().bottom-S.top)/u+12:40,b=cc?(cc.getBoundingClientRect().top-S.top)/u-12:s.offsetHeight-40;
 const box=D.createElement('div');box.className='vs-pan';box.style.top=t+'px';box.style.height=(b-t)+'px';
 const im=D.createElement('img');im.src=src.currentSrc||src.src;box.appendChild(im);s.appendChild(box);
 const go=()=>{const dx=Math.max(0,im.offsetWidth-box.clientWidth);
  im.animate([{transform:'translateX(0)'},{transform:`translateX(${-dx}px)`}],{duration:c.sec*1000,delay:800,easing:'ease-in-out',fill:'forwards'})};
 im.complete?go():im.onload=go;pan={id,el:box}}
function unpan(){if(pan){pan.el.remove();pan=null}}
function unhl(){checks.forEach(x=>x.c.remove());checks=[];const D=doc();if(D)D.querySelectorAll('.vs-hl').forEach(e=>e.classList.remove('vs-hl'))}
d.addEventListener('load',()=>{const D=doc();if(!D)return;const st=D.createElement('style');
 st.textContent='.vs-zoom{position:relative;z-index:50;transition:transform .45s ease;background:var(--bg,#fff);box-shadow:0 8px 40px #0004;border-radius:8px}.vs-zoom-bg{position:absolute;inset:0;z-index:40;background:#0006}svg.marks{display:none!important}.vs-check{position:absolute;z-index:45;width:28px;height:28px;border-radius:50%;background:var(--ok,#2e9d5b);color:#fff;font:700 18px/28px system-ui;text-align:center;box-shadow:0 2px 6px #0003;animation:vs-pop .3s ease}@keyframes vs-pop{from{transform:scale(.3);opacity:0}}.vs-pan{position:absolute;left:0;right:0;z-index:60;overflow:hidden;background:var(--bg,#fff);animation:vs-in .5s ease}.vs-pan img{height:100%;width:auto;max-width:none;display:block}@keyframes vs-in{from{opacity:0}}.vs-hl{outline:4px solid var(--emph,#d00);outline-offset:4px;border-radius:6px;background:color-mix(in srgb,var(--emph,#d00) 14%,transparent)!important;transition:outline-color .3s,background .3s}';
 D.head.appendChild(st)});
addEventListener('message',e=>{const m=e.data||{};if(m.type==='deck-pos')onPos(m)});
function key(e){if(e.key==='a')ws.send(JSON.stringify({type:'auto'}));if(e.key==='h')hud.classList.toggle('hide')}
addEventListener('keydown',key);d.addEventListener('load',()=>{try{d.contentWindow.addEventListener('keydown',key);d.contentWindow.focus()}catch(_){}});
</script></body></html>"""


# 発表者だけが見る画面（E）。発表者のノート PC で http://127.0.0.1:8766/presenter を開き、スライドはプロジェクターに出す
PRESENTER = """<!doctype html><html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>発表者の画面</title><style>
:root{--bg:#0f1115;--card:#181b22;--line:#2a2f3a;--fg:#e8eaf0;--sub:#9aa3b5;--ok:#3fb97a;--okbg:#14301f;--warn:#e0a52b;--qa:#5b8def;--accent:#ff7a45}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 "Hiragino Sans","BIZ UDPGothic",system-ui,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:14px 22px;border-bottom:1px solid var(--line)}
.mode{font-weight:700;padding:4px 12px;border-radius:999px;background:var(--accent);color:#111}.mode.qa{background:var(--qa);color:#fff}
.pill{padding:3px 10px;border-radius:999px;border:1px solid var(--line);color:var(--sub);font-size:13px}.pill.on{color:var(--ok);border-color:var(--ok)}.pill.off{color:var(--warn);border-color:var(--warn)}
#clock{margin-left:auto;font-size:30px;font-weight:700;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:18px;padding:18px 22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px}
.pg{color:var(--sub);font-size:14px}h1{font-size:28px;line-height:1.3;margin:2px 0 10px}
.bar{height:8px;background:var(--line);border-radius:99px;overflow:hidden;margin:8px 0 14px}.bar i{display:block;height:100%;background:var(--ok);width:0;transition:width .3s}
.src{font-size:13px;color:var(--sub);margin-bottom:6px}.warnbox{background:#3a2a07;color:#f4cf7a;border-radius:8px;padding:6px 10px;font-size:14px;margin-bottom:10px;display:none}
ul{list-style:none;margin:0;padding:0}.units li{display:flex;gap:10px;padding:8px 10px;border-radius:9px;margin:4px 0;font-size:18px}
.units li .m{flex:none;width:22px;height:22px;border-radius:50%;border:2px solid var(--line);margin-top:3px}
.units li.ok{background:var(--okbg);color:#bfe8cf}.units li.ok .m{background:var(--ok);border-color:var(--ok)}
.units li.next{outline:2px solid var(--accent)}.units li .cue{font-size:12px;color:var(--warn);margin-left:6px}
.dropped{margin-top:10px;font-size:13px;color:var(--sub)}
.next{color:var(--sub);font-size:15px;margin-top:12px}.next b{color:var(--fg)}
.heard{font-size:22px;line-height:1.45;min-height:2.9em}.act{color:var(--accent);font-weight:700;margin-top:6px}
.log li{display:grid;grid-template-columns:70px 1fr;gap:8px;padding:6px 0;border-top:1px solid var(--line);font-size:14px}.log time{color:var(--sub)}.log .a{color:var(--sub);font-size:12px}
.help{color:var(--sub);font-size:13px;line-height:1.8}.help b{color:var(--fg);font-weight:600}
@media (max-width:900px){main{grid-template-columns:1fr}}
</style></head><body>
<header><span class="mode" id="mode">発表モード</span><span class="pill" id="auto">自動送り</span><span class="pill" id="judge">判定</span><span id="clock">0:00</span><span id="qabtn" style="margin-left:auto;display:flex;gap:6px"><button onclick="fetch('/qa?do=enter')">質疑へ</button><button onclick="fetch('/qa?do=open')">次の質問へ</button><button onclick="fetch('/qa?do=cancel')">質問を取り消す</button><button onclick="fetch('/qa?do=close')">質疑を閉じる</button></span></header>
<main><section class="card"><div class="pg" id="pg">-</div><h1 id="title">準備中…</h1><div class="bar"><i id="bar"></i></div>
<div class="warnbox" id="warn"></div><div class="src" id="src"></div><ul class="units" id="units"></ul><div class="dropped" id="dropped"></div>
<div class="next">次の枚：<b id="next">-</b></div></section>
<section style="display:grid;gap:18px;align-content:start"><div class="card"><div class="pg">聞き取った言葉</div><div class="heard" id="last">-</div><div class="act" id="cmd"></div></div>
<div class="card"><div class="pg">最近の発言と動き</div><ul class="log" id="log"></ul></div>
<div class="card help"><b>次へ</b>「次お願いします」　<b>戻る</b>「戻して」　<b>飛ぶ</b>「〇〇のスライドに飛んで」<br><b>拡大</b>「〇〇を大きくして」／「元に戻して」　<b>動画</b>「動画を再生して」／「動画を止めて」<br><b>自動送り</b>「自動送りを止めて」／「再開して」　<b>質疑</b>「質疑応答に移ります」／「発表に戻ります」</div></section></main>
<script>
// 動きを発表者向けの言葉にする（内部の言い方：auto・zoom p2 [..]・goto 3 など）
const nice=c=>{c=String(c||'');const r=[[/^auto（追いつき後?）$/,'次へ（話が先へ進んだ）'],[/^auto$/,'次へ（自動）'],[/^next$/,'次へ'],[/^prev$/,'前へ'],
 [/^goto ([0-9]+)/,'$1 枚目へ'],[/^zoom.*（中央）/,'拡大（中央）'],[/^zoom/,'拡大'],[/^unzoom$/,'拡大を戻す'],[/^blackout$/,'画面を暗く／ぼかし'],
 [/^effect (.+)/,'$1'],[/^video play$/,'動画を再生'],[/^video pause$/,'動画を止める']];for(const [re,t] of r)if(re.test(c))return c.replace(re,t);return c};
const $=id=>document.getElementById(id),esc=t=>String(t||'').replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const ws=new WebSocket('ws://'+location.host+'/ws');
ws.onmessage=e=>{const m=JSON.parse(e.data);if(m.type!=='status')return;
 const qa=m.mode==='質疑';$('mode').textContent=qa?'質疑応答モード':'発表モード';$('mode').className='mode'+(qa?' qa':'');
 const auto=m.auto&&!m.manual&&!qa;$('auto').textContent=auto?'自動送り 入':'自動送り 切';$('auto').className='pill '+(auto?'on':'off');
 $('judge').textContent='判定の対象：'+(m.source||'-');
 $('pg').textContent=`${m.slide} / ${m.total}`;$('title').textContent=m.title||'-';$('next').textContent=m.next||'（最後の枚）';
 const u=m.units||[],ok=u.filter(x=>x[1]).length;$('bar').style.width=(u.length?ok/u.length*100:0)+'%';
 const firstNg=u.findIndex(x=>!x[1]),cues=m.cues||[];
 $('units').innerHTML=u.map(([t,o],i)=>`<li class="${o?'ok':''}${i===firstNg?' next':''}"><span class="m"></span><span>${esc(t)}${cues.includes(t)?'<span class="cue">合図</span>':''}</span></li>`).join('');
 $('src').textContent=u.length?`話した所 ${ok} / ${u.length}`:(m.source==='なし'?'この枚は判定するものが無い（「次」で進める）':'');
 const w=[];if(m.manual)w.push('手で進める枚（動画・実演・[手動]）：自動では送らない');if(qa)w.push('質疑応答モード：自動では送らない');if(!m.auto)w.push('自動送り 切');
 $('warn').style.display=w.length?'block':'none';$('warn').textContent=w.join('　');
 $('dropped').textContent=(m.dropped||[]).length?'読まなくてよい行（除いた）：'+m.dropped.join('／'):'';
 $('last').textContent=m.last?`「${m.last}」`:'-';$('cmd').textContent=m.cmd?'→ '+nice(m.cmd):'';
 $('log').innerHTML=(m.log||[]).slice().reverse().map(([t,x,a])=>`<li><time>${t}</time><div>${esc(x)}<div class="a">${esc(nice(a))}</div></div></li>`).join('');
 const s=m.elapsed||0;$('clock').textContent=Math.floor(s/60)+':'+String(s%60).padStart(2,'0')};
</script></body></html>"""


async def index(_):
    # 聴衆に見えるスライドの画面。発表モードでは左下の表示を隠す（VOICE_SLIDES_HUD=1 のときだけ出す）
    page = PAGE.replace("__PAN__", json.dumps(PAN, ensure_ascii=False))
    page = page if HUD else page.replace('<div id="hud">', '<div id="hud" class="hide">')
    return web.Response(text=page, content_type="text/html")


async def presenter(_):
    return web.Response(text=PRESENTER, content_type="text/html")


async def deck_page(_):
    return web.FileResponse(DECK_HTML)


async def qa_ctl(request):
    do = request.query.get("do", "")
    if do not in ("enter", "open", "cancel", "close"):
        return web.Response(status=400, text="do=enter|open|cancel|close")
    audio_q.put(("qa_ctl", do))
    return web.Response(text=f"ok {do}")


async def ws_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    clients.add(ws)
    status()
    async for msg in ws:
        m = json.loads(msg.data)
        if m.get("type") == "pos" and m.get("key"):
            on_position(m["key"], m.get("i", 0))
        elif m.get("type") == "auto":
            state["auto"] = not state["auto"]; status()
    clients.discard(ws)
    return ws


async def main():
    global loop
    loop = asyncio.get_running_loop()
    if not CANVA and not DECK_HTML.exists():
        sys.exit(f"{DECK_HTML} が無い。先に node kit/build.mjs <deck.html> で組む")
    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/deck", deck_page), web.get("/presenter", presenter), web.get("/ws", ws_handler), web.get("/qa", qa_ctl)])
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    print(f"http://127.0.0.1:{PORT} を開く（台本の判定：{JUDGE}）", flush=True)
    threading.Thread(target=worker, daemon=True).start()
    fake = os.environ.get("VOICE_SLIDES_WAV")   # 試験用：マイクの代わりに 16kHz の wav を実時間で流す
    if fake:
        threading.Thread(target=play_file, args=(fake,), daemon=True).start()
        await asyncio.Event().wait()
    dev = os.environ.get("VOICE_SLIDES_INPUT") or None   # 入力の装置（名前の一部か番号）。既定は Mac の既定の入力
    print(f"マイク：{sd.query_devices(dev, 'input')['name']}　記録：{LOG_PATH}")
    with sd.InputStream(samplerate=RATE, channels=1, dtype="float32", blocksize=1600, callback=on_audio, device=dev):
        await asyncio.Event().wait()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
