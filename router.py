# 発話1つを「スライドへの命令」か「ただの発表の話」かに分け、命令なら next / prev / goto / blackout を返す。
# 分担（2026-10-28 の評価から。LFM3 だけの版は router_llm_only.py）：
#   - 命令かどうか・どの操作か → コードの決まり（LFM3 に任せると台本の文を 13〜15/67 件、命令と取り違えた）
#   - 「〇〇のスライド」の行き先 → LFM3 に題名の一覧から選ばせる（言葉の意味で探すところだけ）
# LFM3（llama-server, 127.0.0.1:8091）。起動は ~/Playground/pocs/2026-10-lfm3-tryout/serve.sh
import json
import re
import urllib.request

URL = "http://localhost:8091/v1/chat/completions"

# 操作の決まり。上から順に当てる
BLACKOUT = re.compile(r"暗く|明るく|(画面|スライド)を?(消して|消す|戻して)")
FIRST = re.compile(r"表紙|最初の(スライド|ページ)|最初に戻")
TARGET = re.compile(r"(.+?)(の)?(スライド|ページ|ところ|話)(に|を|へ)(戻|飛|出|見せ|映)")
# 「三枚目」「3ページ目」「12ページに飛んで」も番号で飛ぶ（2026-11-05 練習で「三枚目に飛んで」「3ページ目に飛んで」を拾わなかった）
PAGE_NO = re.compile(r"([0-9０-９]+|[一二三四五六七八九十]+)\s*(?:枚目|ページ目?|番目のスライド)(?:の?スライド)?\s*(?:に|へ|を|まで)?\s*(?:飛|戻|行|移|出|見せ|映|開|表示|取って|お願い)")
PAGE_ONLY = re.compile(r"^\s*(?:じゃあ|では)?\s*([0-9０-９]+|[一二三四五六七八九十]+)\s*(?:枚目|ページ目?)(?:を?お願いします?|で|です)?[。、]?\s*$")
# 番号だけでは飛ばない：「効果検証どこだ、8枚10枚目ぐらいか」で 10 枚目へ飛んだ（2026-11-05）。頼む言い方か、番号だけの短い発話のときだけ
KANJI = {c: i for i, c in enumerate("〇一二三四五六七八九")}


def _num(x):
    x = x.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
    if x.isdigit():
        return int(x)
    if "十" in x:   # 十・十二・二十
        a, _, b = x.partition("十")
        return (KANJI.get(a, 1) if a else 1) * 10 + (KANJI.get(b, 0) if b else 0)
    return KANJI.get(x)
# Canva のマジックショートカット（発表画面の一覧のボタンを押す。Egatari では何もしない）
EFFECT = re.compile(r"(吹雪|ドラムロール|カーテンコール|ぼかし|マイクドロップ)")   # 「紙吹雪」は「神吹雪」と聞き違えたので「吹雪」で拾う
# 動画の再生・停止（2026-11-04 本人：「デモ動画をご覧ください」など、動画を見る・再生に近い言い方で再生する）。
# 台本の中で言う言葉なので、台本に近くても命令として通す（app.py）
VIDEO_STOP = re.compile(r"(動画|映像|ムービー|再生)[^。]{0,6}(止め|停止|ストップ)|一時停止")
VIDEO_PLAY = re.compile(r"(動画|映像|ムービー|デモ)[^。]{0,10}(ご覧|再生|見て|見ていただ|流し|流れ|スタート)|再生(して|します|お願い)")
# 発表モードと質疑応答モード（2026-11-04 本人：二つに分かれている前提。発表モードでは聴衆側に何も出さない）
# 台本の最後に書く言い方でもあるので、台本に近くても命令として通す（app.py）
QA_ON = re.compile(r"ご(清聴|静聴|成長|せいちょう)(を)?ありがとう|質疑(応答)?(に|へ)?(入り|入ります|移り|移ります|うつり|始め)|質疑応答の時間|ご?質問(を|は)?(お受け|受け付け|ありますか|ございますか|どうぞ)")
QA_OFF = re.compile(r"質疑(応答)?(を|は)?(終わ|終了|締め)|発表に戻(り|ります|って)")
# 自動送りの入／切（2026-11-04。実演の前などに声で切る）
AUTO_OFF = re.compile(r"自動送り(を|は)?(止め|とめ|切っ|切り|オフ|停止|やめ)")
AUTO_ON = re.compile(r"自動送り(を|は)?(再開|入れ|戻し|オン|始め|つけ)")
# 図・表の拡大と、元に戻す（拡大の「戻して」は前へ戻るより先に当てる）
UNZOOM = re.compile(r"(元に|もとに)戻|小さく|縮小|拡大を?(戻|やめ|解除|終)")
ZOOM = re.compile(r"(大きく|拡大|アップに?)(して|お願い|で)")
PREV = re.compile(r"戻(して|って)|前の(スライド|ページ)|さっきの(スライド|ページ)")
# 「戻ります」「戻る」は台本や話の中にも出る（「レポミルに戻ります」で戻ってしまった、2026-10-29 のマイク試験）。短い発話のときだけ命令とみなす
PREV_SHORT = re.compile(r"戻(ります|る)")
SHORT = 10
# 「進めて」「送って」は頼む形（ください・お願い・言い切り）だけ。「そのまま進めていくので」を next にした（2026-11-05 練習）
NEXT = re.compile(r"次(のスライド|のページ|へ|に?を?お願い|に(行|進)|行)|(スライド|ページ)を?(進め|送)|(進めて|送って)(?!い|る|た|おき|おく|おい|も|は|か|ま)")
# 話の流れを言っているだけの「次に進んでいくとして」「次に行くと」「進めていく」は送らない（2026-11-05 練習で 2 回送った）
NEXT_TALK = re.compile(r"(進|行|送|戻)(んで|って|めて)(い[くきけこっ]|る|た|お[きくい]|も|は|き|く(?!ださ)|こ|ちゃ|しま)|(進|行|戻)(くと|けば|めば|むと|ると|れば|ったら|んだら)")


def pick_slide(text, slides):
    """発話が指している行き先を、題名の一覧から LFM3 に選ばせる（goto の引数を題名の enum にする）。
    番号つきの選択肢や json_schema で選ばせると 1/10・7/10 だったが、この形だと 10/10 だった（2026-10-28）"""
    tool = {"type": "function", "function": {"name": "goto", "description": "スライドへ飛ぶ",
            "parameters": {"type": "object", "properties": {"title": {"type": "string", "enum": slides}}, "required": ["title"]}}}
    body = {
        "messages": [{"role": "system", "content": "発表者が見たいスライドを選んで goto を呼ぶ。"}, {"role": "user", "content": text}],
        "tools": [tool], "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 128,
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            m = json.load(r)["choices"][0]["message"]
        title = json.loads(m["tool_calls"][0]["function"]["arguments"])["title"]
        return slides.index(title) + 1
    except (KeyError, IndexError, ValueError, json.JSONDecodeError, OSError):   # LFM3 が落ちていても止まらない
        return None


def title_hit(name, slides):
    """言った名前が題名に入っている（「評価の」→「評価の方法」）か、題名が言った名前に入っているなら、その枚。1 つに決まるときだけ"""
    name = re.sub(r"^(じゃあ|では|えー+と?|あの+)[、\s]*", "", name.strip()).strip("、 ")
    if len(name) < 2:
        return None
    hits = [i + 1 for i, t in enumerate(slides) if t and (name in t or t in name)]
    return hits[0] if len(hits) == 1 else None


def route(text, slides, cur, mode="rules", labels=None):
    """labels：行き先を LFM3 に選ばせるときの候補（題名＋メモの最初の文。題名に無い言葉でも選べるように。2026-11-05）"""
    """返り値：{"cmd": None|"next"|"prev"|"goto"|"blackout"|"zoom"|"unzoom"|"effect"|"video"|"mode"|"auto", "slide": int|None, "gated": bool[, "name": 効果の名前]}"""
    t = text.strip()
    m = EFFECT.search(t)
    if m:
        return {"cmd": "effect", "slide": None, "gated": False, "name": "紙吹雪" if m.group(1) == "吹雪" else m.group(1)}
    if AUTO_OFF.search(t):
        return {"cmd": "auto", "slide": None, "gated": False, "on": False}
    if AUTO_ON.search(t):
        return {"cmd": "auto", "slide": None, "gated": False, "on": True}
    if QA_OFF.search(t):
        return {"cmd": "mode", "slide": None, "gated": False, "mode": "発表"}
    if QA_ON.search(t):
        return {"cmd": "mode", "slide": None, "gated": False, "mode": "質疑"}
    if VIDEO_STOP.search(t):
        return {"cmd": "video", "slide": None, "gated": False, "action": "pause"}
    if VIDEO_PLAY.search(t):
        return {"cmd": "video", "slide": None, "gated": False, "action": "play"}
    if BLACKOUT.search(t):
        return {"cmd": "blackout", "slide": None, "gated": False}
    if FIRST.search(t):
        return {"cmd": "goto", "slide": 1, "gated": False}
    if UNZOOM.search(t):
        return {"cmd": "unzoom", "slide": None, "gated": False}
    if ZOOM.search(t):
        return {"cmd": "zoom", "slide": None, "gated": False}
    if re.search(r"(前|さっき)の(スライド|ページ)", t) and PREV.search(t):   # 「前のスライドに戻って」は行き先選びに回さない
        return {"cmd": "prev", "slide": None, "gated": False}
    m = PAGE_NO.search(t) or PAGE_ONLY.search(t)
    if m and _num(m.group(1)):
        return {"cmd": "goto", "slide": _num(m.group(1)), "gated": False}
    m = TARGET.search(t)
    if m:
        n = title_hit(m.group(1), slides) or pick_slide(t, labels or slides)
        if n:
            return {"cmd": "goto", "slide": n, "gated": False}
    if (PREV.search(t) and not NEXT_TALK.search(t)) or (PREV_SHORT.search(t) and len(t) <= SHORT):
        return {"cmd": "prev", "slide": None, "gated": False}
    if NEXT.search(t) and not NEXT_TALK.search(t):
        return {"cmd": "next", "slide": None, "gated": False}
    return {"cmd": None, "slide": None, "gated": True}
