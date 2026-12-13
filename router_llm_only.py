# 発話1つを「スライドへの命令」か「ただの発表の話」かに分け、命令なら道具（next / prev / goto / blackout）を呼ぶ。
# LFM3（llama-server, 127.0.0.1:8091）を使う。起動は ~/Playground/pocs/2026-10-lfm3-tryout/serve.sh
import json
import re
import urllib.request

URL = "http://localhost:8091/v1/chat/completions"

TOOLS = [
    {"type": "function", "function": {"name": "talk", "description": "操作の依頼ではない。発表の中身を話しているだけ（説明・数字の紹介・「次に〜を見ます」のような話の流れ）", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "next", "description": "次へ進める（次のステップ・次のスライド）", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "prev", "description": "1つ前に戻す", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "goto", "description": "指定したスライドへ飛ぶ",
        "parameters": {"type": "object", "properties": {"slide": {"type": "integer", "description": "スライドの番号（1から）"}}, "required": ["slide"]}}},
    {"type": "function", "function": {"name": "blackout", "description": "画面を暗くする／暗いのを戻す", "parameters": {"type": "object", "properties": {}}}},
]

SYS = """あなたは発表スライドの操作係。発表者の発話を1つずつ受け取る。
発話ごとに、道具を必ず1つ選んで呼ぶ。
- 発表者がスライドの操作を頼んだ → next / prev / goto / blackout（例：「次のスライドお願いします」→ next、「1枚戻して」→ prev、「市場のスライドに飛んで」→ goto、「画面を暗くして」→ blackout）
- 発表の中身を話しているだけ → talk（例：「次が数字の転記の誤りです」「まず月報の時間を見ます」「前の年より増えています」）

スライドの一覧（今は {cur} 枚目）：
{slides}"""

# 命令らしい語。keyword モードでは、これを含む発話だけを LFM3 に渡す（判断の前にコードで絞る）
GATE = re.compile(r"スライド|ページ|枚目|表紙|最初の|戻(して|って|る|り)|進(めて|んで)|飛(んで|ばして)|送(って|る)|次へ|次(を)?お願い|次に行|次行|暗く|明るく|(画面|スライド)を?(消|戻|出)|出して")


def tools_for(slides):
    tools = json.loads(json.dumps(TOOLS))
    names = [f"{i + 1}. {t}" + ("（表紙・最初）" if i == 0 else "") for i, t in enumerate(slides)]
    tools[3]["function"]["parameters"] = {"type": "object", "properties": {"title": {"type": "string", "enum": list(slides)}}, "required": ["title"]}
    return tools


def route(text, slides, cur, mode="llm"):
    """返り値：{"cmd": None|"next"|"prev"|"goto"|"blackout", "slide": int|None, "gated": bool}"""
    if mode == "keyword" and not GATE.search(text):
        return {"cmd": None, "slide": None, "gated": True}
    listing = "\n".join(slides)
    body = {
        "messages": [{"role": "system", "content": SYS.format(cur=cur, slides=listing)}, {"role": "user", "content": text}],
        "tools": tools_for(slides),
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": False},
        "max_tokens": 256,
    }
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        m = json.load(r)["choices"][0]["message"]
    calls = m.get("tool_calls") or []
    if not calls or calls[0]["function"]["name"] == "talk":
        return {"cmd": None, "slide": None, "gated": False}
    c = calls[0]["function"]
    try:
        args = json.loads(c.get("arguments") or "{}")
    except json.JSONDecodeError:
        args = {}
    slide = slides.index(args["title"]) + 1 if args.get("title") in slides else None
    return {"cmd": c["name"], "slide": slide, "gated": False}
