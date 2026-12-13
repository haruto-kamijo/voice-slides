# 質疑応答モードで聴衆に出すもの（2026-11-05 本人：質問の要約と、発表者が言っていることの字幕）
#   - 質問らしい発話（「〜ですか」「〜でしょうか」「教えてください」など）を拾い、直前の発話とつないで、手元の LLM（LFM3、8091）で短い疑問文に書き直す
#   - LFM3 にふつうに要約させると答えを作ってしまった（「30分で、同時に最大50人」など）。道具の引数で答えさせると中身を足さずに書き直せた。
#     それでも、書き直した文が元の質問と文字の上で重なっていなければ、元の質問から言いよどみを除いたものをそのまま出す
#   - 誰が話したか（発表者か聴衆か）はまだ見分けない
import json
import re
import urllib.request

from core import bigrams, numbers

URL = "http://localhost:8091/v1/chat/completions"   # 比べる試験のあとで差し替えるかもしれない（bench/qa）
QUESTION = re.compile(r"(ですか|ますか|でしょうか|ませんか|のですか|んですか|か？|\?|？|教えて(ください|もらえ|いただ)|聞きたい|伺いたい|どう(なって|やって|して)|なぜ|どうして|何(分|人|回|が|を|で)|いつ|どこ)")
NEG = re.compile(r"(な[いかくけ]|ません|ず[にも]?|ぬ)")
FILLER = re.compile(r"^(えー+と?|あの+|その+|ええと|すいません|すみません|はい)[、,\s]*|(えー+と?|あの+)[、,\s]*")


# 質疑の流れ（2026-11-08 本人）：呼びかけ（「質問はありますか」）→ 質問を 1 つ固定 → 回答は字幕 →「次の質問お願いします」で次へ。
# 誤って質問を固定しない・回答の途中で終わらせない、を優先する。終わりは推し量らず、はっきりした言葉のときだけ
INVITE = re.compile(r"(ご?質問|ご意見|ご感想)(など|とか)?(は|が|を)?\s*(何か)?\s*(あります|ございます|ありません|ござい?ません|おありです)(でしょう)?か"
                    r"|(ご?質問)(を|は)?\s*(お受け|受け付け|どうぞ|お願いします)|(ご?質問)(の|が)?(ある|おあり)の?方|手を(挙げ|あげ)て|いかがでしょうか")
NEXT_Q = re.compile(r"次の(ご?質問|方|かた)|(ほか|他)に(も)?(ご?質問|ありま)|(ご?質問は)?以上で(よろしい|大丈夫)|(回答|お答え)は以上")
# 聞く側の切り出し（「〜について質問があるのですが」）。呼びかけと同じく受付にする（2026-11-08 練習）
ASK_IN = re.compile(r"(ご?質問|お聞きしたいこと|聞きたいこと)(が|を)?\s*(あり|ある|一つ|ひとつ|1つ|させ|して(も)?(いい|よろし))|お(聞き|伺い)したい(の|ん)?ですが|聞きたい(の|ん)ですが")
CANCEL = re.compile(r"(今|いま)の(は|って)\s*(ご?質問)?\s*(じゃ|では|で?は)な|質問を?(取り消|消して|消す)|(取り消し|とりけし)(て|ます)")
# 文の終わりが質問の形のときだけ（文の途中の「何人」「いつ」では質問にしない）
Q_END = re.compile(r"(ですか|ますか|でしょうか|ませんか|んですか|のですか|ないですか|ですかね|でしょうかね|かね|か[？?]|[？?]"
                   r"|教えて(ください|いただけますか|もらえますか|いただきたいです)|(聞き|伺い|知り|お聞きし)たいです)\s*[。、]?\s*$")


def is_question(text):
    return bool(QUESTION.search(text))


def is_question_strict(text):
    """質問として固定してよいか：言いよどみを除いて 6 字以上、文の終わりが質問の形、呼びかけ・次へ・取り消しの言葉でない"""
    t = clean(text)
    return (len(t) >= 6 and bool(Q_END.search(t)) and not (INVITE.search(t) or NEXT_Q.search(t) or CANCEL.search(t))
            and not CHECK.search(t) and not ASK_IN.search(t))


# 発表者の確かめの言葉（質問として固定しない）
CHECK = re.compile(r"^(皆さん|みなさん)?[、\s]*(聞こえ|見え|わかり|分かり|よろしい|大丈夫|いい|よろし)(ます|です)?(でしょう)?か[？?]?$")


def clean(text):
    t = FILLER.sub("", text.strip())
    return t if len(t) <= 60 else t[:58] + "…"


def summarize(text, timeout=4, context=""):
    """質問を聴衆に見せる短い疑問文にする。LFM3 が使えない・中身が離れたときは clean(text)。
    context（今の枚の発表メモ・固有名詞）を渡すと、音声認識の聞き違い（「外算」→「概算」、「67版」→「6〜7班」）を
    その中の言葉で直させる（2026-11-08 本人：聞き取った文字をそのまま使わない方法）。直したあとの文字・数は、元の質問か context にあればよい"""
    tool = {"type": "function", "function": {"name": "show_question", "description": "聴衆の質問を画面に出す",
            "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "質問を40字以内で。疑問文のまま"}},
                           "required": ["question"]}}}
    sysmsg = "聴衆の質問を、画面に出すために短く書き直して show_question を呼ぶ。答えは書かない。質問に無い内容を足さない。"
    user = text
    if context:
        sysmsg += ("質問は音声認識の文字なので聞き違いがある。発表の資料に同じ音・似た音の言葉があれば、資料の書き方に直す"
                   "（例：外算→概算、れん画→れんが）。資料の内容を質問に足さない。")
        user = f"発表の資料：{context[:600]}\n\n聴衆の質問（音声認識）：{text}"
    body = {"messages": [{"role": "system", "content": sysmsg}, {"role": "user", "content": user}],
            "tools": [tool], "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 100, "temperature": 0.1}
    try:
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            m = json.load(r)["choices"][0]["message"]
        q = json.loads(m["tool_calls"][0]["function"]["arguments"])["question"].strip()
        g = bigrams(q)
        neg = lambda x: bool(NEG.search(x))
        # 書き直しの文字の半分以上が元の質問にあり（作り話でない）、数と否定が元と同じ
        # （2026-11-08：「10人来て4人が知っていたら」→「4人が知らなかった」と意味が逆になった）
        src = text + context   # 直した言葉は資料にあればよい
        if q and g and len(g & bigrams(text)) / len(g) >= (0.35 if context else 0.5) and len(g & bigrams(src)) / len(g) >= 0.6 \
                and numbers(q) <= numbers(src) and neg(q) == neg(clean(text)):   # 「すいません」の否定は数えない
            return q
    except Exception:
        pass
    return clean(text)


def summarize_answer(question, answer, timeout=4):
    """回答の要点を 1 文に（区切りごとに字幕が消えるので、2026-11-08 本人の希望）。作り話・数や否定の食い違いがあれば None"""
    tool = {"type": "function", "function": {"name": "show_answer", "description": "回答の要点を画面に出す",
            "parameters": {"type": "object", "properties": {"point": {"type": "string", "description": "回答の要点を40字以内で。回答に無いことは書かない"}},
                           "required": ["point"]}}}
    body = {"messages": [{"role": "system", "content": "発表者の回答（音声認識の文字）から要点を短くまとめて show_answer を呼ぶ。回答に無い内容を足さない。"},
                         {"role": "user", "content": f"質問：{question}\n回答：{answer}"}],
            "tools": [tool], "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 100, "temperature": 0.1}
    try:
        req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            m = json.load(r)["choices"][0]["message"]
        p = json.loads(m["tool_calls"][0]["function"]["arguments"])["point"].strip()
        g = bigrams(p)
        neg = lambda x: bool(NEG.search(x))
        if p and g and len(g & bigrams(answer)) / len(g) >= 0.5 and numbers(p) <= numbers(answer) and neg(p) == neg(clean(answer)):
            return p
    except Exception:
        pass
    return None


_C = re.compile(r"[一-龥々ァ-ヶーA-Za-z0-9０-９]")


def content_bigrams(t):
    """中身の言葉（漢字・カタカナ・英数字）の 2 文字の組。「ですか」のような共通の言葉は数えない"""
    return {t[i:i + 2] for i in range(len(t) - 1) if _C.match(t[i]) and _C.match(t[i + 1])}
