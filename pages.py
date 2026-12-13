# 1 枚ごとに「何を全部話したら進むか」を決める（2026-11-04 に本人が決めた仕様：A3＋B＋D）
#   A3：その枚に発表者メモ（原稿）があればメモ、無ければスライドに書かれた文字を、判定の対象にする
#   B ：読まなくてよい文字を除く。B1 決まりで自動で除く（※・出典・URL・ページ番号・2 字以下など）、
#       B2 メモに「[読まない] 語句、語句」と書いた語句を含む行も除く
#   D ：手で進める枚。動画のある枚と、メモに「[手動]」と書いた枚は自動では送らない（声・キーの命令は効く）
#   メモの [ ] と 〔 〕 の中（話さない指示）は、判定から外す
#   [合図]：メモに「[合図] 以上で、重機ゲームの実演を終わります。」と書いた文（次の「。」まで）は、判定モデルではなく
#           音声認識の文字で「その言い方を実際に言ったか」で確かめる（実演中のアドリブで誤って埋まらないように。2026-11-04）
import re

CUE = re.compile(r"(?:\[合図\]|［合図］)\s*([^。！？\[［〔]*[。！？]?)")
SKIP_ANY = re.compile(r"(?:\[読まない\]|［読まない］)\s*([^\[［〔\n]*)")
MANUAL = re.compile(r"\[手動\]|［手動］")
STAGE = re.compile(r"\[[^\]]*\]|［[^］]*］|〔[^〕]*〕")
AUTO_SKIP = [
    re.compile(r"^[※＊*]"),                                   # 注記
    re.compile(r"出典|参考文献|引用元|^Source|©|Copyright|https?://|www\.", re.I),
    re.compile(r"^\s*(?:p\.?\s*)?\d+\s*(?:/\s*\d+)?\s*$", re.I),  # ページ番号
]


def parse_notes(notes):
    """発表者メモ → (判定に使う原稿, 読まない語句の一覧, 手動の枚か, 合図の文の一覧)"""
    notes = notes or ""
    skip = []
    # 「[読まない] 語句、語句」は行の途中にあってもよい（台本ファイルでは 1 枚のメモが 1 行になる）。次の [ か 〔 か改行までが語句
    for m in SKIP_ANY.finditer(notes):
        skip += [w.strip() for w in re.split(r"[、,，/／]", m.group(1)) if w.strip()]
    text = SKIP_ANY.sub("", notes)
    manual = bool(MANUAL.search(text))
    cues = [m.group(1).strip() for m in CUE.finditer(text) if m.group(1).strip()]
    text = CUE.sub(lambda m: m.group(1), text)   # 合図の文そのものは台本に残す（話す文なので）
    script = re.sub(r"\s+", " ", STAGE.sub("", text)).strip()
    return script, skip, manual, cues


def slide_lines(lines, skip=()):
    """スライドの文字の行から、読まなくてよい行を除く（B1＋B2）。(残す行, 除いた行)"""
    keep, dropped = [], []
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        core = re.sub(r"[\s、。・：:（）()「」]", "", s)
        # 2 字以下でも、数字を含む行（表の「10 日」など）は残す
        if (len(core) <= 2 and not re.search(r"\d", core)) or any(p.search(s) for p in AUTO_SKIP) or any(w and w in s for w in skip):
            dropped.append(s)
        else:
            keep.append(s)
    return keep, dropped


def page_target(notes, lines, videos=0):
    """1 枚の判定の対象を決める（A3）。返り値：{source: メモ|スライド|なし, text: 判定に渡す文, manual, dropped: 除いた行}"""
    script, skip, manual, cues = parse_notes(notes)
    manual = manual or videos > 0
    if script:
        return {"source": "メモ", "text": script, "manual": manual, "dropped": [], "cues": cues}
    keep, dropped = slide_lines(lines or [], skip)
    if keep:
        # 行ごとに 1 つの情報のまとまりにする（core.units は「。」で区切る）
        text = "".join(k if k.endswith(("。", "！", "？")) else k + "。" for k in keep)
        return {"source": "スライド", "text": text, "manual": manual, "dropped": dropped, "cues": cues}
    return {"source": "なし", "text": "", "manual": manual, "dropped": dropped, "cues": cues}
