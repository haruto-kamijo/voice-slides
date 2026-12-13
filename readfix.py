# 聞き違いを読み（カタカナ）で直す（2026-11-08）。発表メモに出てくる言葉（名詞のつながり、3 字以上）と、聞き取った文字の名詞のつながりの
# 読みが同じ（6 音以上なら 1 音違いまで）で、字が違うときだけ、メモの書き方に置きかえる。例：柴田南高校 → 新発田南高校（どちらもシバタミナミコウコウ）
#   - 読みは fugashi＋unidic-lite（MIT・BSD）。読みの無い語（カタカナ語・数字）はそのままの字を読みとする
#   - 読みが辞書で外れる語（「外算」→ソトサン）は直せないので、デッキの fixes.txt（決まった置きかえ）と併せて使う
#   - メモに無い言葉には直さない。聞き取った字がメモに出てくるなら直さない
import re

import fugashi

_T = fugashi.Tagger()
_KANA = str.maketrans({chr(c): chr(c + 0x60) for c in range(0x3041, 0x3097)})   # ひらがな → カタカナ
_HAS = re.compile(r"[一-龥々ァ-ヶ]")


def _read(w):
    k = w.feature.kana
    return k if k and k != "*" else w.surface.translate(_KANA)


def _noun_runs(text, max_len=5):
    """名詞（接尾辞・接頭辞を含む）のつながり → [(字, 読み, 始まり, 終わり)]。1〜max_len 語のすべての並び"""
    ws, pos, out = [], 0, []
    for w in _T(text):
        i = text.find(w.surface, pos)
        pos = i + len(w.surface)
        ws.append((w, i, pos))
    runs, cur = [], []
    for w, a, b in ws:
        if w.feature.pos1 in ("名詞", "接尾辞", "接頭辞"):
            cur.append((w, a, b))
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    for r in runs:
        for i in range(len(r)):
            for j in range(i + 1, min(len(r), i + max_len) + 1):
                a, b = r[i][1], r[j - 1][2]
                out.append((text[a:b], "".join(_read(w) for w, _, _ in r[i:j]), a, b))
    return out


def _close(a, b):
    """読みが同じか、6 音以上で同じ長さの 1 音違い。抜け・足しは許さない（「再来年度」サライネンド → 「来年度」ライネンドと意味が変わった）"""
    if a == b:
        return True
    return len(a) >= 6 and len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


class ReadFix:
    def __init__(self, notes_text):
        self.text = notes_text
        terms = {}
        for surf, rd, _, _ in _noun_runs(notes_text):
            if len(surf) >= 3 and _HAS.search(surf) and len(rd) >= 4:
                terms.setdefault(rd, surf)
        self.terms = terms   # 読み → メモの書き方

    def __call__(self, text):
        if not text:
            return text
        best = []
        for surf, rd, a, b in _noun_runs(text):
            if len(surf) < 2 or surf in self.text:
                continue
            hit = self.terms.get(rd) or next((t for r, t in self.terms.items() if _close(rd, r)), None)
            if hit and hit != surf:
                best.append((a, b, hit))
        # 長い並びを優先し、重ならないように後ろから置きかえる
        best.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
        used, keep = set(), []
        for a, b, h in best:
            if not used & set(range(a, b)):
                used |= set(range(a, b))
                keep.append((a, b, h))
        for a, b, h in sorted(keep, reverse=True):
            text = text[:a] + h + text[b:]
        return text
