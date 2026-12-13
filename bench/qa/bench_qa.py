# 質疑応答モードで、聴衆の質問（音声認識の文字）を、画面に出す短い疑問文に書き直すモデルを比べる
#   python bench_qa.py <ラベル> [--url http://127.0.0.1:8768] [--mode tool|plain]
# 見るもの：答えを作っていないか（書き直しの文字の 2 つ組のうち、元の質問に無いものの割合＝足した割合）、疑問文か、40 字以内か、時間
import argparse, json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core import bigrams

Q = [
    "えーとあのブースの体験って高校生一人あたり何分くらいかかる想定なんでしょうかあと何人くらい同時にできますか",
    "重機ゲームの点数ってどうやって決めてるんですか",
    "すいません、さっきの7月の求人公開っていうのは、この会社の求人ってことですか",
    "あの、地盤診断のジースペースって、高校生が自分の家の住所を入れても大丈夫なんでしょうか、個人情報とか",
    "効果の確かめ方で、体験した人としていない人を比べるってありましたけど、何人くらい集める予定ですか",
    "ゲームはスマホでも遊べるって話でしたけど、ブースに来られない人にも公開するんですか",
    "えっと、会社の方はこのブースを自分たちで続けられそうって言ってるんですか",
    "模型の3Dプリンターって、大学の設備を使うんですか、それとも外に頼むんですか",
    "高校生がメインってことですけど、中学生とかも対象になりますか",
    "あのー、そもそもなんで説明会じゃなくて体験なんですか、説明会に出る方が簡単じゃないですか",
]
SYS = "聴衆の質問を、画面に出すために短く書き直す。答えは書かない。質問に無い内容を足さない。疑問文のまま、40字以内。"
TOOL = {"type": "function", "function": {"name": "show_question", "description": "聴衆の質問を画面に出す",
        "parameters": {"type": "object", "properties": {"question": {"type": "string", "description": "質問を40字以内で。疑問文のまま"}}, "required": ["question"]}}}


def ask(url, mode, q):
    body = {"messages": [{"role": "system", "content": SYS + (" show_question を呼ぶ。" if mode == "tool" else " 書き直した質問の文だけを答える。")},
                         {"role": "user", "content": q}],
            "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 120, "temperature": 0.1}
    if mode == "tool":
        body |= {"tools": [TOOL], "tool_choice": "required"}
    t0 = time.time()
    with urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=60) as r:
        m = json.load(r)["choices"][0]["message"]
    dt = time.time() - t0
    try:
        out = json.loads(m["tool_calls"][0]["function"]["arguments"])["question"] if mode == "tool" else m["content"]
    except Exception:
        out = (m.get("content") or "").strip()
    return out.strip().split("\n")[0], dt


ap = argparse.ArgumentParser(); ap.add_argument("label"); ap.add_argument("--url", default="http://127.0.0.1:8768"); ap.add_argument("--mode", default="tool")
a = ap.parse_args()
rows = []
for q in Q:
    out, dt = ask(a.url, a.mode, q)
    g = bigrams(out); added = len(g - bigrams(q)) / max(1, len(g))
    isq = out.rstrip().endswith(("？", "?", "か", "か。"))
    rows.append((added, isq, len(out), dt)); print(f"{dt:5.2f}s 足した{added:.2f} {'?' if isq else '×'} {len(out):2d}字 | {out}", flush=True)
n = len(rows)
print(f"== {a.label}（{a.mode}）：足した割合 平均 {sum(r[0] for r in rows)/n:.2f}・0.5超 {sum(r[0] > 0.5 for r in rows)}/{n}　疑問文 {sum(r[1] for r in rows)}/{n}　40字以内 {sum(r[2] <= 40 for r in rows)}/{n}　時間 中央値 {sorted(r[3] for r in rows)[n//2]:.2f}s")
