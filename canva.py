# Chrome で開いた Canva の発表画面を動かす（AppleScript の execute javascript。Chrome の「表示 > デベロッパー > Apple Events からの JavaScript を許可」が要る）
#   - 今のページ：「ページ1/4に移動」のボタンの aria-label。送り：「次のページ」「前のページ」のボタン。飛ぶ：差の回数だけ押す
#   - Canva の要素アニメーションは発表中にクリックで起こせない（Canva ヘルプ）。代わりに：
#       マジックショートカット（紙吹雪・ドラムロール・ぼかし など）は、発表画面の一覧のボタンを押して起こす（作ったキーは無視された）
#       拡大は、発表画面の表示そのものを CSS で大きくする（Canva の機能ではない）
#   2026-11-01：編集画面・全画面の発表画面とも、次・前・飛ぶが動いた（押してから表示が変わるまで 0.5 秒ほど）
#   拡大：スライドの層は深さ 21〜35 に同じ大きさで重なる。Canva の !important に負けないよう important で入れる。
#        Chrome の窓が隠れているとページの動き（transition）が止まるので、見えていないときは動きを付けずに大きくする
import hashlib
import json
import os
import subprocess
import tempfile
import time

CTL = r"""
window.__vs = (cmd, a) => {
  const pos = () => { const b = document.querySelector('button[aria-label^="ページ"][aria-label*="に移動"]');
    const m = b && b.getAttribute("aria-label").match(/(\d+)\/(\d+)/); return m ? [+m[1], +m[2]] : null; };
  const click = l => { const b = document.querySelector(`button[aria-label^="${l}"]`); if (b) b.click(); };
  const stage = () => {   // 発表中のスライドの描画：画面の中央の要素から上へたどり、16:9 でスライドの文字を全部含む一番内側の層を取り、
    // そこから親が overflow:hidden の層まで上がる（拡大した分がスライドの枠の中に収まる）。2026-11-01 の Canva では深さ 21〜35 に同じ大きさの層が重なっていた
    const el = document.elementFromPoint(innerWidth / 2, innerHeight / 2); if (!el) return null;
    const chain = []; for (let e = el; e; e = e.parentElement) { const r = e.getBoundingClientRect();
      if (r.width > innerWidth * 0.5 && Math.abs(r.width / r.height - 16 / 9) < 0.08) chain.push(e); }
    if (!chain.length) return null;
    const full = Math.max(...chain.map(e => (e.innerText || "").length));
    let i = chain.findIndex(e => (e.innerText || "").length === full);   // 文字を全部含む一番内側
    while (i < chain.length - 1 && getComputedStyle(chain[i].parentElement).overflow !== "hidden") i++;
    return chain[i]; };
  const hud = (msg) => {   // 届いた指示を左下に出す（全画面の発表中は全画面の要素の中にしか出ないので、その中に入れる）
    // 聴衆にも見えるので、アプリが出すと決めたとき（VOICE_SLIDES_HUD=1 → cmd "hud"）だけ。2026-11-08 まで命令のたびに出ていた
    if (!window.__vsHudOn) return;
    const root = document.fullscreenElement || document.body;
    let h = document.getElementById("vs-hud");
    if (!h || h.parentElement !== root) { if (h) h.remove(); h = document.createElement("div"); h.id = "vs-hud"; root.appendChild(h);
      h.style.cssText = "position:fixed;left:16px;bottom:16px;z-index:2147483647;font:14px/1.5 system-ui;color:#fff;background:#000c;padding:8px 12px;border-radius:8px;max-width:50vw;pointer-events:none;transition:opacity .3s"; }
    h.textContent = msg; h.style.opacity = 1; clearTimeout(window.__vsHudT);
    window.__vsHudT = setTimeout(() => { h.style.opacity = 0.35; }, 4000);
  };
  if (cmd === "hud") { window.__vsHudOn = true; hud(a); return JSON.stringify(pos()); }
  if (cmd === "qa") {   // 質疑応答の表示（聴衆に見せる）。a = {show, question, caption}。2026-11-08
    const root = document.fullscreenElement || document.body;
    let q = document.getElementById("vs-qa");
    if (!a || !a.show) { if (q) q.remove(); return JSON.stringify(pos()); }
    if (!q || q.parentElement !== root) {
      if (q) q.remove(); q = document.createElement("div"); q.id = "vs-qa"; root.appendChild(q);
      q.style.cssText = "position:fixed;left:4vw;right:4vw;bottom:4vh;z-index:2147483647;font-family:system-ui,'Hiragino Sans',sans-serif;"
        + "color:#fff;background:rgba(10,14,22,.88);border-radius:18px;padding:2.2vh 2.6vw 2.4vh;box-shadow:0 10px 40px rgba(0,0,0,.45)";
      q.innerHTML = '<div style="display:flex;align-items:center;gap:12px;margin-bottom:1.2vh">'
        + '<span style="font-size:1.6vh;letter-spacing:.12em;background:#f2b33d;color:#1a1300;padding:.3vh .9vw;border-radius:999px;font-weight:700">質疑応答</span>'
        + '<span id="vs-qa-label" style="font-size:1.8vh;opacity:.7">ご質問をどうぞ</span><span style="flex:1"></span>'
        + '<button id="vs-qa-close" style="font:600 1.7vh system-ui;color:#fff;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.3);border-radius:10px;padding:.6vh 1vw;cursor:pointer">✕ 閉じる</button></div>'
        + '<div id="vs-qa-q" style="font-size:3.6vh;font-weight:700;line-height:1.35"></div>'
        + '<div id="vs-qa-a" style="font-size:2.6vh;line-height:1.45;margin-top:1.2vh;color:#ffe2a6;display:none"></div>'
        + '<div id="vs-qa-c" style="font-size:2.4vh;line-height:1.5;margin-top:1.4vh;opacity:.92;border-top:1px solid rgba(255,255,255,.18);padding-top:1.2vh;display:none"></div>';
      // パネルの上の操作を Canva に渡さない（クリックでページが進まないように）
      for (const t of ["click", "mousedown", "mouseup", "pointerdown", "pointerup", "dblclick"]) q.addEventListener(t, e => e.stopPropagation());
      q.querySelector("#vs-qa-close").addEventListener("click", e => { e.stopPropagation(); q.remove(); window.__vsQaClosed = true; });
    }
    const qq = q.querySelector("#vs-qa-q"), cc = q.querySelector("#vs-qa-c"), lb = q.querySelector("#vs-qa-label");
    if (a.question !== undefined) { qq.textContent = a.question || ""; qq.style.display = a.question ? "" : "none"; }
    if (a.label !== undefined) lb.textContent = a.label;
    const aa = q.querySelector("#vs-qa-a");
    if (a.answer !== undefined) { aa.textContent = a.answer ? "回答の要点：" + a.answer : ""; aa.style.display = a.answer ? "" : "none"; }
    if (a.caption !== undefined) { cc.textContent = a.caption || ""; cc.style.display = a.caption ? "" : "none"; }
    return JSON.stringify(pos());
  }
  if (cmd === "text") {   // 今の枚に書かれた文字と動画の数。判定の対象（メモが無い枚）と手動の枚の見分けに使う
    // 発表中（全画面）だけ読む（編集画面ではメニューの文字まで拾った）。表のセルや数字は別々の要素なので、
    // 同じ高さに並ぶ文字を 1 行にまとめる（「わら」「1」「日」「千」「円」→「わら 1日 千円」）
    if (!document.fullscreenElement) return JSON.stringify({lines: [], videos: 0, reason: "発表中でない"});
    const s = stage(); if (!s) return JSON.stringify({lines: [], videos: 0, reason: "スライドが見つからない"});
    const S = s.getBoundingClientRect(), seen = new Set(), items = [];
    const w = document.createTreeWalker(s, NodeFilter.SHOW_TEXT); let n;
    while ((n = w.nextNode())) {
      const t = n.textContent.trim(); if (!t) continue;
      const r = n.parentElement.getBoundingClientRect();
      if (r.width < 1 || r.height < 1 || r.bottom < S.top || r.top > S.bottom || r.right < S.left || r.left > S.right) continue;
      const k = t + "@" + Math.round(r.left) + "," + Math.round(r.top); if (seen.has(k)) continue; seen.add(k);
      items.push({t, x: r.left, cy: r.top + r.height / 2, h: r.height});
    }
    items.sort((a, b) => a.cy - b.cy);
    const rows = [];
    for (const it of items) {
      const row = rows.find(rw => Math.abs(rw.cy - it.cy) < Math.min(rw.h, it.h) * 0.5);
      if (row) { row.items.push(it); row.h = Math.max(row.h, it.h); } else rows.push({cy: it.cy, h: it.h, items: [it]});
    }
    const lines = rows.map(rw => rw.items.sort((a, b) => a.x - b.x).map(i => i.t).join(" ").replace(/\s+/g, " ").trim());
    return JSON.stringify({lines, videos: s.querySelectorAll("video").length, page: pos()});
  }
  if (cmd === "video") {   // a = "play" | "pause"。今の枚の動画を再生・停止する（音は Canva の設定のまま）
    const s = stage(); const vs = s ? [...s.querySelectorAll("video")] : [];
    vs.forEach(v => { if (a === "pause") v.pause(); else { v.currentTime = v.ended ? 0 : v.currentTime; v.play().catch(() => {}); } });
    hud(`声の指示：動画を${a === "pause" ? "止める" : "再生"}（${vs.length} 本）`);
    return JSON.stringify({videos: vs.length});
  }
  if (cmd !== "pos") { const p = pos(); hud(`声の指示：${cmd}${a != null ? " " + JSON.stringify(a) : ""}（ページ ${p ? p.join("/") : "?"}）`); }
  if (cmd === "pos") { const p = pos(), c = !!window.__vsQaClosed; window.__vsQaClosed = false; return JSON.stringify(p ? [...p, c ? 1 : 0] : null); }
  if (cmd === "next") click("次のページ");
  if (cmd === "prev") click("前のページ");
  if (cmd === "goto") { const p = pos(); if (p) for (let k = 0; k < Math.abs(a - p[0]); k++) click(a > p[0] ? "次のページ" : "前のページ"); }
  if (cmd === "effect") {   // マジックショートカット：一覧（「マジックショートカット (K)」）を開き、名前の入ったボタンを押す。作ったキーは Canva に無視されたので、ボタンで押す
    const find = () => { const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT); let n;
      while ((n = w.nextNode())) if (n.textContent.trim() === a) return n.parentElement.closest("button"); return null; };
    let b = find();
    if (!b) { click("マジックショートカット"); b = find(); }
    if (!b) return "no-effect";
    b.click();
    // 押したあとも一覧が開いたまま残る（2026-11-01 の通しで右側に出たままだった）ので、少し待って閉じる
    setTimeout(() => { if (find()) click("マジックショートカット"); }, 400);
  }
  if (cmd === "key") {   // マジックショートカットなど。Canva が document で受けるキーを送る
    for (const t of ["keydown", "keyup"]) document.dispatchEvent(new KeyboardEvent(t, {key: a, code: "Key" + a.toUpperCase(), bubbles: true}));
  }
  if (cmd === "zoom" || cmd === "unzoom") {
    const s = window.__vsStage || stage(); window.__vsStage = s; if (!s) return "no-stage";
    s.style.setProperty("transition", document.hidden ? "none" : "transform .45s ease", "important");   // Canva 側の !important に負けて効かなかったので、こちらも important で入れる
    // a = [left, top, width, height]：拡大する要素の四角（ページの左上を 0・右下を 1）。[x, y] だけなら点として扱う
    // 要素がスライドの約 75% を占めるまで大きくし（1.6〜3 倍）、要素の中心をスライドの真ん中へ寄せる。
    // ただしスライドの外（何も無い所）が見えないよう、寄せる量は (k-1)/2 までに抑える。
    // 2026-11-01：はじめは「その点を中心にその場で 1.8 倍」にしていたので、端の要素は端に寄ったまま半分はみ出した
    let r = Array.isArray(a) ? (a.length === 4 ? a : [a[0], a[1], 0, 0]) : [0.5, 0.5, 0, 0];
    if (a === "video") {   // 今の枚でいちばん大きく見えている動画の四角（スライドの左上 0・右下 1）。2026-11-05：一覧（targets.json）が無くても動画をねらえるように
      const sr = s.getBoundingClientRect();
      const vs = [...s.querySelectorAll("video")].map(v => v.getBoundingClientRect()).filter(b => b.width > 4 && b.height > 4);
      if (!vs.length) return "no-video";
      const b = vs.sort((x, y) => y.width * y.height - x.width * x.height)[0];
      r = [(b.left - sr.left) / sr.width, (b.top - sr.top) / sr.height, b.width / sr.width, b.height / sr.height];
    }
    const cx = r[0] + r[2] / 2, cy = r[1] + r[3] / 2;
    // 横長の要素（表の行・グラフの棒）は max(幅,高さ) で決めると 1.3 倍ほどにしかならなかったので、最低 1.6 倍にする（両端が少しはみ出してよい）
    const k = r[2] > 0 ? Math.min(3, Math.max(1.6, 0.75 / Math.max(r[2], r[3]))) : 1.8;
    const W = s.offsetWidth, H = s.offsetHeight, lim = (k - 1) / 2;
    const tx = Math.max(-lim, Math.min(lim, -k * (cx - 0.5))) * W, ty = Math.max(-lim, Math.min(lim, -k * (cy - 0.5))) * H;
    s.style.setProperty("transform-origin", "50% 50%", "important");
    if (cmd === "zoom") s.style.setProperty("transform", `translate(${tx}px, ${ty}px) scale(${k})`, "important"); else s.style.removeProperty("transform");
    if (cmd === "unzoom") window.__vsStage = null;
  }
  return JSON.stringify(pos());
};
"""


def _osa(js, design=None):
    """design（Canva のデザイン ID）の入ったタブ、なければ前面のタブで JavaScript を動かす"""
    pick = (f'set t to missing value\n repeat with w in windows\n repeat with x in tabs of w\n'
            f'  if URL of x contains "{design}" then set t to x\n end repeat\n end repeat\n'
            if design else "set t to missing value\n")
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:   # 日本語や改行を AppleScript の文字列に書かずに済むよう、ファイルで渡す
        f.write(js)
    script = (f'tell application id "com.google.Chrome"\n {pick}'
              f' if t is missing value then set t to active tab of front window\n'
              f' execute t javascript (read POSIX file "{f.name}" as «class utf8»)\nend tell')
    for _ in range(3):   # タブを数えている間にタブが増減すると -1719（正しくないインデックス）になるので、少し待ってやり直す（2026-11-05・11-08）
        r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
        if "-1719" not in r.stderr:
            break
        time.sleep(0.15)
    os.unlink(f.name)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return r.stdout.strip()


class Canva:
    def __init__(self, design=None):
        self.design = design

    def call(self, cmd, arg=None):
        """ページを読み込み直すと __vs は消えるので、毎回なければ入れる"""
        ver = hashlib.sha1(CTL.encode()).hexdigest()[:8]   # 中身を変えたら入れ直す（前の版がページに残っていると、新しい指示が効かない）
        return _osa(f"if (window.__vsVer !== '{ver}') {{ {CTL}\nwindow.__vsVer = '{ver}'; window.__vsStage = null; }}\n"
                    f"window.__vs({json.dumps(cmd)}, {json.dumps(arg)})", self.design)

    def effect(self, name):
        """マジックショートカット。一覧を開いた直後はボタンがまだ描かれていないので、見つからなければ少し待ってもう一度押す"""
        for _ in range(4):
            r = self.call("effect", name)
            if r != "no-effect":
                return r
            time.sleep(0.5)
        return r

    def slide_text(self):
        """今の枚の文字の行と動画の数 → (lines, videos)。読めなければ ([], 0)"""
        try:
            r = json.loads(self.call("text"))
            return r.get("lines", []), int(r.get("videos", 0))
        except (RuntimeError, ValueError, TypeError):
            return [], 0

    qa_closed = False   # 質疑応答の表示の「閉じる」が押された（pos を読んだときに分かる。読んだ側が False に戻す）

    def pos(self):
        """(今のページ, ページ数)。読めなければ None"""
        try:
            p = json.loads(self.call("pos"))
            if p and len(p) > 2 and p[2]:
                self.qa_closed = True
            return tuple(p[:2]) if p else None
        except (RuntimeError, ValueError, TypeError):
            return None
