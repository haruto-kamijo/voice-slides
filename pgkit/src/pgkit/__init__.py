"""Playground の PoC 共通部品。

    from pgkit import Client, chunks, leak_check

    jev = Client("jev", url="https://api.typesafe.ai/v1/systemone",
                 headers={"Authorization": f"Bearer {secret('typesafe')}"})
    plan = jev.plan(bodies)          # 未送信の件数・概算費用・今日の残り枠を表示。--run が無ければここで終わる
    answers = jev.send(plan)         # キャッシュに無いものだけ送り、台帳に記録する

- キャッシュ: <PoC>/cache/<service>/<hash>.json。同じリクエストは二度送らない
- 台帳: ~/Playground/_shared/ledger.jsonl。全 PoC・全会話で共通。ファイルロックで同時書き込みに耐える
- 上限: ~/Playground/_shared/limits.toml。今日の使用量＋今回の分が上限を超えるなら送らない
- 確認: 未送信が CONFIRM_OVER 件を超えたら、送る前に y/N を聞く
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import pathlib
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Hashable, Iterable, Sequence

try:
    import fcntl
except ImportError:  # Windows には無い。台帳はロックなしで 1 行ずつ追記する
    fcntl = None
from dataclasses import dataclass, field

PLAYGROUND = pathlib.Path(os.environ.get("PLAYGROUND", pathlib.Path.home() / "Playground"))
SHARED = PLAYGROUND / "_shared"
LEDGER = SHARED / "ledger.jsonl"
LIMITS = SHARED / "limits.toml"
MODELS = pathlib.Path(os.environ.get("PLAYGROUND_MODELS", SHARED / "models"))
CONFIRM_OVER = 50
JST = dt.timezone(dt.timedelta(hours=9))


# ---------------------------------------------------------------- 秘密・場所

def secret(service: str, name: str = "api_key") -> str:
    """~/.config/<service>/<name> を読む。無ければ止める（キーはチャットにもコードにも置かない）。"""
    p = pathlib.Path.home() / ".config" / service / name
    if not p.exists():
        sys.exit(f"キーが無い: {p}（chmod 600 で置く）")
    return p.read_text().strip()


def poc_dir() -> pathlib.Path:
    """実行中のスクリプトがある PoC のフォルダ。"""
    return pathlib.Path(sys.argv[0]).resolve().parent


def poc_name() -> str:
    d = poc_dir()
    return d.name if d.parent.name == "pocs" else str(d)


# ---------------------------------------------------------------- 台帳と上限

def _limits(service: str) -> dict:
    conf = tomllib.loads(LIMITS.read_text()) if LIMITS.exists() else {}
    return {**conf.get("default", {}), **conf.get(service, {})}


def _today() -> str:
    return dt.datetime.now(JST).date().isoformat()


def usage_today(service: str) -> dict:
    req = usd = 0.0
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            r = json.loads(line)
            if r["service"] == service and r["ts"][:10] == _today():
                req += r["requests"]
                usd += r["usd"]
    return {"requests": int(req), "usd": usd}


def record(service: str, requests: int, input_tokens: int = 0, usd: float | None = None, note: str = "") -> None:
    """台帳に1行足す。費用が分からなければ limits.toml の単価から見積もる。"""
    if usd is None:
        lim = _limits(service)
        usd = requests * lim.get("usd_per_request", 0.0) + input_tokens / 1e6 * lim.get("usd_per_mtok_input", 0.0)
    row = {"ts": dt.datetime.now(JST).isoformat(timespec="seconds"), "poc": poc_name(), "service": service,
           "requests": requests, "input_tokens": input_tokens, "usd": round(usd, 6), "note": note}
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if fcntl:
            fcntl.flock(f, fcntl.LOCK_UN)


def check_budget(service: str, requests: int, usd: float) -> str | None:
    """今日の使用量＋今回の分が上限を超えるなら、理由を返す。"""
    lim, used = _limits(service), usage_today(service)
    if used["requests"] + requests > lim.get("requests_per_day", float("inf")):
        return f"{service}: 今日 {used['requests']} 件使用済み＋今回 {requests} 件 > 上限 {lim['requests_per_day']} 件/日"
    if used["usd"] + usd > lim.get("usd_per_day", float("inf")):
        return f"{service}: 今日 ${used['usd']:.4f} 使用済み＋今回 約${usd:.4f} > 上限 ${lim['usd_per_day']}/日"
    return None


# ---------------------------------------------------------------- まとめ送り・漏れチェック

def chunks(items: Sequence, size: int) -> list[list]:
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def leak_check(groups: Iterable[Sequence], visible: Callable[[object], set], answer: Callable[[object], Hashable]) -> list:
    """同じリクエストにまとめた問いどうしで、ある問いの正解が別の問いの入力に見えていないか。

    visible(item) … その問いの入力に含まれる要素の集合（例: {(曲, 音の位置), ...}）
    answer(item)  … その問いの正解を指す要素（例: (曲, 正解の音の位置)）
    漏れている (正解が見えている問い, 正解の持ち主) の組を返す。空なら漏れなし。
    """
    leaks = []
    for g in groups:
        for a in g:
            for b in g:
                if a is not b and answer(b) in visible(a):
                    leaks.append((a, b))
    return leaks


# ---------------------------------------------------------------- 送信

@dataclass
class Plan:
    service: str
    bodies: list[dict]
    todo: list[int] = field(default_factory=list)  # キャッシュに無い番号
    est_tokens: int = 0
    est_usd: float = 0.0


class Client:
    """JSON を POST する外部 API。キャッシュ・台帳・上限・確認をまとめて扱う。"""

    def __init__(self, service: str, url: str, headers: dict, cache_dir: pathlib.Path | None = None,
                 tokens: Callable[[dict], int] | None = None, timeout: float = 60):
        self.service, self.url, self.headers, self.timeout = service, url, headers, timeout
        self.cache = (cache_dir or poc_dir() / "cache") / service
        self.tokens = tokens or (lambda body: len(json.dumps(body, ensure_ascii=False)) // 3)  # 粗い見積もり

    def _path(self, body: dict) -> pathlib.Path:
        h = hashlib.sha256((self.url + json.dumps(body, ensure_ascii=False)).encode()).hexdigest()[:16]
        return self.cache / f"{h}.json"

    def plan(self, bodies: list[dict], run: bool | None = None) -> Plan:
        """未送信の件数と概算費用を表示する。run が偽なら（既定は --run の有無）ここで終了する。"""
        run = ("--run" in sys.argv) if run is None else run
        p = Plan(self.service, bodies, [i for i, b in enumerate(bodies) if not self._path(b).exists()])
        lim = _limits(self.service)
        p.est_tokens = sum(self.tokens(bodies[i]) for i in p.todo)
        p.est_usd = len(p.todo) * lim.get("usd_per_request", 0.0) + p.est_tokens / 1e6 * lim.get("usd_per_mtok_input", 0.0)
        used = usage_today(self.service)
        print(f"[{self.service}] リクエスト {len(bodies)} 件（未送信 {len(p.todo)} 件・約 {p.est_tokens:,} tok・約 ${p.est_usd:.4f}）"
              f" / 今日の使用 {used['requests']} 件・${used['usd']:.4f}"
              f"（上限 {lim.get('requests_per_day', '-')} 件・${lim.get('usd_per_day', '-')}）", file=sys.stderr)
        if not run:
            if bodies:
                print(json.dumps(bodies[0], ensure_ascii=False, indent=1)[:2000], file=sys.stderr)
            sys.exit("dry-run。送るには --run")
        return p

    def send(self, p: Plan, workers: int = 4) -> list[dict]:
        if p.todo:
            if reason := check_budget(self.service, len(p.todo), p.est_usd):
                sys.exit(f"上限で止めた: {reason}（_shared/limits.toml）")
            if len(p.todo) > CONFIRM_OVER and input(f"{len(p.todo)} 件送ります。続けますか [y/N] ").lower() != "y":
                sys.exit("中止")
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(lambda i: self._post(p.bodies[i]), p.todo))
        return [json.loads(self._path(b).read_text()) for b in p.bodies]

    def _post(self, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode()
        for attempt in range(5):
            req = urllib.request.Request(self.url, data=data, method="POST",
                                         headers={**self.headers, "Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    out = json.loads(r.read())
            except urllib.error.HTTPError as e:
                record(self.service, 1, note=f"HTTP {e.code}")  # 失敗も1件として数える
                if e.code in (429, 529) and attempt < 4:
                    time.sleep(2 ** attempt)
                    continue
                raise SystemExit(f"[{self.service}] HTTP {e.code}: {e.read().decode(errors='replace')[:500]}")
            out["_latency_ms"] = round((time.perf_counter() - t0) * 1000)
            record(self.service, 1, out.get("usage", {}).get("input_tokens", 0))
            path = self._path(body)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
            return


def report(days: int = 7) -> str:
    """台帳の集計（日 × サービス × PoC）。`pg-usage` から使う。"""
    if not LEDGER.exists():
        return "台帳はまだ空"
    since = (dt.datetime.now(JST).date() - dt.timedelta(days=days - 1)).isoformat()
    agg: dict[tuple, list] = {}
    for line in LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r["ts"][:10] >= since:
            a = agg.setdefault((r["ts"][:10], r["service"], r["poc"]), [0, 0, 0.0])
            a[0] += r["requests"]; a[1] += r["input_tokens"]; a[2] += r["usd"]
    rows = ["| 日付 | API | PoC | リクエスト | 入力トークン | 費用 |", "|---|---|---|---|---|---|"]
    rows += [f"| {d} | {s} | {p} | {a[0]} | {a[1]:,} | ${a[2]:.4f} |" for (d, s, p), a in sorted(agg.items())]
    return "\n".join(rows)
