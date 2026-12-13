#!/usr/bin/env python3
"""voice-slides の検証スクリプト。

  uv run python probe.py          # dry-run: ベースラインと、送るリクエストの件数・概算費用・今日の残り枠
  uv run python probe.py --run    # 実際に送る（キャッシュに無い分だけ。台帳に記録され、上限を超えるなら止まる）

共通部品は pgkit（~/Playground/_shared/pgkit）。使用量は `pg-usage`、上限は ~/Playground/_shared/limits.toml。
"""
from __future__ import annotations

import json
import sys

import pgkit

RESULTS = pgkit.poc_dir() / "results"


# ---------------------------------------------------------------- データとベースライン（先に作る）

def load_items() -> list:
    """評価に使うデータ。"""
    return []


def baseline(item) -> object:
    """ランダムや単純なルール。モデルの数字はこれと比べる。"""
    raise NotImplementedError


# ---------------------------------------------------------------- API

def build_bodies(items: list) -> list[dict]:
    """API に送る本文。まとめられる問いは1つに束ねる（pgkit.chunks）。
    束ねたら pgkit.leak_check で、ある問いの正解が別の問いの入力に見えていないか確かめる。"""
    return []


def main():
    items = load_items()
    # client = pgkit.Client("jev", url="https://api.typesafe.ai/v1/systemone",
    #                       headers={"Authorization": f"Bearer {pgkit.secret('typesafe')}"})
    # plan = client.plan(build_bodies(items))   # --run が無ければここで終わる
    # answers = client.send(plan)
    print(f"データ {len(items)} 件", file=sys.stderr)
    RESULTS.mkdir(exist_ok=True)
    # TODO: 採点して results/ に保存し、README の「結果」の表を埋める


if __name__ == "__main__":
    main()
