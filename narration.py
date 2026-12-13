# Egatari の narration.md を読む：スライドごとの見出し・id と、ステップごとの台本
import re
from pathlib import Path


def load(path):
    slides = []  # [{"id", "title", "steps": {"0": text, "1": ..., "concl": ...}}]
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (.+?) \{#([\w-]+)\}\s*$", line)
        if m:
            slides.append({"id": m.group(2), "title": m.group(1).strip(), "steps": {}})
            continue
        m = re.match(r"^\[(\w+)\]\s*(.+)$", line)
        if m and slides:
            slides[-1]["steps"][m.group(1)] = m.group(2).strip()
    return slides


def sentences(text):
    return [s for s in re.split(r"(?<=[。！？])", text) if s.strip()]
