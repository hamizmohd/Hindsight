"""Writes assign.json and explorer.json from the Python kit. router.json is written by hand.

The answers may never change: a different assignment would move users to another model in the
middle of a rollout. A test fails if this program would write something else.
"""

import json
from pathlib import Path

from hindsight.sdk import Explorer, assign

HERE = Path(__file__).parent
UNITS = ["u1", "42", " ", "a b", 'quote"\\/', "line\nbreak\ttab\x01\x7f", "é", "नमस्ते", "用户", "😀",
         "\u2028", "x" * 111, "x" * 112, "x" * 113, "x" * 300, "é" * 90]  # fmt: skip


def position(unit: str, salt: str) -> float:
    """Where the arm changes, found by trying shares, so that only `assign` is trusted."""
    low, high = 0.0, 1.0
    while (middle := (low + high) / 2) not in (low, high):
        low, high = (low, middle) if assign(unit, salt, middle) == "candidate" else (middle, high)
    return low


def cases() -> dict[str, object]:
    salts = ["r1", "2d8a0e9f6055402b74c01010d6141566", "ключ"]
    assigned = [{"unit": u, "salt": s, "position": position(u, s)} for s in salts for u in UNITS]
    names, scores = ["a", "b", "c"], [0.2, 1.5, 1.5]
    given = [
        ({}, None),
        ({"epsilon": 0.3, "floor": 0.05}, None),
        ({"epsilon": 0.0}, ["a", "c"]),
        ({"strategy": "softmax", "temperature": 0.5}, None),
        ({"strategy": "softmax", "temperature": 0.001, "floor": 0.02}, ["a", "b"]),
    ]
    explored = [
        {"actions": names, "scores": scores, "options": o, "allowed": a,
         "probabilities": Explorer(names, **o).probabilities(scores, allowed=a)}
        for o, a in given
    ]  # fmt: skip
    return {"assign.json": assigned, "explorer.json": explored}


if __name__ == "__main__":
    for name, content in cases().items():
        text = json.dumps(content, indent=1) + "\n"
        (HERE / name).write_text(text, encoding="utf-8", newline="\n")
