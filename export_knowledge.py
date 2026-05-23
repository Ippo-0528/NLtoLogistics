from __future__ import annotations

import json
import re
from pathlib import Path

from logicalize import logicalize


LOGIC_PATTERN = re.compile(r"^\s*(.+?)\[(.+?)\]\s*=\s*(.+?)\s*$")


def parse_logic_expression(expr: str):
    """
    例:
      fly[falcon] = 0.9
    ->
      ("fly", "falcon", 0.9)
    """
    m = LOGIC_PATTERN.match(expr)
    if not m:
        raise ValueError(f"論理式を解釈できません: {expr}")

    predicate = m.group(1).strip()
    subject = m.group(2).strip()
    truth_raw = m.group(3).strip()

    try:
        truth = float(truth_raw)
    except ValueError:
        raise ValueError(f"真理値が数値ではありません: {truth_raw}")

    return predicate, subject, truth


def load_sentences_from_txt(filepath: str = "input.txt") -> list[str]:
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"{filepath} が見つかりません")

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    sentences = []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):   # コメント行は無視
            continue
        sentences.append(s)

    return sentences


def build_knowledge_base(sentences: list[str]):
    knowledges = []
    atom_names = set()

    for sentence in sentences:
        result = logicalize(sentence)
        expr = result["logic_expression"]

        predicate, subject, truth = parse_logic_expression(expr)

        knowledges.append([predicate, subject, truth])
        atom_names.add(predicate)
        atom_names.add(subject)

        print(f"[OK] {sentence}")
        print(f"     -> {expr}")

    return {
        "atom_names": sorted(atom_names),
        "knowledges": knowledges,
    }


def save_knowledge_base(data: dict, filepath: str = "knowledge_base.json"):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    input_file = input("入力txtファイル名> ").strip() or "input.txt"
    output_file = input("出力jsonファイル名> ").strip() or "knowledge_base.json"

    sentences = load_sentences_from_txt(input_file)
    kb = build_knowledge_base(sentences)
    save_knowledge_base(kb, output_file)

    print(f"\n=== {output_file} を保存しました ===")
    print(json.dumps(kb, ensure_ascii=False, indent=2))