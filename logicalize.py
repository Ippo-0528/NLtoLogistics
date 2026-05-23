from __future__ import annotations

from typing import Dict, Any, Optional

from syntax_cfg_parser import parse_logical_japanese
from labeler import semantic_label
from auto_dict_learner import learn_from_semantic_result


class LogicalizeError(Exception):
    pass


def find_label(labels, role_name: str) -> Optional[Dict[str, Any]]:
    for x in labels:
        if x["role"] == role_name:
            return x
    return None


def truth_from_adverb(adverb_label: Optional[Dict[str, Any]]) -> Any:
    """
    adverb があればその value を返す。
    なければ既定値 1.0
    """
    if adverb_label is None:
        return 1.0
    return adverb_label["value"]


def build_logic_expression(subject_value: str, predicate_value: str, truth_value: Any) -> str:
    return f"{predicate_value}[{subject_value}] = {truth_value}"


def logicalize(text: str) -> Dict[str, Any]:
    """
    入力文を論理式へ変換する。
    辞書にない語があれば auto_dict_learner で学習し，
    学習後に再ラベル付けして最終論理式を作る。
    """
    # 構文解析
    parsed = parse_logical_japanese(text)

    # 1回目の意味ラベル付け
    labeled_before = semantic_label(text)

    # 未知語があれば学習
    learned = learn_from_semantic_result(labeled_before)

    # 学習後に再ラベル付け
    labeled_after = semantic_label(text)
    labels = labeled_after["labels"]

    subject_label = find_label(labels, "subject")
    predicate_label = find_label(labels, "predicate")
    negative_predicate_label = find_label(labels, "negative_predicate")
    adverb_label = find_label(labels, "adverb")

    if subject_label is None:
        raise LogicalizeError("主語ラベルが見つかりません")

    # 否定述語を優先
    if negative_predicate_label is not None:
        predicate_value = negative_predicate_label["value"]["predicate"]
        truth_value = negative_predicate_label["value"]["truth"]
    else:
        if predicate_label is None:
            raise LogicalizeError("述語ラベルが見つかりません")
        predicate_value = predicate_label["value"]
        truth_value = truth_from_adverb(adverb_label)

    subject_value = subject_label["value"]
    logic_expression = build_logic_expression(subject_value, predicate_value, truth_value)

    return {
        "text": text,
        "pattern": parsed["pattern"],
        "subject_text": parsed["subject_text"],
        "predicate_text": parsed["predicate_text"],
        "adverb_text": parsed["adverb_text"],
        "negation_text": parsed["negation_text"],
        "labels_before": labeled_before["labels"],
        "labels_after": labels,
        "learned": learned,
        "logic_expression": logic_expression,
    }


def print_labels(title: str, labels):
    print(title)
    for r in labels:
        if r["role"] == "negative_predicate":
            print(f"{r['text']} -> negative_predicate / {r['value']['predicate']}, truth={r['value']['truth']}")
        else:
            print(f"{r['text']} -> {r['role']} / {r['value']}")


def print_logicalize_result(result: Dict[str, Any]) -> None:
    print_labels("=== 学習前ラベル ===", result["labels_before"])

    print("\n=== 学習結果 ===")
    print(result["learned"])

    print()
    print_labels("=== 学習後ラベル ===", result["labels_after"])

    print("\n=== 文型認識 ===")
    print(result["pattern"])

    print("\n=== 論理式 ===")
    print(result["logic_expression"])


if __name__ == "__main__":
    while True:
        text = input("入力> ").strip()
        if text.lower() in {"exit", "quit"}:
            break

        try:
            result = logicalize(text)
            print_logicalize_result(result)
        except Exception as e:
            print("エラー>", e)

        print()