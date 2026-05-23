from __future__ import annotations

from pathlib import Path
import json
import re
import unicodedata
from typing import Dict, Any, List

from syntax_cfg_parser import parse_logical_japanese
from subject_dict import SUBJECT_DICT
from predicate_dict import PREDICATE_DICT
from adverb_dict import ADVERB_DICT

UNKNOWN_LOG_FILE = Path("unknown_log.json")


def load_unknown_log() -> List[Dict[str, Any]]:
    if UNKNOWN_LOG_FILE.exists():
        try:
            with open(UNKNOWN_LOG_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_unknown_log(log_data: List[Dict[str, Any]]) -> None:
    with open(UNKNOWN_LOG_FILE, "w", encoding="utf-8") as f:
        json.dump(log_data, f, ensure_ascii=False, indent=2)


def append_unknown_log(sentence: str, category: str, original_text: str, generated_symbol: str) -> None:
    log_data = load_unknown_log()
    entry = {
        "sentence": sentence,
        "category": category,
        "original_text": original_text,
        "generated_symbol": generated_symbol,
    }
    if entry not in log_data:
        log_data.append(entry)
        save_unknown_log(log_data)


def sanitize_symbol(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = s.strip()
    s = s.replace(" ", "")
    s = re.sub(r"[^\w]", "_", s, flags=re.UNICODE)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    if not s:
        s = "unknown"
    return s.lower()


def auto_subject_symbol(text: str) -> str:
    return f"subj_{sanitize_symbol(text)}"


def auto_predicate_symbol(text: str) -> str:
    return f"pred_{sanitize_symbol(text)}"


def auto_adverb_symbol(text: str) -> str:
    return f"adv_{sanitize_symbol(text)}"


def label_subject(subject_text: str, sentence: str) -> Dict[str, Any]:
    if subject_text in SUBJECT_DICT:
        value = SUBJECT_DICT[subject_text]
    else:
        value = auto_subject_symbol(subject_text)
        append_unknown_log(sentence, "subject", subject_text, value)

    return {
        "text": subject_text,
        "role": "subject",
        "value": value,
    }


def label_predicate(predicate_text: str, sentence: str, negative: bool = False) -> Dict[str, Any]:
    if predicate_text in PREDICATE_DICT:
        pred_value = PREDICATE_DICT[predicate_text]
    else:
        pred_value = auto_predicate_symbol(predicate_text)
        append_unknown_log(sentence, "predicate", predicate_text, pred_value)

    if negative:
        return {
            "text": predicate_text,
            "role": "negative_predicate",
            "value": {
                "predicate": pred_value,
                "truth": 0.0,
            },
        }

    return {
        "text": predicate_text,
        "role": "predicate",
        "value": pred_value,
    }


def label_adverb(adverb_text: str | None, sentence: str) -> Dict[str, Any] | None:
    if adverb_text is None:
        return None

    if adverb_text in ADVERB_DICT:
        value = ADVERB_DICT[adverb_text]
    else:
        value = auto_adverb_symbol(adverb_text)
        append_unknown_log(sentence, "adverb", adverb_text, value)

    return {
        "text": adverb_text,
        "role": "adverb",
        "value": value,
    }


def semantic_label(text: str) -> Dict[str, Any]:
    parsed = parse_logical_japanese(text)

    labels = []

    subject_label = label_subject(parsed["subject_text"], parsed["text"])
    labels.append(subject_label)

    pred_label = label_predicate(
        parsed["predicate_text"],
        parsed["text"],
        negative=(parsed["negation_text"] is not None)
    )
    labels.append(pred_label)

    adv_label = label_adverb(parsed["adverb_text"], parsed["text"])
    if adv_label is not None:
        labels.append(adv_label)

    return {
        "text": parsed["text"],
        "pattern": parsed["pattern"],
        "marker_type": parsed["marker_type"],
        "parse_tree": parsed["parse_tree"],
        "cfg_symbols": parsed["cfg_symbols"],
        "subject_text": parsed["subject_text"],
        "predicate_text": parsed["predicate_text"],
        "adverb_text": parsed["adverb_text"],
        "negation_text": parsed["negation_text"],
        "labels": labels,
    }


def print_semantic_labels(result: Dict[str, Any]):
    print("=== 抽出された論理化候補 ===")
    for r in result["labels"]:
        if r["role"] == "negative_predicate":
            print(f"{r['text']} -> negative_predicate / {r['value']['predicate']}, truth={r['value']['truth']}")
        else:
            print(f"{r['text']} -> {r['role']} / {r['value']}")

    print("\n=== 文型認識 ===")
    print(result["pattern"])

    print("\n=== CFG情報 ===")
    print("marker_type:", result["marker_type"])
    print("cfg_symbols :", result["cfg_symbols"])
    print("parse_tree  :", result["parse_tree"])


if __name__ == "__main__":
    while True:
        text = input("入力> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        try:
            result = semantic_label(text)
            print_semantic_labels(result)
        except Exception as e:
            print("エラー>", e)
        print()