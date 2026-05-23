from sudachipy import Dictionary, SplitMode

from subject_dict import SUBJECT_DICT
from predicate_dict import PREDICATE_DICT
from adverb_dict import ADVERB_DICT

tokenizer = Dictionary().create()


def tokenize_text(text, split_mode=SplitMode.C):
    return list(tokenizer.tokenize(text, split_mode))


def label_single_token(token):
    surface = token.surface()
    base = token.dictionary_form()
    norm = token.normalized_form()
    pos = token.part_of_speech()
    pos_major = pos[0]

    result = {
        "text": surface,
        "role": None,
        "value": None,
        "source": "single"
    }

    if pos_major == "名詞" and norm in SUBJECT_DICT:
        result["role"] = "subject"
        result["value"] = SUBJECT_DICT[norm]
        return result

    if pos_major in ["動詞", "形容詞"] and base in PREDICATE_DICT:
        result["role"] = "predicate"
        result["value"] = PREDICATE_DICT[base]
        return result

    if pos_major == "副詞" and norm in ADVERB_DICT:
        result["role"] = "adverb"
        result["value"] = ADVERB_DICT[norm]
        return result

    return None


def label_multiword_expressions(tokens):
    """
    複数トークンをつなげて，述語辞書に最長一致させる
    """
    results = []
    i = 0
    n = len(tokens)

    while i < n:
        best_match = None
        best_end = i

        candidate = ""
        for j in range(i, n):
            candidate += tokens[j].surface()
            if candidate in PREDICATE_DICT:
                best_match = {
                    "text": candidate,
                    "role": "predicate",
                    "value": PREDICATE_DICT[candidate],
                    "source": "multi"
                }
                best_end = j + 1

        if best_match is not None:
            results.append(best_match)
            i = best_end
        else:
            i += 1

    return results


def label_tokens(text):
    tokens = tokenize_text(text, SplitMode.C)

    # 1語ラベル
    single_results = []
    for t in tokens:
        labeled = label_single_token(t)
        if labeled is not None:
            single_results.append(labeled)

    # 複数語ラベル
    multi_results = label_multiword_expressions(tokens)

    # 重複を避けるため，複数語ラベルを優先
    multi_texts = {x["text"] for x in multi_results}
    filtered_single = [x for x in single_results if x["text"] not in multi_texts]

    return filtered_single + multi_results


def print_labels(text):
    results = label_tokens(text)
    print("=== 抽出された論理化候補 ===")
    for r in results:
        print(f"{r['text']} -> {r['role']} / {r['value']}")


if __name__ == "__main__":
    while True:
        text = input("入力> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        print_labels(text)