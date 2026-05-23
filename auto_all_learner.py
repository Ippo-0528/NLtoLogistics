from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from sudachipy import Dictionary, SplitMode

from subject_dict import SUBJECT_DICT
from predicate_dict import PREDICATE_DICT

load_dotenv()

GEMINI_API_KEY = os.environ.get("GOOGLE_API_KEY")

# --- Gemini client 初期化（新旧両対応） ---
GEMINI_BACKEND = None
gemini_client = None
gemini_model = None

# 新しい google-genai を優先
try:
    from google import genai
    gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    GEMINI_BACKEND = "google_genai"
except Exception:
    pass

# 旧 google-generativeai はフォールバック
if gemini_client is None:
    try:
        import google.generativeai as genai_old
        genai_old.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai_old.GenerativeModel("gemini-2.5-flash")
        GEMINI_BACKEND = "google_generativeai"
    except Exception:
        pass

print("GEMINI_API_KEY exists:", bool(GEMINI_API_KEY))
print("GEMINI_BACKEND:", GEMINI_BACKEND)

tokenizer = Dictionary().create()

SUBJECT_DICT_FILE = Path("subject_dict.py")
PREDICATE_DICT_FILE = Path("predicate_dict.py")


# ==========================================
# 1. 最低限の翻訳メモリ
# ==========================================
MANUAL_TRANSLATION_MEMORY = {
    "犬": "dog",
    "猫": "cat",
    "鳥": "bird",
    "隼": "falcon",
    "鳩": "pigeon",
    "ペンギン": "penguin",
    "雨": "rain",
    "雪": "snow",
    "風": "wind",
    "自衛官": "soldier",
    "電車": "train",
    "蟹": "crab",
    "消防士": "firefighter",
    "走る": "run",
    "飛ぶ": "fly",
    "泳ぐ": "swim",
    "降る": "fall",
    "吹く": "blow",
    "力持ち": "strong",
    "美味しい": "delicious",
    "遅延する": "delay",
}


# ==========================================
# 2. 基本ユーティリティ
# ==========================================
def tokenize_text(text: str, split_mode=SplitMode.C):
    return list(tokenizer.tokenize(text, split_mode))


def token_to_dict(token) -> Dict[str, Any]:
    return {
        "surface": token.surface(),
        "base": token.dictionary_form(),
        "norm": token.normalized_form(),
        "pos": token.part_of_speech(),
        "pos_major": token.part_of_speech()[0],
    }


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


def fallback_subject_symbol(text: str) -> str:
    return f"subj_{sanitize_symbol(text)}"


def fallback_predicate_symbol(text: str) -> str:
    return f"pred_{sanitize_symbol(text)}"


# ==========================================
# 3. 英語変換
# ==========================================
def translate_to_english(japanese_text: str, role: str = "general") -> Optional[str]:
    # まず手動翻訳メモリ
    if japanese_text in MANUAL_TRANSLATION_MEMORY:
        return MANUAL_TRANSLATION_MEMORY[japanese_text]

    try:
        if not GEMINI_API_KEY:
            print("[translate_to_english] GEMINI_API_KEY が見つかりません")
            return None

        if role == "subject":
            instruction = """
次の日本語を，主語辞書登録用の短い英語ラベルに変換してください。

条件:
- 出力は英小文字のみ
- できるだけ1語
- 必要なら snake_case
- 名詞として自然な形
- 単数形
- 冠詞は不要
- 説明文は不要
- 英語ラベルだけ出力
""".strip()

        elif role == "predicate":
            instruction = """
次の日本語を，述語辞書登録用の短い英語ラベルに変換してください。

条件:
- 出力は英小文字のみ
- できるだけ1語
- 必要なら snake_case
- 動詞なら辞書形（原形）
- 形容詞ならそのまま
- 名詞述語なら性質を表す自然な語
- 説明文は不要
- 英語ラベルだけ出力
""".strip()

        else:
            instruction = """
次の日本語を，辞書登録用の短い英語ラベルに変換してください。

条件:
- 出力は英小文字のみ
- できるだけ1語
- 必要なら snake_case
- 説明文は不要
- 英語ラベルだけ出力
""".strip()

        prompt = f"{instruction}\n\n日本語: {japanese_text}"

        if GEMINI_BACKEND == "google_genai":
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            text = (response.text or "").strip().lower()

        elif GEMINI_BACKEND == "google_generativeai":
            response = gemini_model.generate_content(prompt)
            text = (response.text or "").strip().lower()

        else:
            print("[translate_to_english] 利用可能な Gemini ライブラリが見つかりません")
            return None

        text = sanitize_symbol(text)
        if not text:
            return None

        return text

    except Exception as e:
        print(f"[translate_to_english] Gemini API error: {type(e).__name__}: {e}")
        return None


# ==========================================
# 4. 進行形化
# ==========================================
def to_ing_form(verb_en: str) -> str:
    irregular = {
        "run": "running",
        "swim": "swimming",
        "sit": "sitting",
        "lie": "lying",
        "die": "dying",
    }
    if verb_en in irregular:
        return irregular[verb_en]

    if verb_en.endswith("ie"):
        return verb_en[:-2] + "ying"
    if verb_en.endswith("e") and verb_en not in {"be", "see"}:
        return verb_en[:-1] + "ing"

    if len(verb_en) >= 3:
        vowels = "aeiou"
        a, b, c = verb_en[-3], verb_en[-2], verb_en[-1]
        if a not in vowels and b in vowels and c not in vowels and c not in {"w", "x", "y"}:
            return verb_en + c + "ing"

    return verb_en + "ing"


# ==========================================
# 5. 主語核・述語核の抽出
# ==========================================
def extract_subject_head(subject_text: str) -> str:
    tokens = [token_to_dict(t) for t in tokenize_text(subject_text, SplitMode.C)]
    nouns = [t for t in tokens if t["pos_major"] == "名詞"]
    if nouns:
        return nouns[-1]["norm"]
    return subject_text


def extract_predicate_head(predicate_text: str) -> Dict[str, Any]:
    tokens = [token_to_dict(t) for t in tokenize_text(predicate_text, SplitMode.C)]

    surfaces = "".join(t["surface"] for t in tokens)
    progressive = ("ている" in surfaces) or ("でいる" in surfaces)

    for t in reversed(tokens):
        if t["pos_major"] == "動詞":
            return {
                "head_jp": t["base"],
                "progressive": progressive,
                "noun_predicate": False,
            }

    for t in reversed(tokens):
        if t["pos_major"] in {"名詞", "形容詞"}:
            return {
                "head_jp": t["base"] if t["pos_major"] == "形容詞" else t["norm"],
                "progressive": False,
                "noun_predicate": (t["pos_major"] == "名詞"),
            }

    return {
        "head_jp": predicate_text,
        "progressive": False,
        "noun_predicate": False,
    }


# ==========================================
# 6. 辞書ファイルの保存
# ==========================================
def save_python_dict(py_file: Path, var_name: str, data: Dict[str, str]) -> None:
    sorted_items = dict(sorted(data.items(), key=lambda x: x[0]))
    lines = [f"{var_name} = {{\n"]
    for k, v in sorted_items.items():
        lines.append(f'    "{k}": "{v}",\n')
    lines.append("}\n")
    py_file.write_text("".join(lines), encoding="utf-8")


# ==========================================
# 7. 学習本体
# ==========================================
def learn_subject(subject_text: str) -> Optional[Dict[str, str]]:
    head = extract_subject_head(subject_text)

    if head in SUBJECT_DICT:
        return None

    en = translate_to_english(head, role="subject")
    if en is None:
        en = fallback_subject_symbol(head)
    else:
        en = en.lower()

    SUBJECT_DICT[head] = en
    save_python_dict(SUBJECT_DICT_FILE, "SUBJECT_DICT", SUBJECT_DICT)
    return {head: en}


def learn_predicate(predicate_text: str) -> Optional[Dict[str, str]]:
    info = extract_predicate_head(predicate_text)
    head = info["head_jp"]
    progressive = info["progressive"]

    if head in PREDICATE_DICT:
        return None

    en = translate_to_english(head, role="predicate")
    if en is None:
        en = fallback_predicate_symbol(head)
    else:
        en = en.lower()

    if progressive and not en.startswith("pred_"):
        en = to_ing_form(en)

    PREDICATE_DICT[head] = en
    save_python_dict(PREDICATE_DICT_FILE, "PREDICATE_DICT", PREDICATE_DICT)
    return {head: en}


def learn_from_semantic_result(result: Dict[str, Any]) -> Dict[str, Any]:
    learned_subject = None
    learned_predicate = None

    subject_text = result.get("subject_text")
    predicate_text = result.get("predicate_text")

    if subject_text:
        learned_subject = learn_subject(subject_text)

    if predicate_text:
        learned_predicate = learn_predicate(predicate_text)

    return {
        "learned_subject": learned_subject,
        "learned_predicate": learned_predicate,
    }


# ==========================================
# 8. バッチ学習
# ==========================================
def learn_from_sentences(sentences: List[str]) -> Dict[str, Any]:
    from labeler import semantic_label

    total = 0
    success = 0
    subject_added = 0
    predicate_added = 0
    errors = []

    for line in sentences:
        text = line.strip()
        if not text:
            continue

        total += 1

        try:
            result = semantic_label(text)
            learned = learn_from_semantic_result(result)

            if learned["learned_subject"] is not None:
                subject_added += 1
            if learned["learned_predicate"] is not None:
                predicate_added += 1

            success += 1
            print(f"[OK] {text}")
            print("    ", learned)

        except Exception as e:
            errors.append({"text": text, "error": str(e)})
            print(f"[ERROR] {text}")
            print("    ", e)

    return {
        "total": total,
        "success": success,
        "subject_added": subject_added,
        "predicate_added": predicate_added,
        "errors": errors,
    }


def learn_from_text_file(file_path: str) -> Dict[str, Any]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"{file_path} が見つかりません")

    with open(path, "r", encoding="utf-8") as f:
        sentences = f.readlines()

    return learn_from_sentences(sentences)


# ==========================================
# 9. 実行部
# ==========================================
if __name__ == "__main__":
    print("1: 対話学習")
    print("2: txtファイル一括学習")
    mode = input("選択> ").strip()

    if mode == "1":
        from labeler import semantic_label

        while True:
            text = input("入力> ").strip()
            if text.lower() in {"exit", "quit"}:
                break

            try:
                result = semantic_label(text)
                learned = learn_from_semantic_result(result)

                print("=== 学習結果 ===")
                print(learned)

            except Exception as e:
                print("エラー>", e)

            print()

    elif mode == "2":
        file_path = input("学習用txtファイル名> ").strip()
        try:
            summary = learn_from_text_file(file_path)
            print("\n=== バッチ学習結果 ===")
            print(summary)
        except Exception as e:
            print("エラー>", e)