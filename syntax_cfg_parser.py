from __future__ import annotations

from sudachipy import Dictionary, SplitMode
from typing import List, Dict, Any, Optional


tokenizer = Dictionary().create()

GRAMMAR_ADVERBS = {"ほぼ", "だいたい", "大体", "必ず", "たぶん", "おそらく"}
TOPIC_WORDS = {"は"}
SUBJECT_MARKERS = {"が"}
THING_WORDS = {"もの"}
COPULA_SINGLE = {"だ", "です"}
NEG_WORDS = {"ない"}
NEGATIVE_ADVERBS = {
    "決して",
    "全く",
    "まったく",
    "一切",
    "あまり",
    "まず",
}


class ParseError(Exception):
    pass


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


def join_surfaces(tokens: List[Dict[str, Any]]) -> str:
    return "".join(t["surface"] for t in tokens)


class CFGParser:
    """
    自作CFGパーサ
    対象文型:
      S -> NP TOPIC VP
      S -> NP SUBJ VP
      S -> NP THING TOPIC VP

      VP -> PRED
      VP -> ADV PRED
      VP -> PRED NEG
      VP -> ADV PRED NEG
      VP -> PRED COP
      VP -> ADV PRED COP
    """

    def __init__(self, symbols: List[str]):
        self.symbols = symbols
        self.pos = 0

    def current(self) -> Optional[str]:
        if self.pos < len(self.symbols):
            return self.symbols[self.pos]
        return None

    def consume(self, expected: str):
        if self.current() == expected:
            self.pos += 1
            return expected
        raise ParseError(f"expected {expected}, got {self.current()}")

    def parse_S(self):
        start = self.pos

        try:
            np_node = self.parse_NP()
            self.consume("THING")
            self.consume("TOPIC")
            vp_node = self.parse_VP()
            if self.pos != len(self.symbols):
                raise ParseError("extra symbols after S")
            return ("S", ("NP_THING", np_node), vp_node)
        except ParseError:
            self.pos = start

        try:
            np_node = self.parse_NP()
            self.consume("TOPIC")
            vp_node = self.parse_VP()
            if self.pos != len(self.symbols):
                raise ParseError("extra symbols after S")
            return ("S", ("TOPIC_SENT", np_node), vp_node)
        except ParseError:
            self.pos = start

        try:
            np_node = self.parse_NP()
            self.consume("SUBJ")
            vp_node = self.parse_VP()
            if self.pos != len(self.symbols):
                raise ParseError("extra symbols after S")
            return ("S", ("SUBJ_SENT", np_node), vp_node)
        except ParseError:
            self.pos = start

        raise ParseError("cannot parse S")

    def parse_NP(self):
        if self.current() == "NPATOM":
            self.consume("NPATOM")
            return ("NP", "NPATOM")
        raise ParseError("cannot parse NP")

    def parse_PRED(self):
        if self.current() == "PREDATOM":
            self.consume("PREDATOM")
            return ("PRED", "PREDATOM")
        raise ParseError("cannot parse PRED")

    def parse_VP(self):
        start = self.pos

        try:
            self.consume("ADV")
            pred = self.parse_PRED()
            self.consume("NEG")
            return ("VP", "ADV_PRED_NEG", pred)
        except ParseError:
            self.pos = start

        try:
            self.consume("ADV")
            pred = self.parse_PRED()
            self.consume("COP")
            return ("VP", "ADV_PRED_COP", pred)
        except ParseError:
            self.pos = start

        try:
            self.consume("ADV")
            pred = self.parse_PRED()
            return ("VP", "ADV_PRED", pred)
        except ParseError:
            self.pos = start

        try:
            pred = self.parse_PRED()
            self.consume("NEG")
            return ("VP", "PRED_NEG", pred)
        except ParseError:
            self.pos = start

        try:
            pred = self.parse_PRED()
            self.consume("COP")
            return ("VP", "PRED_COP", pred)
        except ParseError:
            self.pos = start

        try:
            pred = self.parse_PRED()
            return ("VP", "PRED", pred)
        except ParseError:
            self.pos = start

        raise ParseError("cannot parse VP")


def find_case_marker_index(token_dicts: List[Dict[str, Any]]) -> tuple[Optional[int], Optional[str]]:
    # まず右側にある「は」を優先
    for i in range(len(token_dicts) - 1, -1, -1):
        if token_dicts[i]["surface"] in TOPIC_WORDS:
            return i, "TOPIC"

    # 「は」がなければ「が」
    for i in range(len(token_dicts) - 1, -1, -1):
        if token_dicts[i]["surface"] in SUBJECT_MARKERS:
            return i, "SUBJ"

    return None, None


def split_subject_and_vp(token_dicts: List[Dict[str, Any]]):
    idx, marker_type = find_case_marker_index(token_dicts)
    if idx is None:
        raise ParseError("主語境界の助詞「は」または「が」が見つかりません")

    left = token_dicts[:idx]
    right = token_dicts[idx + 1:]

    if not left:
        raise ParseError("主語候補が空です")
    if not right:
        raise ParseError("述語候補が空です")

    return left, right, idx, marker_type


def split_np_general_rule(left_tokens: List[Dict[str, Any]]):
    if left_tokens and left_tokens[-1]["norm"] in THING_WORDS:
        subject_tokens = left_tokens[:-1]
        if not subject_tokens:
            raise ParseError("「もの」の前に主語候補がありません")
        return subject_tokens, True

    return left_tokens, False


def extract_adverb(vp_tokens: List[Dict[str, Any]]):
    if not vp_tokens:
        raise ParseError("VPが空です")

    first = vp_tokens[0]
    if first["norm"] in GRAMMAR_ADVERBS or first["surface"] in GRAMMAR_ADVERBS:
        return first["surface"], vp_tokens[1:]

    return None, vp_tokens

def rebuild_predicate_text_from_tokens(tokens: List[Dict[str, Any]], predicate_base: Optional[str] = None) -> str:
    """
    複合述語をなるべく保ったまま，最後の動詞だけ辞書形に置き換える。
    例:
      自転車 / に / 乗ら   + predicate_base=乗る
      -> 自転車に乗る
    """
    if not tokens:
        return predicate_base or ""

    new_parts = [t["surface"] for t in tokens]

    if predicate_base is not None:
        for i in range(len(tokens) - 1, -1, -1):
            if tokens[i]["pos_major"] == "動詞":
                new_parts[i] = predicate_base
                break

    return "".join(new_parts)


def extract_negation(vp_tokens: List[Dict[str, Any]]):
    """
    VP末尾の否定を検出する。
    また，呼応の副詞（決して・あまり・全く 等）があれば一緒に検出する。

    主な対象:
      飛ばない                 -> 飛ぶ + ない
      決して飛ばない           -> [決して] + 飛ぶ + ない
      自転車に乗らない         -> 自転車に乗る + ない
      決して自転車に乗らない   -> [決して] + 自転車に乗る + ない

    戻り値:
      (negation_info, remaining_tokens)

    negation_info は None または dict:
      {
        "negation_text": "ない",
        "predicate_base": "飛ぶ",
        "negative_adverb": "決して"   # 呼応副詞があれば
      }
    """
    if not vp_tokens:
        raise ParseError("VPが空です")

    negative_adverb = None
    working_tokens = vp_tokens[:]

    # 先頭が呼応副詞なら取り除く
    if working_tokens and (
        working_tokens[0]["surface"] in NEGATIVE_ADVERBS
        or working_tokens[0]["norm"] in NEGATIVE_ADVERBS
    ):
        negative_adverb = working_tokens[0]["surface"]
        working_tokens = working_tokens[1:]

    if not working_tokens:
        return None, vp_tokens

    # 末尾が「ない」でなければ否定なし
    last = working_tokens[-1]
    if not (last["base"] == "ない" or last["surface"] == "ない"):
        return None, vp_tokens

    # 「ない」だけの場合
    if len(working_tokens) == 1:
        return {
            "negation_text": "ない",
            "predicate_base": None,
            "negative_adverb": negative_adverb,
        }, []

    prev = working_tokens[-2]

    # 直前が動詞
    if prev["pos_major"] == "動詞":
        return {
            "negation_text": "ない",
            "predicate_base": prev["base"],
            "negative_adverb": negative_adverb,
        }, working_tokens[:-1]

    # 直前が形容詞
    if prev["pos_major"] == "形容詞":
        return {
            "negation_text": "ない",
            "predicate_base": prev["base"],
            "negative_adverb": negative_adverb,
        }, working_tokens[:-1]

    # 直前が名詞
    if prev["pos_major"] == "名詞":
        return {
            "negation_text": "ない",
            "predicate_base": prev["norm"],
            "negative_adverb": negative_adverb,
        }, working_tokens[:-1]

    return {
        "negation_text": "ない",
        "predicate_base": None,
        "negative_adverb": negative_adverb,
    }, working_tokens[:-1]


def extract_predicate_phrase(vp_tokens: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    複合述語をなるべく保つ
    例:
      飛ぶ
      飛んでいる
      自転車に乗る
      反射神経が優れている
    """
    if not vp_tokens:
        return []

    # 全体をそのまま述語候補として返す
    # ただし先頭の純粋な副詞は除かれている前提
    return vp_tokens


def build_cfg_symbols(is_general_rule: bool, marker_type: str, has_adverb: bool, has_neg: bool, has_cop: bool):
    symbols = ["NPATOM"]
    if is_general_rule:
        symbols.append("THING")
    symbols.append(marker_type)
    if has_adverb:
        symbols.append("ADV")
    symbols.append("PREDATOM")
    if has_neg:
        symbols.append("NEG")
    elif has_cop:
        symbols.append("COP")
    return symbols


def detect_pattern_name(is_general_rule: bool, marker_type: str, adverb_text: Optional[str], neg_text: Optional[str], copula_text: Optional[str]) -> str:
    prefix = "Yもの"
    if not is_general_rule:
        prefix = "Xは" if marker_type == "TOPIC" else "Xが"

    if adverb_text and neg_text:
        return f"{prefix}ADV Yない"
    if adverb_text and copula_text:
        return f"{prefix}ADV Yである"
    if adverb_text:
        return f"{prefix}ADV Y"
    if neg_text:
        return f"{prefix}Yない"
    if copula_text:
        return f"{prefix}Yである"
    return f"{prefix}Y"

def extract_copula(vp_tokens: List[Dict[str, Any]]):
    """
    VP末尾のコピュラを抽出
    対応:
      である
      だ
      です
    """
    if not vp_tokens:
        raise ParseError("VPが空です")

    if len(vp_tokens) >= 2:
        if vp_tokens[-2]["surface"] == "で" and vp_tokens[-1]["base"] == "ある":
            return "である", vp_tokens[:-2]

    if vp_tokens[-1]["surface"] in COPULA_SINGLE:
        return vp_tokens[-1]["surface"], vp_tokens[:-1]

    return None, vp_tokens


def parse_logical_japanese(text: str) -> Dict[str, Any]:
    token_objs = tokenize_text(text, SplitMode.C)
    token_dicts = [token_to_dict(t) for t in token_objs]

    # 1. 主語側と述語側を分割
    left_tokens, right_tokens, topic_idx, marker_type = split_subject_and_vp(token_dicts)

    # 2. 一般ルール（Yものは...）判定
    subject_tokens, is_general_rule = split_np_general_rule(left_tokens)

    # 3. まず否定を優先判定
    neg_info, vp_after_neg = extract_negation(right_tokens)

    # 4. 否定がないときだけコピュラ判定
    if neg_info is None:
        copula_text, vp_after_cop = extract_copula(right_tokens)
    else:
        copula_text, vp_after_cop = None, right_tokens

    # 5. その後に通常副詞判定
    if neg_info is not None:
        adverb_text, vp_core = extract_adverb(vp_after_neg)
        has_neg = True
        has_cop = False
        neg_text = neg_info["negation_text"]
    elif copula_text is not None:
        adverb_text, vp_core = extract_adverb(vp_after_cop)
        has_neg = False
        has_cop = True
        neg_text = None
    else:
        adverb_text, vp_core = extract_adverb(right_tokens)
        has_neg = False
        has_cop = False
        neg_text = None

    # 6. 述語句の抽出
    predicate_tokens = extract_predicate_phrase(vp_core)

    if not predicate_tokens and not (neg_info and neg_info["predicate_base"]):
        raise ParseError("述語が空です")

    subject_text = join_surfaces(subject_tokens)

    # 否定なら辞書形ベースを優先
    if neg_info is not None:
        predicate_text = rebuild_predicate_text_from_tokens(
            predicate_tokens,
            neg_info["predicate_base"]
        )
    else:
        predicate_text = join_surfaces(predicate_tokens)

    symbols = build_cfg_symbols(
        is_general_rule=is_general_rule,
        marker_type=marker_type,
        has_adverb=(adverb_text is not None),
        has_neg=has_neg,
        has_cop=has_cop,
    )

    parser = CFGParser(symbols)
    parse_tree = parser.parse_S()

    pattern_name = detect_pattern_name(
        is_general_rule=is_general_rule,
        marker_type=marker_type,
        adverb_text=adverb_text,
        neg_text=neg_text,
        copula_text=copula_text,
    )

    return {
        "text": text,
        "tokens": token_dicts,
        "subject_text": subject_text,
        "predicate_text": predicate_text,
        "adverb_text": adverb_text,
        "negation_text": neg_text,
        "copula_text": copula_text,
        "marker_type": marker_type,
        "is_general_rule": is_general_rule,
        "pattern": pattern_name,
        "cfg_symbols": symbols,
        "parse_tree": parse_tree,
    }


def print_parse_result(result: Dict[str, Any]):
    print("=== CFG文型認識結果 ===")
    print("pattern       :", result["pattern"])
    print("subject_text  :", result["subject_text"])
    print("predicate_text:", result["predicate_text"])
    print("adverb_text   :", result["adverb_text"])
    print("negation_text :", result["negation_text"])
    print("copula_text   :", result["copula_text"])
    print("marker_type   :", result["marker_type"])
    print("cfg_symbols   :", result["cfg_symbols"])
    print("parse_tree    :", result["parse_tree"])


if __name__ == "__main__":
    while True:
        text = input("入力> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        try:
            result = parse_logical_japanese(text)
            print_parse_result(result)
        except Exception as e:
            print("エラー>", e)
        print()