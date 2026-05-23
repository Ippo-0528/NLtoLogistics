from simanneal import Annealer
import random
import math

# 9個の知識
# 各要素: (述語y, 条件x, 目標真理値t)
# y[x] = t を意味


KNOWLEDGES = [
    ("bird",     "falcon",   1.0),
    ("fly",      "falcon",   0.9),
    ("bird",     "pigeon",   1.0),
    ("fly",      "pigeon",   0.9),
    ("reflexes", "fly",      0.75),
    ("bird",     "penguin",  1.0),
    ("fly",      "penguin",  0.0),
    ("bicycle",  "falcon",   0.0),
    ("bicycle",  "reflexes", 0.75),
]

# 原子論理式の並び順を固定
ATOM_NAMES = [
    "falcon",
    "bird",
    "fly",
    "pigeon",
    "reflexes",
    "penguin",
    "bicycle",
]

NAME_TO_INDEX = {name: i for i, name in enumerate(ATOM_NAMES)}

BIT_SIZE = 16
MIN_VALUE = 1              # 0除算回避のため0は禁止
MAX_VALUE = (1 << BIT_SIZE) - 1  # 65535


def to_bin16(x: int) -> str:
    """16bit二進表記"""
    return format(x, "016b")


def fixed_value(x: int) -> float:
    """
    16bit固定小数点 0.xxxxx... とみなしたときの実数値
    例: 0b1111111111111111 -> 65535/65536
    """
    return x / (1 << BIT_SIZE)


def cond(x: int, y: int) -> float:
    """
    y[x] = (x & y) / x
    """
    if x == 0:
        return 0.0
    return (x & y) / x


def state_to_dict(state):
    """state(list[int]) -> {name: value}"""
    return {ATOM_NAMES[i]: state[i] for i in range(len(ATOM_NAMES))}


def predict_all(state):
    """
    現在の state から 9個の知識の予測値 p_i を計算
    戻り値: list[float]
    """
    atoms = state_to_dict(state)
    preds = []
    for y_name, x_name, _target in KNOWLEDGES:
        x = atoms[x_name]
        y = atoms[y_name]
        preds.append(cond(x, y))
    return preds


def residuals(state):
    """
    各知識の残差 p_i - t_i を返す
    """
    preds = predict_all(state)
    return [preds[i] - KNOWLEDGES[i][2] for i in range(len(KNOWLEDGES))]


def score_max_residual(state):
    """
    評価関数 R = max_i |p_i - t_i|
    """
    errs = residuals(state)
    return max(abs(e) for e in errs)


def pretty_knowledge_report(state):
    """
    各知識について，予測値・目標値・残差を見やすく表示
    """
    preds = predict_all(state)
    print("=== Knowledge report ===")
    for i, (y_name, x_name, target) in enumerate(KNOWLEDGES):
        pred = preds[i]
        err = pred - target
        print(
            f"({i+1}) {y_name}[{x_name}] "
            f"target={target:>5.4f}  pred={pred:>8.6f}  residual={err:+.6f}"
        )
    print(f"max residual = {score_max_residual(state):.6f}")
    print()


def print_atoms(state):
    """
    ①〜⑦ の原子論理式の16bit値を表示
    """
    print("=== Atom values ===")
    for i, name in enumerate(ATOM_NAMES, start=1):
        value = state[i - 1]
        print(f"{i:>2}. {name:<9} = 0.{to_bin16(value)}b  "
              f"(int={value:>5}, fixed={fixed_value(value):.6f})")
    print()


class LogicAnnealer(Annealer):
    """
    simanneal 用クラス
    state は [falcon, bird, fly, pigeon, reflexes, penguin, bicycle]
    各要素は 1..65535 の整数
    """

    def move(self):
        """
        近傍生成:
        基本は1bit反転
        たまに最大残差に関係する原子を優先的に動かす
        """
        # どの知識が最悪か調べる
        errs = residuals(self.state)
        worst_idx = max(range(len(errs)), key=lambda i: abs(errs[i]))
        y_name, x_name, _target = KNOWLEDGES[worst_idx]

        # 70%の確率で「最悪の知識」に関わる変数を優先的に変更
        if random.random() < 0.7:
            candidate_names = [x_name, y_name]
            atom_name = random.choice(candidate_names)
            atom_idx = NAME_TO_INDEX[atom_name]
        else:
            atom_idx = random.randrange(len(self.state))

        # 1bit 反転
        bit_pos = random.randrange(BIT_SIZE)
        self.state[atom_idx] ^= (1 << bit_pos)

        # 0 は禁止
        if self.state[atom_idx] == 0:
            self.state[atom_idx] = 1

    def energy(self):
        """
        simanneal では energy を最小化する
        今回は max residual
        """
        return score_max_residual(self.state)


def random_initial_state():
    """
    初期解をランダム生成
    0 は避ける
    """
    return [random.randint(MIN_VALUE, MAX_VALUE) for _ in ATOM_NAMES]


def run_once(seed=None, steps=50000, tmax=0.5, tmin=1e-5, updates=100):
    """
    焼きなまし1回実行
    """
    if seed is not None:
        random.seed(seed)

    init_state = random_initial_state()
    annealer = LogicAnnealer(init_state)

    annealer.steps = steps
    annealer.Tmax = tmax
    annealer.Tmin = tmin
    annealer.updates = updates

    best_state, best_energy = annealer.anneal()
    return best_state, best_energy


def run_multi_restart(num_restarts=10, base_seed=0):
    """
    複数回走らせて最良解を選ぶ
    """
    best_state = None
    best_energy = float("inf")

    for r in range(num_restarts):
        seed = base_seed + r
        print(f"\n===== Restart {r+1}/{num_restarts} (seed={seed}) =====")
        state, energy = run_once(seed=seed)

        print(f"best energy in this run = {energy:.6f}")

        if energy < best_energy:
            best_energy = energy
            best_state = state[:]

    return best_state, best_energy


if __name__ == "__main__":
    best_state, best_energy = run_multi_restart(num_restarts=10, base_seed=42)

    print("\n\n######## FINAL BEST ########")
    print(f"best max residual = {best_energy:.6f}\n")

    print_atoms(best_state)
    pretty_knowledge_report(best_state)