from simanneal import Annealer
import random
import json
from pathlib import Path

BIT_SIZE = 16
MIN_VALUE = 1
MAX_VALUE = (1 << BIT_SIZE) - 1


def load_knowledge_base(filepath="knowledge_base.json"):
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"{filepath} が見つかりません")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    atom_names = data["atom_names"]
    knowledges = [tuple(x) for x in data["knowledges"]]

    # 整合性チェック
    atom_set = set(atom_names)
    for y_name, x_name, target in knowledges:
        if y_name not in atom_set:
            raise ValueError(f"述語側原子 {y_name} が atom_names にありません")
        if x_name not in atom_set:
            raise ValueError(f"条件側原子 {x_name} が atom_names にありません")
        if not isinstance(target, (int, float)):
            raise ValueError(f"目標値 {target} が数値ではありません")

    return atom_names, knowledges


ATOM_NAMES, KNOWLEDGES = load_knowledge_base("knowledge_base.json")
NAME_TO_INDEX = {name: i for i, name in enumerate(ATOM_NAMES)}


def to_bin16(x: int) -> str:
    return format(x, "016b")


def fixed_value(x: int) -> float:
    return x / (1 << BIT_SIZE)


def cond(x: int, y: int) -> float:
    if x == 0:
        return 0.0
    return (x & y) / x


def state_to_dict(state):
    return {ATOM_NAMES[i]: state[i] for i in range(len(ATOM_NAMES))}


def predict_all(state):
    atoms = state_to_dict(state)
    preds = []
    for y_name, x_name, _target in KNOWLEDGES:
        x = atoms[x_name]
        y = atoms[y_name]
        preds.append(cond(x, y))
    return preds


def residuals(state):
    preds = predict_all(state)
    return [preds[i] - KNOWLEDGES[i][2] for i in range(len(KNOWLEDGES))]


def score_max_residual(state):
    errs = residuals(state)
    return max(abs(e) for e in errs)


def pretty_knowledge_report(state):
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
    print("=== Atom values ===")
    for i, name in enumerate(ATOM_NAMES, start=1):
        value = state[i - 1]
        print(f"{i:>2}. {name:<12} = 0.{to_bin16(value)}b  "
              f"(int={value:>5}, fixed={fixed_value(value):.6f})")
    print()


class LogicAnnealer(Annealer):
    def move(self):
        errs = residuals(self.state)
        worst_idx = max(range(len(errs)), key=lambda i: abs(errs[i]))
        y_name, x_name, _target = KNOWLEDGES[worst_idx]

        if random.random() < 0.7:
            atom_name = random.choice([x_name, y_name])
            atom_idx = NAME_TO_INDEX[atom_name]
        else:
            atom_idx = random.randrange(len(self.state))

        bit_pos = random.randrange(BIT_SIZE)
        self.state[atom_idx] ^= (1 << bit_pos)

        if self.state[atom_idx] == 0:
            self.state[atom_idx] = 1

    def energy(self):
        return score_max_residual(self.state)


def random_initial_state():
    return [random.randint(MIN_VALUE, MAX_VALUE) for _ in ATOM_NAMES]


def run_once(seed=None, steps=50000, tmax=0.5, tmin=1e-5, updates=100):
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