from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Tuple


# ==========================================
# 1. knowledge_base.json 読み込み
# ==========================================
def load_knowledge_base(filepath: str = "knowledge_base.json"):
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
            raise ValueError(f"目標値 {target} が数値ではありません: {target}")

    return atom_names, knowledges


ATOM_NAMES, KNOWLEDGES = load_knowledge_base("knowledge_base.json")
NAME_TO_INDEX = {name: i for i, name in enumerate(ATOM_NAMES)}

BIT_SIZE = 16
MIN_VALUE = 1
MAX_VALUE = (1 << BIT_SIZE) - 1  # 65535


# ==========================================
# 2. 基本関数
# ==========================================
def to_bin16(x: int) -> str:
    return format(x, "016b")


def fixed_value(x: int) -> float:
    return x / (1 << BIT_SIZE)


def cond(x: int, y: int) -> float:
    """
    y[x] = (x & y) / x
    """
    if x == 0:
        return 0.0
    return (x & y) / x


def state_to_dict(state: List[int]) -> dict:
    return {ATOM_NAMES[i]: state[i] for i in range(len(ATOM_NAMES))}


def predict_all(state: List[int]) -> List[float]:
    atoms = state_to_dict(state)
    preds = []
    for y_name, x_name, _target in KNOWLEDGES:
        x = atoms[x_name]
        y = atoms[y_name]
        preds.append(cond(x, y))
    return preds


def residuals(state: List[int]) -> List[float]:
    preds = predict_all(state)
    return [preds[i] - KNOWLEDGES[i][2] for i in range(len(KNOWLEDGES))]


def score_max_residual(state: List[int]) -> float:
    errs = residuals(state)
    return max(abs(e) for e in errs)


def pretty_knowledge_report(state: List[int]) -> None:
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


def print_atoms(state: List[int]) -> None:
    print("=== Atom values ===")
    for i, name in enumerate(ATOM_NAMES, start=1):
        value = state[i - 1]
        print(
            f"{i:>2}. {name:<20} = 0.{to_bin16(value)}b  "
            f"(int={value:>5}, fixed={fixed_value(value):.6f})"
        )
    print()


# ==========================================
# 3. GA 本体
# ==========================================
def random_individual() -> List[int]:
    return [random.randint(MIN_VALUE, MAX_VALUE) for _ in ATOM_NAMES]


def initialize_population(pop_size: int) -> List[List[int]]:
    return [random_individual() for _ in range(pop_size)]


def fitness(individual: List[int]) -> float:
    """
    評価値が小さいほどよいので，
    大きいほどよい適応度に変換
    """
    score = score_max_residual(individual)
    return 1.0 / (1.0 + score)


def tournament_selection(population: List[List[int]], k: int = 3) -> List[int]:
    candidates = random.sample(population, k)
    best = min(candidates, key=score_max_residual)
    return best[:]


def one_point_crossover(parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
    n = len(parent1)
    if n != len(parent2):
        raise ValueError("親個体の長さが一致しません")

    if n < 2:
        return parent1[:], parent2[:]

    cut = random.randint(1, n - 1)
    child1 = parent1[:cut] + parent2[cut:]
    child2 = parent2[:cut] + parent1[cut:]
    return child1, child2


def bit_flip_mutation(individual: List[int], mutation_rate: float = 0.1) -> None:
    if random.random() >= mutation_rate:
        return

    atom_idx = random.randrange(len(individual))
    bit_pos = random.randrange(BIT_SIZE)

    individual[atom_idx] ^= (1 << bit_pos)

    if individual[atom_idx] == 0:
        individual[atom_idx] = 1


def evolve(
    pop_size: int = 50,
    generations: int = 200,
    crossover_rate: float = 0.9,
    mutation_rate: float = 0.1,
    elite_size: int = 2,
    tournament_k: int = 3,
    seed: int | None = None,
) -> Tuple[List[int], float]:
    if seed is not None:
        random.seed(seed)

    population = initialize_population(pop_size)

    best_individual = min(population, key=score_max_residual)
    best_score = score_max_residual(best_individual)

    for gen in range(generations):
        population.sort(key=score_max_residual)

        # エリート保存
        new_population = [ind[:] for ind in population[:elite_size]]

        while len(new_population) < pop_size:
            parent1 = tournament_selection(population, k=tournament_k)
            parent2 = tournament_selection(population, k=tournament_k)

            if random.random() < crossover_rate:
                child1, child2 = one_point_crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            bit_flip_mutation(child1, mutation_rate)
            bit_flip_mutation(child2, mutation_rate)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = new_population

        current_best = min(population, key=score_max_residual)
        current_score = score_max_residual(current_best)

        if current_score < best_score:
            best_score = current_score
            best_individual = current_best[:]

        if gen % 10 == 0 or gen == generations - 1:
            print(f"Generation {gen:>3}: best max residual = {best_score:.6f}")

    return best_individual, best_score


# ==========================================
# 4. 実行
# ==========================================
if __name__ == "__main__":
    print("=== Loaded knowledge base ===")
    print(f"number of atoms      : {len(ATOM_NAMES)}")
    print(f"number of knowledges : {len(KNOWLEDGES)}")
    print()

    best_state, best_score = evolve(
        pop_size=80,
        generations=300,
        crossover_rate=0.9,
        mutation_rate=0.2,
        elite_size=4,
        tournament_k=4,
        seed=42,
    )

    print("\n######## FINAL BEST ########")
    print(f"best max residual = {best_score:.6f}\n")

    print_atoms(best_state)
    pretty_knowledge_report(best_state)
    