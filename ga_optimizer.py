import random
import math
import json
from pathlib import Path

BIT_SIZE = 16
MIN_VALUE = 1
MAX_VALUE = (1 << BIT_SIZE) - 1   # 65535
INITIAL_NUMBER=50

"""
個体=[遺伝子1, 遺伝子2, 遺伝子3, 遺伝子4, 遺伝子5, 遺伝子6, 遺伝子7]
この個体をいっぱい作ろう
Q初期個体群には何個の個体を生成しようか
"""

def load_knowledge_base(filepath="knowledge_base.json"):
    path = Path(filepath)
    with open(path, "r", encoding="utf-8") as json_open:
        data_load= json.load(json_open)
    atom_data=data_load["atom_names"]
    knowledge_data=data_load["knowledges"]
    for i in atom_data:
        print(i)
    for i in knowledge_data:
        print(json.dumps(i, ensure_ascii=False))
    
    return atom_data, knowledge_data
    
ATOM_NAMES, KNOWLEDGES = load_knowledge_base()

def random_individual(): #初期1個体生成
    return [random.randint(MIN_VALUE, MAX_VALUE) for _ in ATOM_NAMES]

def initial_induviduals():
    return [random_individual() for _ in range(INITIAL_NUMBER)]

def print_population(population, max_show): #初期解確認用関数
    for i, individual in enumerate(population[:max_show], start=1):
        print(f"individual {i}: {individual}")

print_population(initial_induviduals(),INITIAL_NUMBER)
