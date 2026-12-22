"""复试白板练习。小图递推用于验证数学约定，与 TLCE 原始实现和实验独立。"""
from collections import defaultdict
from itertools import groupby
from math import exp, isclose, log
from random import Random

TABLE = [
    ("edit-bnwiktionary", .0130, .0273, .0280, .0389),
    ("rating", .4905, .6515, .4005, .4271),
    ("facebook-wosn-wall", 1.4487, 2.6216, .4157, .8572),
    ("slashdot-threads", .0221, .0442, .0492, .0846),
    ("ia-prosper-loans", .2943, .5012, .3268, .3893),
    ("edit-cswiki", .1091, .2169, .1562, .2206),
]


def incremental(edges, query, beta, c):
    """边用 (时间, 源, 目标) 表示。同刻边不能相接，包含查询时刻的边。"""
    score, last = {}, {}

    def read(v, t):
        if v not in last:
            return 0.
        return score[v] * exp(-c * (t - last[v]))

    for t, batch in groupby(sorted(edges, key=lambda e: e[0]), key=lambda e: e[0]):
        if t > query:
            break
        delta = defaultdict(float)
        for _, src, dst in batch:
            delta[dst] += beta * (1 + read(src, t))
        for v, inc in delta.items():
            score[v] = read(v, t) + inc
            last[v] = t
    return {v: read(v, query) for v in score}


def enumerate_tiny(edges, query, beta, c):
    """仅用于很小的图。直接枚举所有非空、严格递增时间的游走。"""
    result = defaultdict(float)

    def walk(v, t, first, length):
        result[v] += beta ** length * exp(-c * (query - first))
        for time, src, dst in edges:
            if src == v and t < time <= query:
                walk(dst, time, first, length + 1)

    for t, _, dst in edges:
        if t <= query:
            walk(dst, t, t, 1)
    return dict(result)


if __name__ == "__main__":
    for name, mae, baseline, rmsle, logbase in TABLE:
        print(f"{name:22} MAE {(1-mae/baseline):.2%}  RMSLE {(1-rmsle/logbase):.2%}")
    for t, expected in [(2, 13/16), (1, 5/8)]:
        edges = [(1, "A", "B"), (t, "B", "C"), (3, "A", "C")]
        answer = incremental(edges, 3, .5, log(2))["C"]
        assert isclose(answer, expected)
        print(f"B->C at {t}, TKC(C) = {answer}")
    rng = Random(2027)
    for _ in range(300):
        edges = [(rng.randrange(6), rng.randrange(4), rng.randrange(4))
                 for _ in range(rng.randrange(10))]
        args = edges, rng.randrange(8), rng.choice([.01, .5, 1.]), rng.uniform(.01, 2.)
        actual, check = incremental(*args), enumerate_tiny(*args)
        assert actual.keys() == check.keys()
        assert all(isclose(actual[k], check[k], rel_tol=1e-10, abs_tol=1e-12) for k in check)
    print("300 random tiny graphs passed.")

