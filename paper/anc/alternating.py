"""Alternating complex semidefinite programs for one thermal qubit."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import warnings

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
warnings.filterwarnings("ignore", message="CUDA path could not be detected.*")
import cvxpy as cp
import numpy as np


def prediction(rows, broken):
    total = sum(w for _, w in rows)
    slots = [Fraction(w, total*b) for b, w in rows if b % 2]
    r = sum(slots, Fraction())
    penalty = max(0, 2*max(slots, default=0) - r)
    return 1 - r/2 - Fraction(0 if broken else penalty)/4


def optimizers(rows, writer):
    total = sum(w for b, w in rows)
    blocks, targets, constraints = [], [], []
    objective, marginal = 0, 0
    for b, w in rows:
        X = cp.Variable((2*b, 2*b), hermitian=True)
        P = cp.Parameter(X.shape)
        Q = cp.Parameter(X.shape)
        blocks.append(X)
        targets.append((P, Q))
        constraints += [X >> 0, X[:b, :b] + X[b:, b:] == np.eye(b)]
        a = w / (b*total)
        if writer:
            marginal += a * cp.bmat([
                [cp.trace(X[i*b:(i+1)*b, j*b:(j+1)*b])
                 for j in range(2)] for i in range(2)])
        objective += (a/2) * (cp.sum(cp.multiply(P, cp.real(X)))
                              + cp.sum(cp.multiply(Q, cp.imag(X))))
    if writer:
        constraints.append(marginal == np.eye(2)/2)
    problem = cp.Problem(cp.Maximize(objective), constraints)

    def solve(other):
        for (p, q), matrix in zip(targets, other):
            p.value, q.value = matrix.real, matrix.imag
        problem.solve(solver="CLARABEL", tol_gap_abs=1e-7, tol_feas=1e-7,
                      tol_gap_rel=1e-7, warm_start=False)
        if problem.status not in ("optimal", "optimal_inaccurate"):
            raise ArithmeticError(problem.status)
        return [x.value.copy() for x in blocks]
    return solve


def error(rows, D, J):
    ref = np.zeros((2, 2), dtype=complex)
    total = sum(w for _, w in rows)
    err = 0.
    for (b, w), x, y in zip(rows, D, J):
        for m in (x, y):
            err = max(err, -np.linalg.eigvalsh(m)[0],
                      np.linalg.norm(m[:b, :b]+m[b:, b:]-np.eye(b)))
        ref += w/(total*b)*np.einsum("aibi->ab", x.reshape(2, b, 2, b))
    return max(err, np.linalg.norm(ref-np.eye(2)/2))


def search(rows, rng):
    def fresh(b):
        a = rng.normal(size=(2*b, 2*b, 2)) @ np.array([1, 1j])
        return (a+a.conj().T)/2

    write = optimizers(rows, True)
    read = optimizers(rows, False)
    best = -1
    total = sum(w for _, w in rows)
    for run in range(3):
        J = [fresh(b) for b, _ in rows]
        prev = -1
        for _ in range(35):
            D = write(J)
            J = read(D)
            score = sum(w*np.trace(x@y).real/(2*b*total)
                        for (b, w), x, y in zip(rows, D, J))
            if error(rows, D, J) > 2e-6:
                raise ArithmeticError("infeasible pair")
            best = max(best, score)
            if abs(score-prev) < 1e-8:
                break
            prev = score
    return best


def check_local_rules():
    from itertools import combinations, product
    t = json.loads(Path(__file__).with_name("local.json").read_text())
    assert t["paths"] == ["R", "R", "D", "D"]
    for i, j in product(range(2), repeat=2):
        assert t["magnet"][i][j] == i ^ j
    assert t["qutrit_cost"] == [0, 1, 1]
    boundary = {}
    for k in range(1, 5):
        for cell in combinations("1234", k):
            entries = []
            for i, axis in enumerate(cell):
                # Signed tensor differential, low and high endpoint.
                sign = (-1)**i
                entries.append([int(axis), (-sign) % 3, sign % 3])
            boundary["".join(cell)] = entries
    assert t["boundary"] == boundary
    change = [(-x) % 3 for _, low, high in boundary["12"] for x in (low, high)]
    assert t["clock_step"] == change
    source = "".join(map(str, change))
    assert t["hop"] == [[source, "0000"], ["0000", source]]
    for words in product("012", repeat=8):
        pair = ["".join(words[:4]), "".join(words[4:])]
        possible = pair in t["hop"]
        assert possible == (sorted(pair) == ["0000", source])
        if possible:
            assert t["hop"][1-t["hop"].index(pair)] == pair[::-1]


def main():
    check_local_rules()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broken", action="store_true",
                        help="omit the imbalance cost")
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("cases.json").read_text())
    rng = np.random.default_rng(1220)
    for i, rows in enumerate(cases):
        value = search(rows, rng)
        theory = prediction(rows, args.broken)
        print(i+1, theory, f"{value:.8f}", flush=True)
        if abs(value-float(theory)) > 3e-5:
            raise SystemExit("FAIL: direct optimum disagrees")
    print("PASS alternating")


if __name__ == "__main__":
    main()
