"""Joint optimization by three-operator splitting in the weighted Hilbert-Schmidt norm."""
import sys
import json
from fractions import Fraction as Rat
from pathlib import Path
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


def rule(sizes, masses, mutant):
    # Pair every possible pair of material coordinates.
    shares = [Rat(w, b) for w, b in zip(masses, sizes)]
    paired = sum(x*(2*(b//2)) for x, b in zip(shares, sizes))
    leftover = sum(masses)-paired
    active = [x for x, b in zip(shares, sizes) if b & 1]
    if mutant:
        active = [x for x, b in zip(shares, sizes) if b == 1]
    largest = max(active, default=Rat(0))
    balanced = min(leftover, 2*(leftover-largest))
    return (paired + (leftover + balanced)*Rat(1, 4))/sum(masses)


def trial(dims, weights, generator):
    # Each array has axes (write/read, reference, site, reference, site).
    # Use the same metric for both variables in each summand.
    coeff = np.array(weights)/sum(weights)/np.array(dims)
    eye = [np.eye(m) for m in dims]

    def cone(a):
        lam, u = np.linalg.eigh(a)
        return (u*np.maximum(lam, 0)[:, None, :]) @ u.conj().transpose(0, 2, 1)

    def affine(mats):
        out = []
        off = -np.eye(2, dtype=complex)*0.5
        for m, h, p, a in zip(dims, eye, coeff, mats):
            t = a.copy().reshape(2, 2, m, 2, m)
            delta = (h - t[:, 0, :, 0, :] - t[:, 1, :, 1, :])/2
            t[:, 0, :, 0, :] += delta
            t[:, 1, :, 1, :] += delta
            off += p*np.trace(t[0], axis1=1, axis2=3)
            out.append(t)
        for t, h in zip(out, eye):
            t[0] -= off[:, None, :, None]*h[None, :, None, :]
        return [t.reshape(2, 2*m, 2*m) for t, m in zip(out, dims)]

    def start(m):
        shape = (2, 2*m, 2*m)
        y = generator.standard_normal(shape) + 1j*generator.standard_normal(shape)
        return (y + y.conj().transpose(0, 2, 1))*0.25

    z = [start(m) for m in dims]
    for step in range(2600):
        x = [cone(a) for a in z]
        # Gradient of Tr(DJ) swaps D and J in this metric.
        y = affine([2*b-a+0.18*b[::-1] for a, b in zip(z, x)])
        diff = [c-b for b, c in zip(x, y)]
        z = [a+v for a, v in zip(z, diff)]
        if step % 8 == 0 and max(np.linalg.norm(v) for v in diff) < 1.e-8:
            break
    if max(np.linalg.norm(a-b) for a, b in zip(x, affine(x))) > 1.e-7:
        return None
    return sum(p*np.vdot(t[0], t[1]).real for p, t in zip(coeff, x))/2


def test_cells():
    from itertools import product
    data = json.loads(Path(__file__).with_name("local.json").read_bytes())
    assert "".join(data["paths"]) == "RRDD"
    assert data["magnet"] == [[int(x != y) for y in range(2)] for x in range(2)]
    cost = data["qutrit_cost"]
    assert cost == [int(bool(j)) for j in range(3)]
    cells = data["boundary"]
    assert len(cells) == 15
    for mask in range(1, 16):
        axes = [a+1 for a in range(4) if (mask >> a) & 1]
        ds = cells["".join(str(x) for x in axes)]
        assert [row[0] for row in ds] == axes
        twice = {}
        for axis, left, right in ds:
            assert [left, right] == ([1, 2] if axes.index(axis) % 2 else [2, 1])
            sub = "".join(str(x) for x in axes if x != axis)
            for other, u, v in cells.get(sub, []):
                for i, j in product(range(2), repeat=2):
                    face = tuple(sorted(((axis, i), (other, j))))
                    twice[face] = twice.get(face, 0) + [left, right][i]*[u, v][j]
        assert all(n % 3 == 0 for n in twice.values())
    # X Z = omega^(-1) Z X on each of the four incident edges.
    step = np.array(data["clock_step"])
    assert np.array_equal(step, [1, 2, 2, 1])
    choices = set(tuple(entry) for entry in data["hop"])
    patterns = list(product(range(3), repeat=4))
    for x, y in product(patterns, repeat=2):
        words = tuple("".join(str(a) for a in z) for z in (x, y))
        active = ((not any(x) and np.array_equal(y, step)) or
                  (not any(y) and np.array_equal(x, step)))
        assert (words in choices) == active
        if active:
            assert words[::-1] in choices
            assert sum(cost[i] for i in x+y) == 4
    assert len(choices) == len(data["hop"]) == 2


def run():
    test_cells()
    problems = json.loads(Path(__file__).with_name("cases.json").read_bytes())
    generator = np.random.Generator(np.random.Philox(813))
    for index, blocks in enumerate(problems, 1):
        sizes, masses = zip(*blocks)
        results = [trial(sizes, masses, generator) for _ in range(5)]
        score = max(r for r in results if r is not None)
        expected = rule(sizes, masses, "--broken" in sys.argv)
        print(index, expected, "%.8f" % score, flush=True)
        if abs(score - float(expected)) > 3e-5:
            sys.exit("FAIL: joint optimum disagrees")
    print("PASS splitting")


if __name__ == "__main__":
    run()
