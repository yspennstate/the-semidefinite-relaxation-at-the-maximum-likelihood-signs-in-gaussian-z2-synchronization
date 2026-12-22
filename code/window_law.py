"""Semidefinite relaxation of Gaussian Z2 synchronization in the critical window.

Model: A = J - I + sigma W (planted signs all +1), W symmetric with zero diagonal
and independent standard normal entries above it, u = sqrt(n-1)/sigma.
u is chosen so that n * Phi(-u) = lambda exactly.

Modes
  matrices  N LAMBDA SECONDS SEED   sample matrices, find the maximizing signs x by local
            search, count the negative eigenvalues of S = diag(x_i (Ax)_i) - A
            (no semidefinite solver), and count the planted fields with
            |h_i| < sigma^2 and |h_i| < s sigma^2, s = 1 + 2/u^2 + 9/u^4.
            One row per matrix: n, lambda, seed, draw, negative eigenvalues,
            x equals the planted signs, and the two counts.
  excess    N LAMBDA SECONDS SEED   four more columns: lower and upper bound for the
            value of the relaxation minus x'Ax, divided by sigma^2 (block coordinate
            ascent over unit vectors in R^4, and a dual bound), and the sums of
            (1-l_i/sigma^2)_+^2 and (s-l_i/sigma^2)_+^2/s.
  summary   FILES                   averages of the rows in the files.
  formulas  LAMBDA N1 N2 ...        limit law and finite-size formulas, no sampling.

The local search is not proved to reach the maximum of x'Ax; when S has no negative
eigenvalue on the complement of x, the maximum is certified.  Requires numpy.
"""
import math
import sys
import time

import numpy as np


def Phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def solve_u(n, lam):
    lo, hi = 0.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if n * Phi(-mid) > lam:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def threshold(u):
    return 1.0 + 2.0 / u ** 2 + 9.0 / u ** 4


def mean_count(n, u, s):
    return n * (Phi(-u + s / u) - Phi(-u - s / u))


def sample(n, sigma, rng):
    g = np.triu(rng.standard_normal((n, n)), 1)
    a = sigma * (g + g.T) + 1.0
    np.fill_diagonal(a, 0.0)
    return a


def ascend(a, x):
    """Single flips, then pair flips, until neither improves the objective."""
    x = x.copy()
    f = a @ x
    n = len(x)
    while True:
        l = x * f
        i = int(np.argmin(l))
        if l[i] < 0:
            f -= 2 * x[i] * a[i]
            x[i] = -x[i]
            continue
        # flipping {i, j} changes x'Ax by -4 (l_i + l_j - 2 x_i x_j A_ij)
        idx = np.argsort(l)[: min(n, 60)]
        c = l[idx][:, None] + l[idx][None, :]
        c = c - 2 * (x[idx][:, None] * a[np.ix_(idx, idx)] * x[idx][None, :])
        np.fill_diagonal(c, np.inf)
        p, q = np.unravel_index(int(np.argmin(c)), c.shape)
        if c[p, q] < 0:
            for k in (idx[p], idx[q]):
                f -= 2 * x[k] * a[k]
                x[k] = -x[k]
            continue
        return x, float(x @ f)


def best_signs(a):
    n = a.shape[0]
    starts = [np.ones(n)]
    y = np.ones(n)
    for _ in range(20):
        y = np.where(a @ y >= 0, 1.0, -1.0)
    starts.append(y)
    v = np.linalg.eigh(a)[1][:, -1]
    starts.append(np.where(v >= 0, 1.0, -1.0))
    best = None
    for s in starts:
        x, val = ascend(a, s)
        if best is None or val > best[1]:
            best = (x, val)
    x, val = best
    # all flips of the eight weakest sites: flipping F changes x'Ax by
    # -4 (sum of l over F) + 4 (sum over ordered pairs in F of x_i A_ij x_j)
    masks = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(float)
    while True:
        l = x * (a @ x)
        weak = np.argsort(l)[:8]
        c = x[weak][:, None] * a[np.ix_(weak, weak)] * x[weak][None, :]
        gain = -4 * masks @ l[weak] + 4 * np.sum((masks @ c) * masks, axis=1)
        k = int(np.argmax(gain))
        if gain[k] < 1e-9:
            break
        s = x.copy()
        s[weak[masks[k] > 0]] *= -1
        x, val = ascend(a, s)
    if x.sum() < 0:
        x = -x
    return x, val


def relaxation(a, x, s2, r=4, rounds=40):
    """Lower and upper bounds for the semidefinite value."""
    n = a.shape[0]
    rng = np.random.default_rng(0)
    v = np.zeros((n, r))
    v[:, 0] = x
    v += 0.2 * rng.standard_normal((n, r))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    for _ in range(rounds):
        for _ in range(50):
            for i in range(n):
                w = a[i] @ v
                v[i] = w / math.sqrt(w @ w)
        y = np.sum(v * (a @ v), axis=1)
        low = float(y.sum())
        up = low + n * max(0.0, -float(np.linalg.eigvalsh(np.diag(y) - a)[0]))
        if up - low < 0.01 * s2:
            break
    return low, up


def wilson(k, n):
    z = 1.96
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    mode = sys.argv[1]
    if mode == "formulas":
        lam = float(sys.argv[2])
        c = math.e - 1 / math.e
        print("lambda=%g limit: P(tight)=%.4f mean count=%.4f mean excess=%.4f"
              % (lam, math.exp(-lam * c), lam * c, 4 * lam * (math.sinh(1) - 1)))
        print("n,u,mean(s=1),P(s=1),mean(s=1+2/u^2),P,mean(s=1+2/u^2+9/u^4),P")
        for n in map(float, sys.argv[3:]):
            u = solve_u(n, lam)
            row = [mean_count(n, u, s) for s in (1.0, 1 + 2 / u ** 2, threshold(u))]
            print("%g,%.4f,%s" % (n, u, ",".join("%.4f,%.4f" % (m, math.exp(-m)) for m in row)))
        return
    if mode == "summary":
        summary(sys.argv[2:])
        return
    n, lam, secs, seed = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    t0 = time.time()
    u = solve_u(n, lam)
    sigma = math.sqrt(n - 1) / u
    s2 = sigma ** 2
    s = threshold(u)
    draw = 0
    while time.time() - t0 < secs:
        rng = np.random.default_rng([seed, draw])
        a = sample(n, sigma, rng)
        h = a.sum(axis=1)
        x, val = best_signs(a)
        l = x * (a @ x)
        ev = np.linalg.eigvalsh(np.diag(l) - a + np.outer(x, x))
        row = [n, lam, seed, draw, int(np.sum(ev < 0)), int(np.all(x > 0)),
               int(np.sum(np.abs(h) < s2)), int(np.sum(np.abs(h) < s * s2))]
        if mode == "excess":
            low, up = relaxation(a, x, s2)
            row += ["%.5f" % ((low - val) / s2), "%.5f" % ((up - val) / s2),
                    "%.5f" % np.sum(np.clip(1 - l / s2, 0, None) ** 2),
                    "%.5f" % np.sum(np.clip(s - l / s2, 0, None) ** 2 / s)]
        print(",".join(map(str, row)), flush=True)
        draw += 1


def summary(paths):
    groups = {}
    for p in paths:
        for line in open(p):
            r = [float(t) for t in line.split(",")]
            groups.setdefault((int(r[0]), r[1], len(r)), []).append(r[4:])
    for (n, lam, width), rows in sorted(groups.items()):
        r = np.array(rows)
        k = len(r)
        u = solve_u(n, lam)
        tight = r[:, 0] == 0
        plant = r[:, 1] == 1
        lo, hi = wilson(int(tight.sum()), k)
        m1, m = mean_count(n, u, 1.0), mean_count(n, u, threshold(u))
        print("n=%d lambda=%g draws=%d tight=%d frac=%.3f [%.3f,%.3f] mean_neg=%.3f"
              % (n, lam, k, tight.sum(), tight.mean(), lo, hi, r[:, 0].mean()))
        print("  x=plant %.3f  tight and x=plant %.3f  tight equals (no |h|<sigma^2) %.3f"
              "  tight equals (no |h|<s sigma^2) %.3f  counts equal %.3f"
              % (plant.mean(), (plant & tight).mean(), (tight == (r[:, 2] == 0)).mean(),
                 (tight == (r[:, 3] == 0)).mean(), (r[:, 0] == r[:, 3]).mean()))
        print("  formula s=1: mean %.3f P %.3f; s=1+2/u^2+9/u^4: mean %.3f P %.3f; limit P %.3f"
              % (m1, math.exp(-m1), m, math.exp(-m), math.exp(-lam * (math.e - 1 / math.e))))
        if width > 8:
            low, up, p1, ps = r[:, 4], r[:, 5], r[:, 6], r[:, 7]
            print("  excess/sigma^2: mean lower %.4f upper %.4f max width %.1e; sum (1-l)^2 mean %.4f;"
                  " sum (s-l)^2/s mean %.4f; correlations %.3f %.3f"
                  % (low.mean(), up.mean(), (up - low).max(), p1.mean(), ps.mean(),
                     np.corrcoef(low, p1)[0, 1], np.corrcoef(low, ps)[0, 1]))


if __name__ == "__main__":
    main()
