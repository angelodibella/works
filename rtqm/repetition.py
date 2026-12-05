"""Integer record histograms and finite-rate and weak-noise losses (Secs. V, S5–S7)."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, log, log2
import mpmath as mp
import numpy as np


def dimensions(d, rounds):
    if d < 3 or d % 2 != 1 or rounds < 1:
        raise ValueError("odd d >= 3 and rounds >= 1 required")
    n, r, vertices = d * rounds, (d - 1) * (rounds - 1), (d - 1) * rounds
    return n, r, vertices


def census(d, rounds):
    """Return h[detector integer, left-edge logical parity, data w, report w].

    Form the binary signature of each fault edge, then use vectorized doubling
    to enumerate the linear map. No probabilities, rounding or sampling enters.
    Caps precede allocation: <=2^20 histories and <=2 million histogram cells.
    """
    n, r, vertices = dimensions(d, rounds)
    cells = (1 << vertices) * 2 * (n + 1) * (r + 1)
    if n + r > 20 or cells > 2_000_000:
        raise ValueError(f"bounded census cap exceeded: F={n + r}, cells={cells}")
    signatures = []
    for t in range(rounds):
        for j in range(d):
            sig = int(j == 0) << vertices
            if j > 0:
                sig ^= 1 << (t * (d - 1) + j - 1)
            if j < d - 1:
                sig ^= 1 << (t * (d - 1) + j)
            signatures.append(sig)
    for t in range(rounds - 1):
        for j in range(d - 1):
            signatures.append((1 << (t * (d - 1) + j)) ^ (1 << ((t + 1) * (d - 1) + j)))
    labels = np.zeros(1 << (n + r), dtype=np.int64)
    wd = np.zeros_like(labels)
    wr = np.zeros_like(labels)
    for bit, sig in enumerate(signatures):
        size = 1 << bit
        labels[size : 2 * size] = labels[:size] ^ sig
        wd[size : 2 * size] = wd[:size] + int(bit < n)
        wr[size : 2 * size] = wr[:size] + int(bit >= n)
    detector = labels & ((1 << vertices) - 1)
    logical = labels >> vertices
    indices = ((detector * 2 + logical) * (n + 1) + wd) * (r + 1) + wr
    hist = np.bincount(indices, minlength=cells).reshape(1 << vertices, 2, n + 1, r + 1)
    expected = np.array([[comb(n, u) * comb(r, v) for v in range(r + 1)] for u in range(n + 1)])
    if not np.array_equal(hist.sum(axis=(0, 1)), expected):
        raise ArithmeticError("exact binomial normalization failed")
    return hist


def class_masses(hist, p, q):
    n, r = hist.shape[2] - 1, hist.shape[3] - 1
    data = np.array([p**u * (1 - p) ** (n - u) for u in range(n + 1)])
    reports = np.array([q**v * (1 - q) ** (r - v) for v in range(r + 1)])
    return (hist.reshape(-1, (n + 1) * (r + 1)) @ np.outer(data, reports).ravel()).reshape(-1, 2)


def entropy_pairs(a, b):
    """g without subtracting nearly equal entropies, including zero masses."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    out = np.zeros_like(a)
    valid = (a > 0) & (b > 0)
    low, high = np.minimum(a[valid], b[valid]), np.maximum(a[valid], b[valid])
    # Do not form high/low: it can overflow even when the entropy is finite.
    ratio = low / high
    out[valid] = (low * (np.log(high) - np.log(low) + np.log1p(ratio)) + high * np.log1p(ratio)) / log(
        2
    )
    return out


def decoder_choices(hist):
    # A class's minimum occupied joint-weight bin, ordered (total,data).
    n, r = hist.shape[2] - 1, hist.shape[3] - 1
    score = np.full(hist.shape[:2], (n + r + 1) * (n + 1), dtype=np.int64)
    for u in range(n + 1):
        for v in range(r + 1):
            score = np.minimum(score, np.where(hist[:, :, u, v] > 0, (u + v) * (n + 1) + u, score))
    if np.any(score[:, 0] == score[:, 1]):
        raise ArithmeticError("unexpected logical score tie")
    return np.argmin(score, axis=1)


def decoder_counts(hist):
    choice = decoder_choices(hist)
    bad = hist[np.arange(len(choice)), 1 - choice]
    counts = [0] * (hist.shape[2] + hist.shape[3] - 1)
    for u in range(hist.shape[2]):
        for v in range(hist.shape[3]):
            counts[u + v] += int(bad[:, u, v].sum())
    return counts


def evaluate(hist, p, q, decoder=False):
    if not 0 <= p <= 0.5 or not 0 <= q <= 0.5:
        raise ValueError("rates must lie in [0,1/2]")
    masses = class_masses(hist, p, q)
    result = dict(
        q_opt=float(np.min(masses, axis=1).sum()),
        delta=float(entropy_pairs(masses[:, 0], masses[:, 1]).sum()),
        normalization=float(masses.sum()),
    )
    if decoder:
        choice = decoder_choices(hist)
        result["q_dec"] = float(masses[np.arange(len(choice)), 1 - choice].sum())
    return result


def mp_evaluate(hist, p, q, digits=70, decoder=False):
    """Positive terms throughout; exact Fraction class masses if rates rational.

    Output decimal precision is controlled by digits. q_opt/q_dec/gap are also
    exact fractions at rational rates. Entropy always requires transcendental
    evaluation. No Monte Carlo uncertainty or statistical bars are defined.
    """
    p, q = Fraction(p), Fraction(q)
    if not 0 <= p <= Fraction(1, 2) or not 0 <= q <= Fraction(1, 2):
        raise ValueError("rates must lie in [0,1/2]")
    n, r = hist.shape[2] - 1, hist.shape[3] - 1
    # All probability numerators share this denominator.
    denominator = p.denominator**n * q.denominator**r
    pd = [p.numerator**u * (p.denominator - p.numerator) ** (n - u) for u in range(n + 1)]
    qr = [q.numerator**v * (q.denominator - q.numerator) ** (r - v) for v in range(r + 1)]
    masses = [[0, 0] for _ in range(hist.shape[0])]
    for s, l, u, v in np.argwhere(hist):
        masses[int(s)][int(l)] += int(hist[s, l, u, v]) * pd[u] * qr[v]
    optimal = sum(min(pair) for pair in masses)
    assert sum(sum(pair) for pair in masses) == denominator
    out = dict(q_opt_fraction=str(Fraction(optimal, denominator)), digits=digits)
    with mp.workdps(digits):
        delta = mp.mpf(0)
        for a, b in masses:
            if a and b:
                low, high = sorted((mp.mpf(a), mp.mpf(b)))
                delta += (low * mp.log1p(high / low) + high * mp.log1p(low / high)) / mp.log(2)
        out.update(
            q_opt=mp.nstr(mp.mpf(optimal) / denominator, digits),
            delta=mp.nstr(delta / denominator, digits),
            normalization="1",
        )
        if decoder:
            choice = decoder_choices(hist)
            specified = sum(pair[1 - int(c)] for pair, c in zip(masses, choice))
            out.update(
                q_dec=mp.nstr(mp.mpf(specified) / denominator, digits),
                q_dec_fraction=str(Fraction(specified, denominator)),
                gap=mp.nstr(mp.mpf(specified - optimal) / denominator, digits),
                gap_fraction=str(Fraction(specified - optimal, denominator)),
                relative_decoder_excess=mp.nstr(mp.mpf(specified - optimal) / optimal, digits)
                if optimal
                else None,
            )
    return out


def profile(d, rounds):
    """Multiplicity of each (minimum reports, number of completions) group."""
    m = (d + 1) // 2
    counts = Counter()
    for sites in combinations(range(d), m):
        for times in product(range(rounds), repeat=m):
            r = sum(abs(b - a) for a, b in zip(times, times[1:]))
            multiplicity = 1
            for a, b, t, u in zip(sites, sites[1:], times, times[1:]):
                dt = abs(u - t)
                multiplicity *= comb(b - a + dt - 1, dt)
            counts[r, multiplicity] += 1
    return counts


def coefficients(d, rounds, lam=1.0):
    m = (d + 1) // 2
    C = rounds * comb(d, m)
    A, R = float(C), C / log(2)
    for k in range(1, m + 1):
        Nk = 2 * (rounds - 1) * (m - 1) * comb(d - k, m - 1)
        A += Nk * min(1, k * lam)
        R += Nk * float(entropy_pairs(1, k * lam))
    return dict(m=m, A=A, C=C, R=R)


def approximations(d, rounds, p, q, groups=None):
    m = (d + 1) // 2
    groups = profile(d, rounds) if groups is None else groups
    Q, L = 0.0, 0.0
    for (r, n), count in groups.items():
        a, b = p**m, n * p ** (m - 1) * q**r
        Q += count * min(a, b)
        L += count * float(entropy_pairs(a, b))
    c = coefficients(d, rounds, q / p)
    return dict(
        q_uniform=Q,
        delta_uniform=L,
        q_fixed_ratio=c["A"] * p**m,
        delta_log_only=p**m * c["C"] * log2(1 / p),
        delta_full_regular=p**m * (c["C"] * log2(1 / p) + c["R"]),
    )


def certificate(d, T, p):
    """(lower, upper) bounds on q_keep at q = p, SM Eqs. (retained-lower) and (finite-bell-certificate). Exact for Fraction p."""
    m, M = (d + 1) // 2, (d - 1) * (T - 1)
    F = d * T + M
    Q = (d * T - d + 1) * comb(d, m) * p**m * (1 - p) ** (F - m)
    al = lambda r, j: comb(d + r, j) * p**j * (1 - p) ** (d + r - j)
    U = 0
    for r in range(M + 1):
        P = (
            2 * comb(d - 1, r)
            if T == 2
            else T
            if r == 0
            else 2 * (T - 1) * (d - 1)
            if r == 1
            else T * comb(2 * d + 2 * r, r)
        )
        if r <= 1:
            G = sum(al(r, j) for j in range(m + 1, d + r + 1)) + al(r, m) * (1 - (1 - p) ** (F - d - r))
        else:
            G = sum(al(r, j) for j in range(m + r // 2, d + r + 1))
        U += P * G
    return Q, Q + U


def alpha_limits(groups, alpha, lam=1):
    A, C = 0.0, 0.0
    for (r, n), count in groups.items():
        exponent = alpha * r
        A += count * (
            1.0 if exponent < 1 - 1e-12 else min(1.0, n * lam**r) if abs(exponent - 1) < 1e-12 else 0.0
        )
        C += count * max(1 - exponent, 0.0)
    return A, C


def oracle(d, T):
    n, r = d * T, (d - 1) * (T - 1)
    found = defaultdict(int)
    for data in product((0, 1), repeat=n):
        for reports in product((0, 1), repeat=r):
            accumulated = [0] * d
            observed = []
            for t in range(T):
                for j in range(d):
                    accumulated[j] ^= data[t * d + j]
                observed.append(
                    tuple(
                        accumulated[j]
                        ^ accumulated[j + 1]
                        ^ (reports[t * (d - 1) + j] if t < T - 1 else 0)
                        for j in range(d - 1)
                    )
                )
            # Only here convert the directly simulated reported record into the
            # census's documented detector integer, for an entrywise comparison.
            s = 0
            for t in range(T):
                for j in range(d - 1):
                    previous = observed[t - 1][j] if t else 0
                    s |= (observed[t][j] ^ previous) << (t * (d - 1) + j)
            found[s, accumulated[0], sum(data), sum(reports)] += 1
    return found
