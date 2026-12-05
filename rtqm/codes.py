"""Pure phase-flip noise and ideal syndrome measurements (Secs. IV and S4)."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, comb, log, log2


def class_losses(W, n, p):
    """(q_opt, deficit) of Eq. (general-classes) from a class enumerator."""
    q = d = 0.0
    for cl in W.values():
        P = [sum(c * p**w * (1 - p) ** (n - w) for w, c in enumerate(cnt) if c) for cnt in cl.values()]
        tot = sum(P)
        q += sum(sorted(P)[:-1])  # the smaller classes, summed directly
        d += sum(x * log2(tot / x) for x in P if x > 0)
    return q, d


def class_coefficients(W):
    """(m, C_log, C_reg, A) of SM Eq. (static-coefficients) from a class enumerator."""
    low = {
        s: {l: next((w, c) for w, c in enumerate(cnt) if c) for l, cnt in cl.items()}
        for s, cl in W.items()
    }
    delta = min(sum(sorted(w for w, _ in cl.values())[:2]) for cl in low.values() if len(cl) > 1)
    m = ceil(delta / 2)
    clog, creg, A = 0, 0.0, 0
    for cl in low.values():
        v = min(w for w, _ in cl.values())
        top = [c for w, c in cl.values() if w == m]
        if v == m - 1 and top:
            clog += sum(top)
            ns = sum(c for w, c in cl.values() if w == v)
            creg += sum(c * log2(ns / c) for c in top)
            A += sum(top)
        elif v == m and len(top) > 1:
            ns = sum(top)
            creg += sum(c * log2(ns / c) for c in top)
            A += ns - max(top)
    return m, clog, creg + clog / log(2), A


def mask(sites, index):
    return sum(1 << index(s) for s in sites)


def surface(d):
    """Rotated CSS patch of SM Sec. surface-xzzx: data at (r, c). Returns (X checks, Z checks) as lists of site lists."""
    X, Z = [], []
    for r in range(d - 1):
        for c in range(d - 1):
            (X if (r + c) % 2 == 0 else Z).append([(r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)])
    for c in range(d - 1):
        if c % 2 == 1:
            X.append([(0, c), (0, c + 1)])
        else:
            X.append([(d - 1, c), (d - 1, c + 1)])
    for r in range(d - 1):
        if r % 2 == 0:
            Z.append([(r, 0), (r + 1, 0)])
        else:
            Z.append([(r, d - 1), (r + 1, d - 1)])
    return X, Z


def surface_code(d, xzzx=False):
    """(n, checks, logicals) for class_enumerator under Z noise on every site. xzzx: Hadamard on the sites with r + c odd."""
    idx = lambda s: s[0] * d + s[1]
    X, Z = surface(d)
    odd = lambda s: xzzx and (s[0] + s[1]) % 2 == 1
    pauli = lambda sites, kind: (
        mask([s for s in sites if (kind == "X") != odd(s)], idx),
        mask([s for s in sites if (kind == "Z") != odd(s)], idx),
    )
    checks = [pauli(x, "X") for x in X] + [pauli(z, "Z") for z in Z]
    logicals = [pauli([(r, 0) for r in range(d)], "X"), pauli([(0, c) for c in range(d)], "Z")]
    return d * d, checks, logicals


def clog_surface(d):
    """Distinct m-site subsets of minimum supports on the rotated CSS patch, SM Eq. (covered-recurrence)."""
    m = (d + 1) // 2
    V = [(r, c) for c in range(d) for r in range(d)]
    succ = {
        (r, c): [(n, c + 1) for n in ({r, r + 1} if (r + c) % 2 == 0 else {r, r - 1}) if 0 <= n < d]
        if c < d - 1
        else []
        for (r, c) in V
    }
    reach = {}
    for c in range(d - 1, -1, -1):
        for r in range(d):
            s = set()
            for nb in succ[(r, c)]:
                s.add(nb)
                s |= reach[nb]
            reach[(r, c)] = s
    h = {v: 1 for v in V}
    for _ in range(2, m + 1):
        nxt = {v: 0 for v in V}
        for u in V:
            for v in reach[u]:
                nxt[v] += h[u]
        h = nxt
    return sum(h.values())


def toric_coefficients(L):
    """(m, C_log, C_reg, A) for iid phase flips on the L x L toric code (SM Sec. code-ties)."""
    if L % 2:
        m = (L + 1) // 2
        c = 2 * L * comb(L, m)
        return m, c, None, c
    c = 2 * L * comb(L, L // 2)
    return L // 2, 0, c, c // 2


def patterns(n, checks, logicals, stop):
    """Enumerate phase-flip supports through the requested weight, using binary commutation."""
    groups = defaultdict(lambda: defaultdict(lambda: [0] * (stop + 1)))
    records = []
    for weight in range(stop + 1):
        for sites in combinations(range(n), weight):
            pattern = sum(1 << i for i in sites)

            def label(operators):
                return sum(((pattern & x).bit_count() % 2) << j for j, (x, _) in enumerate(operators))

            syndrome, logical = label(checks), label(logicals)
            groups[syndrome][logical][weight] += 1
            if stop == n:
                records.append((pattern, weight, syndrome, logical))
    return groups, records


def bicycle_profile(code):
    """Build the half-support graph of SM S4.D; handle isolated pairs by subtraction."""
    l, m, d = code["l"], code["m"], code["d"]
    block = l * m
    half = d // 2
    supports = set()

    def check_row(row, col, polynomials, sign):
        return sum(
            1 << (side * block + (row + sign * a) % l * m + (col + sign * b) % m)
            for side, terms in enumerate(polynomials)
            for a, b in terms
        )

    basis = {}
    checks_z = []
    for row in range(l):
        for col in range(m):
            x = check_row(row, col, (code["A"], code["B"]), 1)
            while x and x.bit_length() in basis:
                x ^= basis[x.bit_length()]
            if x:
                basis[x.bit_length()] = x
            checks_z.append(check_row(row, col, (code["B"], code["A"]), -1))
    for sites in code["representatives"]:
        # One test per orbit suffices since translations preserve both check spaces.
        logical = sum(1 << i for i in sites)
        assert logical.bit_count() == d and all(0 <= i < 2 * block for i in sites)
        assert all((logical & check).bit_count() % 2 == 0 for check in checks_z)
        reduced = logical
        while reduced and reduced.bit_length() in basis:
            reduced ^= basis[reduced.bit_length()]
        assert reduced, "input support is a stabilizer"
        for u in range(l):
            for v in range(m):

                def translate(i):
                    side, local = divmod(i, block)
                    row, col = divmod(local, m)
                    return side * block + (row + u) % l * m + (col + v) % m

                supports.add(sum(1 << translate(i) for i in sites))
    neighbors = defaultdict(set)
    for left, right in combinations(supports, 2):
        common = left & right
        if common.bit_count() < half:
            continue
        bits = []
        while common:
            bit = common & -common
            bits.append(bit)
            common ^= bit
        for selected in combinations(bits, half):
            vertex = sum(selected)
            for other in (left ^ vertex, right ^ vertex):
                neighbors[vertex].add(other)
                neighbors[other].add(vertex)
    edges = len(supports) * comb(d, half) // 2
    counts = Counter({(1, 1): edges - sum(map(len, neighbors.values())) // 2})
    unseen = set(neighbors)
    while unseen:
        vertices = {unseen.pop()}
        queue = list(vertices)
        while queue:
            for other in neighbors[queue.pop()]:
                if other in unseen:
                    unseen.remove(other)
                    vertices.add(other)
                    queue.append(other)
        # Nonadjacent vertices at this syndrome form one logical class.
        parts = Counter(frozenset(vertices - neighbors[x]) for x in vertices)
        assert all(len(part) == count for part, count in parts.items())
        assert sum(map(len, parts)) == len(vertices)
        counts[tuple(sorted(parts.values()))] += 1
    entropy = sum(mult * sum(c * log2(sum(part) / c) for c in part) for part, mult in counts.items())
    recovery = sum(mult * (sum(part) - max(part)) for part, mult in counts.items())
    return dict(
        n=code["n"],
        d=d,
        supports=len(supports),
        ties={str(k): counts[k] for k in sorted(counts)},
        C_log=0,
        C_reg=entropy,
        A=recovery,
    )
