"""Integer counts for the two-round lexicographic decoder (Sec. S7)."""

from collections import Counter, defaultdict
from itertools import product
from math import comb

LOCAL = ((-3, -2), (-2, -2), (-1, -2), (-1, 0), (0, 0), (1, 0), (1, 2), (2, 2), (3, 2))


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def site(a, b, ell, u):
    n = (a ^ u) + (b ^ u ^ ell)
    return n, n


def step_local(delta, a, b, eta, ell):
    vals = ((0, 0), delta)
    nextvals = []
    for new in (0, 1):
        value = min(add(vals[old], (eta ^ old ^ new, 0)) for old in (0, 1))
        nextvals.append(add(value, site(a, b, ell, new)))
    difference = sub(nextvals[1], nextvals[0])
    assert difference in LOCAL
    return difference, nextvals[0]


TRANSITIONS = {}
for delta0, delta1 in product(LOCAL, repeat=2):
    outcomes = defaultdict(int)
    for a, b, eta in product((0, 1), repeat=3):
        new0, base0 = step_local(delta0, a, b, eta, 0)
        new1, base1 = step_local(delta1, a, b, eta, 1)
        outcomes[(new0, new1, sub(base1, base0), a + b + eta)] += 1
    TRANSITIONS[(delta0, delta1)] = tuple((*outcome, mult) for outcome, mult in outcomes.items())


def finish(table, d):
    F = 3 * d - 1
    fail = [0] * (F + 1)
    for (delta0, delta1, gap), coeff in table.items():
        zero = min((0, 0), delta0)
        one = min(gap, add(gap, delta1))
        assert one != zero  # opposite class data-weight parities differ for odd d
        factor = int(one < zero)
        if factor:
            for w, c in enumerate(coeff):
                fail[w] += factor * c
    m = (d + 1) // 2
    assert not any(fail[:m])
    assert fail[m] == (d + 1) * comb(d, m)
    assert sum(sum(poly) for poly in table.values()) == 1 << F
    return fail


def decoder_enumerators(maxd=21):
    assert maxd <= 21
    table = {}
    for a, b in product((0, 1), repeat=2):
        scores = [[site(a, b, ell, u) for u in (0, 1)] for ell in (0, 1)]
        key = (
            sub(scores[0][1], scores[0][0]),
            sub(scores[1][1], scores[1][0]),
            sub(scores[1][0], scores[0][0]),
        )
        table.setdefault(key, [0] * 3)[a + b] += 1
    saved = {}
    for j in range(2, maxd + 1):
        length = 3 * j
        new = {}
        for (delta0, delta1, gap), poly in table.items():
            for new0, new1, change, w, mult in TRANSITIONS[(delta0, delta1)]:
                key = (new0, new1, add(gap, change))
                target = new.setdefault(key, [0] * length)
                for oldw, c in enumerate(poly):
                    if c:
                        target[oldw + w] += mult * c
        assert len(new) <= 100000
        table = new
        if j % 2:
            saved[j] = dict(d=j, states=len(table), failure_counts=finish(table, j))
    return saved


def record(d, mask):
    current = previous = detectors = 0
    reports = mask >> (2 * d)
    for t in (0, 1):
        current ^= (mask >> (d * t)) & ((1 << d) - 1)
        checks = (current ^ (current >> 1)) & ((1 << (d - 1)) - 1)
        observed = checks ^ (reports if not t else 0)
        detectors |= (previous ^ observed) << (t * (d - 1))
        previous = observed
    return detectors, current & 1


def independently_check(d, expected):
    F = 3 * d - 1
    assert F <= 14
    minimum = defaultdict(lambda: [(F + 1, F + 1), (F + 1, F + 1)])
    histories = []
    for mask in range(1 << F):
        s, l = record(d, mask)
        w = mask.bit_count()
        data = (mask & ((1 << (2 * d)) - 1)).bit_count()
        minimum[s][l] = min(minimum[s][l], (w, data))
        histories.append((s, l, w))
    counts = [0] * (F + 1)
    for s, l, w in histories:
        same = minimum[s][l]
        opposite = minimum[s][1 - l]
        assert opposite != same
        counts[w] += int(opposite < same)
    assert counts == expected


def check_drawn_histories():
    """Independent bounded census of both drawn d=5 records: 16384 histories."""

    def record(a, b, eta):
        return tuple(a[j] ^ a[j + 1] ^ eta[j] for j in range(4)) + tuple(
            b[j] ^ b[j + 1] ^ eta[j] for j in range(4)
        )

    tied = (
        ([1, 0, 0, 0, 0], [0, 0, 1, 0, 1], [0, 0, 0, 0]),
        ([0, 0, 0, 0, 0], [0, 1, 0, 1, 0], [1, 0, 0, 0]),
        ([0, 1, 0, 0, 0], [0, 0, 0, 1, 0], [0, 1, 0, 0]),
    )
    star_record = (1, 0, 0, 0, 0, 1, 1, 1)
    straight_record = (1, 1, 1, 1, 0, 0, 0, 0)
    assert all(record(*h) == star_record for h in tied)
    counts = {s: (Counter(), Counter()) for s in (star_record, straight_record)}
    for bits in product((0, 1), repeat=14):
        a, b, eta = bits[:5], bits[5:10], bits[10:]
        s = record(a, b, eta)
        if s in counts:
            counts[s][a[0] ^ b[0]][(sum(bits), sum(eta))] += 1
    assert min(w for w, _ in counts[star_record][0]) == 3
    assert min(w for w, _ in counts[star_record][1]) == 3
    assert counts[star_record][0][(3, 1)] == 2
    assert counts[star_record][0][(3, 0)] == 0
    assert counts[star_record][1][(3, 0)] == 1
    assert counts[star_record][1][(3, 1)] == 0
    assert min(w for w, _ in counts[straight_record][0]) == 2
    assert min(w for w, _ in counts[straight_record][1]) == 3
    assert counts[straight_record][0][(2, 0)] == 1
    assert counts[straight_record][1][(3, 0)] == 1
    return {
        "distance": 5,
        "census_histories": 16384,
        "star_detectors": star_record,
        "star_leading_multiplicities": [2, 1],
        "straight_detectors": straight_record,
        "straight_minimum_weights": [2, 3],
    }
