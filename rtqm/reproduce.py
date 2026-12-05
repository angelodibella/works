# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["numpy==2.4.6", "mpmath==1.3.0", "scipy==1.17.1", "cvxpy==1.9.3", "clarabel==0.11.1"]
# ///
"""Reproduce the numerical data for Response theory of quantum memory."""

import argparse
import csv
import hashlib
import json
import os
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import comb, log, log2, log10, pi, sin
from pathlib import Path
from tempfile import TemporaryDirectory

# Set before loading NumPy or the SDP solver.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import channels
import codes
import decoder
import repetition as rep


def table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def static_codes(out):
    coefficients, curves = [], []
    for d, family in product((3, 5), ("surface", "XZZX")):
        n, checks, logicals = codes.surface_code(d, family == "XZZX")
        counts, records = codes.patterns(n, checks, logicals, n if d == 3 else (d + 1) // 2)
        m, clog, creg, recovery = codes.class_coefficients(counts)
        coefficients.append(dict(family=family, d=d, m=m, C_log=clog, C_reg=creg, A=recovery))
        if d == 3:
            for p in (10 ** (-4 + k / 4) for k in range(15)):
                q, delta = codes.class_losses(counts, n, p)
                curves.append(dict(family=family, d=d, p=p, q_opt=q, delta=delta))
            if family == "surface":
                singles = {(s, l) for _, w, s, l in records if w == 1}
                rows = [
                    dict(
                        mask=b,
                        weight=w,
                        syndrome=s,
                        logical=l,
                        ambiguous_pair=int(
                            w == 2
                            and any((s, other) in singles for other in (0, 1, 2, 3) if other != l)
                        ),
                    )
                    for b, w, s, l in records
                ]
                assert sum(r["ambiguous_pair"] for r in rows) == 18
                table(out / "surface_patterns.csv", rows)
    for d in range(2, 22):
        m, clog, creg, recovery = codes.toric_coefficients(d)
        coefficients.append(dict(family="toric", d=d, m=m, C_log=clog, C_reg=creg, A=recovery))
        if d % 2 and d > 5:
            for family, c in (("surface", codes.clog_surface(d)), ("XZZX", comb(d, m))):
                coefficients.append(
                    dict(
                        family=family,
                        d=d,
                        m=m,
                        C_log=c,
                        C_reg=c / log(2) if family == "XZZX" else None,
                        A=c,
                    )
                )
    table(out / "code_coefficients.csv", coefficients)
    table(out / "code_curves.csv", curves)
    inputs = json.loads(Path(__file__).with_name("bicycle-supports.json").read_text())
    dump(out / "bicycle.json", [codes.bicycle_profile(code) for code in inputs])


def channel_data(out):
    kernels = [
        dict(x=x, recovery=channels.kernel_recovery(x), entropy=channels.kernel_entropy(x))
        for x in np.logspace(-3, 0, 241)
    ]
    table(out / "kernels.csv", kernels)
    examples = []
    for p in (10 ** (-4 + k / 4) for k in range(15)):
        for name, fn in (
            ("hidden flip", channels.hidden_flip),
            ("classical flag", channels.flagged_dephasing),
            ("quantum flag", channels.quantum_flag),
        ):
            q, delta = fn(p)
            examples.append(dict(model=name, p=p, q_opt=q, delta=delta))
        examples.append(
            dict(model="four-qubit damping", p=p, q_opt=None, delta=channels.adc_delta(pi / 4, p))
        )
    leading = {
        "hidden flip": (1, 1, 1 / log(2), 1),
        "classical flag": (1, 0, 1, 0.5),
        "quantum flag": (3, 1, 0, 1),
        "four-qubit damping": (2, 1, 1 / (2 * log(2)) + 2.5 - 0.75 * log2(3), 1),
    }
    for row in examples:
        m, c, r, a = leading[row["model"]]
        row.update(
            m=m, delta_leading=row["p"] ** m * (c * log2(1 / row["p"]) + r), q_leading=a * row["p"] ** m
        )
    table(out / "examples.csv", examples)
    sweep = []
    params = [(k * pi / 128, p) for p in (0.1, 0.05, 0.02) for k in range(33)]
    params.extend((pi / 4, 10 ** (-2 + k / 4)) for k in range(8))
    for theta, p in params:
        lower, upper, it = channels.solve(theta, p)
        assert -1e-10 < (upper - lower) / p**2 < 1e-8
        sweep.append(
            dict(
                theta=theta,
                p=p,
                delta=channels.adc_delta(theta, p),
                coefficient_lower=lower / p**2,
                coefficient_upper=upper / p**2,
                coherence=abs(sin(2 * theta)),
                leading=channels.adc_crec(theta),
                iterations=it,
            )
        )
    table(out / "damping_sweep.csv", sweep)
    rows = []
    for theta, p in product((0, pi / 8, pi / 4), (0.1, 0.05, 0.02)):
        row = channels.check(theta, p, out, len(rows))
        other = next(v for v in sweep if abs(v["theta"] - theta) < 1e-14 and v["p"] == p)
        assert row["status"] in ("optimal", "optimal_inaccurate") and row["gap"] < 2.8e-9
        assert other["coefficient_lower"] <= row["coefficient_upper"] + 1e-7
        assert row["coefficient_lower"] <= other["coefficient_upper"] + 1e-7
        rows.append(row)
    dump(out / "recovery.json", rows)


def discarded(d, rounds, p):
    # Rational arithmetic also avoids cancellation for very small rates.
    x = (1 - (1 - 2 * p) ** rounds) / 2
    return sum(comb(d, j) * x**j * (1 - x) ** (d - j) for j in range((d + 1) // 2, d + 1))


def distances(out):
    p, target = Fraction(1, 1000), Fraction(1, 10**15)
    results, sizes = [], []
    for t in range(2, 10):
        keep = drop = None
        for d in range(1, 26, 2):
            q = discarded(d, t, p)
            if drop is None and q <= target:
                drop = d
            if d == 1:
                lo = hi = p if t == 1 else (1 - (1 - 2 * p) ** t) / 2
            elif keep is None or t == 8:
                lo, hi = rep.certificate(d, t, p)
            else:
                continue
            results.append(dict(rounds=t, d=d, lower=str(lo), upper=str(hi), discarded=str(q)))
            if hi <= target and keep is None:
                keep = d
            elif keep is None and lo <= target:
                assert t == 9 and d == 13
                break
        if t <= 8:
            assert keep and drop
            sizes.append(dict(rounds=t, keep=keep, discard=drop))
    table(out / "distance_certificates.csv", results)
    table(out / "minimum_distances.csv", sizes)


def decoder_data(out, counts):
    dump(out / "failure_counts.json", counts)
    for d in (3, 5):
        decoder.independently_check(d, counts[d]["failure_counts"])
    dump(out / "drawn_records.json", decoder.check_drawn_histories())
    rows = []
    with localcontext() as ctx:
        ctx.prec = 70
        for d in (7, 11, 15, 21):
            weights = counts[d]["failure_counts"]
            m, F = (d + 1) // 2, len(weights) - 1
            for k in range(601):
                p = Decimal(str(10 ** (-5 + (log10(0.03) + 5) * k / 600)))
                if k in (0, 600):
                    p = Decimal(".00001") if k == 0 else Decimal(".03")
                q = sum(c * p**w * (1 - p) ** (F - w) for w, c in enumerate(weights) if c)
                rows.append(
                    dict(d=d, p=p, q_dec=f"{q:.17E}", ratio=f"{q / ((d + 1) * comb(d, m) * p**m):.17E}")
                )
    table(out / "decoder_curves.csv", rows)


def finite_rates(out, counts):
    equal, precise = [], []
    for d, t in ((3, 1), (3, 2), (3, 3), (3, 4), (5, 1), (5, 2), (7, 1), (7, 2)):
        h = rep.census(d, t)
        np.savez_compressed(out / f"d{d}_T{t}.npz", hist=h)
        if (d, t) in ((3, 1), (3, 2), (3, 3), (5, 2)):
            oracle = rep.oracle(d, t)
            assert len(oracle) == np.count_nonzero(h) and all(h[key] == v for key, v in oracle.items())
        if t == 2:
            assert rep.decoder_counts(h) == counts[d]["failure_counts"]
        groups = rep.profile(d, t)
        for p in np.logspace(-8, -1, 141):
            v = rep.evaluate(h, p, p, t == 2)
            v.setdefault("q_dec", None)
            equal.append(dict(d=d, rounds=t, p=p, q=p, **v, **rep.approximations(d, t, p, p, groups)))
        rates = [("1/1000", "1/1000"), ("1/100000000", "1/100000000")]
        if (d, t) == (5, 2):
            rates += [("1/100000000", "1/100"), ("1/100000000", "1/1000000000000")]
        for p, q in rates:
            a = rep.mp_evaluate(h, p, q, 70, t == 2 and p == q)
            b = rep.mp_evaluate(h, p, q, 90, t == 2 and p == q)
            with localcontext() as ctx:
                ctx.prec = 100
                assert abs(Decimal(a["delta"]) / Decimal(b["delta"]) - 1) < Decimal("1e-68")
            precise.append(dict(d=d, rounds=t, p=p, q=q, **b))
    windows = []
    for key, target in (
        ("q_uniform", "q_opt"),
        ("q_fixed_ratio", "q_opt"),
        ("delta_uniform", "delta"),
        ("delta_log_only", "delta"),
        ("delta_full_regular", "delta"),
    ):
        for item in equal:
            item[key + "_relative_error"] = abs(item[key] / item[target] - 1)
        for d, t in sorted({(v["d"], v["rounds"]) for v in equal}):
            selected = [v for v in equal if v["d"] == d and v["rounds"] == t]
            for tolerance in (0.01, 0.05, 0.1):
                index = next(
                    (i for i, v in enumerate(selected) if v[key + "_relative_error"] > tolerance),
                    len(selected),
                )
                windows.append(
                    dict(
                        d=d,
                        rounds=t,
                        approximation=key,
                        tolerance=tolerance,
                        last_contiguous_grid_p=selected[index - 1]["p"] if index else None,
                        first_failing_grid_p=selected[index]["p"] if index < len(selected) else None,
                    )
                )
    for item in equal:
        item["relative_decoder_excess"] = (
            (item["q_dec"] - item["q_opt"]) / item["q_opt"] if item["q_dec"] is not None else None
        )
    table(out / "equal_rate.csv", equal)
    table(out / "accuracy_windows.csv", windows)
    dump(out / "precision.json", precise)
    with np.load(out / "d5_T2.npz") as archive:
        h = archive["hist"]
    groups = rep.profile(5, 2)
    # The leftmost detector is bit zero in each row of the illustrated record, SM S7.E.
    record = int("1101"[::-1], 2) | (int("1000"[::-1], 2) << 4)
    by_class = [
        [
            sum(int(h[record, l, u, w - u]) for u in range(h.shape[2]) if 0 <= w - u < h.shape[3])
            for w in range(15)
        ]
        for l in (0, 1)
    ]
    dump(out / "suboptimal_record.json", dict(detectors=["1101", "1000"], weight_counts=by_class))

    def row(p, alpha):
        q = p**alpha
        A, C = rep.alpha_limits(groups, alpha)
        return dict(
            p=p,
            q=q,
            alpha=alpha,
            **rep.evaluate(h, p, q),
            **rep.approximations(5, 2, p, q, groups),
            limiting_A=A,
            limiting_C_log=C,
        )

    paths = [row(p, a) for p in (0.01, 0.001, 0.0001) for a in np.round(np.linspace(0.2, 2, 181), 10)]
    paths.extend(row(1e-6, a) for a in np.round(np.linspace(0.2, 1.8, 321), 3))
    table(out / "alpha_sweep.csv", paths)
    table(
        out / "alpha_convergence.csv",
        [row(p, a) for a in (0.4, 0.5, 0.75, 1.0, 1.5) for p in np.logspace(-8, -2, 121)],
    )
    rows = []
    for k in range(29):
        p = 10 ** (-9 + k / 4)
        x = 2 * p * (1 - p)
        weights = [x**j * (1 - x) ** (5 - j) for j in range(6)]
        delta = sum(comb(5, j) * rep.entropy_pairs(weights[j], weights[5 - j]) for j in range(3))
        q = p**0.4
        rows.append(
            dict(
                p=p,
                q=q,
                **rep.evaluate(h, p, q),
                q_discard=float(discarded(5, 2, Fraction(str(p)))),
                delta_discard=delta,
            )
        )
    for row in rows:
        p = row["p"]
        row["q_leading"] = 80 * p**3
        row["delta_keep_leading"] = p**3 * (
            48 * log2(1 / p) + sum(c * (log2(n) + 1 / log(2)) for (r, n), c in groups.items())
        )
        row["delta_discard_leading"] = 80 * p**3 * (log2(1 / p) + 1 / log(2) - 1)
    table(out / "confidence.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("results"))
    out = parser.parse_args().output.resolve()
    if out.exists():
        parser.error(f"choose a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        print("Enumerating code supports and logical classes", flush=True)
        static_codes(stage)
        counts = decoder.decoder_enumerators()
        print("Evaluating repeated checks and distance certificates", flush=True)
        decoder_data(stage, counts)
        finite_rates(stage, counts)
        distances(stage)
        print("Evaluating channel spectra and recovery optimizations", flush=True)
        channel_data(stage)
        sums = [
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}" for f in sorted(stage.iterdir())
        ]
        (stage / "SHA256SUMS").write_text("\n".join(sums) + "\n")
        stage.rename(out)
    print(f"Wrote {len(sums)} data files to {out}")


if __name__ == "__main__":
    main()
