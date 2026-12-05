# Response theory of quantum memory

Run the calculations for the paper and its supplement from this directory with [uv](https://docs.astral.sh/uv/).

```sh
uv run --python 3.11.14 reproduce.py
(cd results && sha256sum -c ../SHA256SUMS)
```

The script writes to a new `results/` directory. To keep a previous run, pass `--output PATH`. One run takes about 10 seconds on the reference Linux machine after dependency installation. It uses a CPU. Every probability comes from enumeration, a channel spectrum, an analytic formula or a numerical optimization.

| Paper | Files in `results/` | What to read |
| --- | --- | --- |
| III, S2–S3 | `examples.csv`, `kernels.csv`, `damping_sweep.csv`, `recovery.json`, `certificate_*.npz` | Phase flips, classical and quantum flags, and four-qubit amplitude damping. The angle sweep reports lower and upper estimates of optimal Bell failure divided by the squared damping probability. The nine separate conic solves also retain the objective and primal and dual matrices. |
| I, IV, S4 | `surface_patterns.csv`, `code_curves.csv`, `code_coefficients.csv`, `bicycle.json` | All 512 phase-flip patterns on nine qubits, the finite-noise losses on the two patches, and the leading coefficients for the code families. Empty regular-coefficient fields denote terms not evaluated. |
| V, S5 | `d*_T*.npz`, `equal_rate.csv`, `alpha_*.csv`, `precision.json`, `accuracy_windows.csv`, `drawn_records.json` | Eight integer histograms. Entry `hist[s,l,u,v]` counts histories with detector record `s`, logical class `l`, `u` data faults and `v` report faults. The CSVs evaluate the same counts at equal and unequal rates. Each accuracy window ends at the last consecutive sampled point inside tolerance. |
| V, S6 | `confidence.csv`, `minimum_distances.csv`, `distance_certificates.csv` | The loss with and without intermediate reports. The distance test compares rational probabilities with the target at every smaller odd length. At nine rounds the bracket at distance 13 straddles the target. |
| S7 | `failure_counts.json`, `decoder_curves.csv`, `suboptimal_record.json` | Failure counts by total fault weight for the specified two-round decoder through distance 21, its polynomial at 601 rates for each plotted size, and the two weight distributions in the worked example. |

In these files, `q_opt` is the optimal Bell failure probability, `q_dec` is the failure probability of the specified decoder, and `delta` is the coherent-information loss in bits. For the repetition code, `p` and `q` are the independent data and intermediate-report error probabilities. The terminal syndrome is exact.

**Bicycle-code inputs.** `bicycle-supports.json` stores the two cyclic check polynomials and 51 translation-orbit representatives across the five codes. Site `side*l*m + row*m + col` lies on one of two periodic blocks. The representatives are X-type logical supports. Inverting both coordinates and swapping blocks gives the equivalent phase-error problem. The script tests the representatives against the checks and stabilizer span, expands their orbits, joins complementary halves, and counts the logical classes at each ambiguous syndrome. Table S1 assumes the stated distances and completeness of the support lists, including the 336 weight-18 supports at 288 qubits. The check polynomials come from Table 3 of [Bravyi et al.](https://arxiv.org/abs/2308.07915).

**Numerical checks.** The script tests the histograms against binomial marginals and independently enumerated small chains. At rational rates it evaluates Bell loss with integer counts and checks the entropy at 70 and 90 decimal digits. For amplitude damping, the factor iteration normalizes the recovery map using its polar factor. It checks trace preservation and agrees with separate Clarabel optimizations at the nine common points. These are floating-point feasibility checks. Integer counts have no sampling uncertainty.

The supplied `SHA256SUMS` covers portable, exact reference outputs. Each run also writes its own `results/SHA256SUMS` for all generated files. The final digits of floating-point results and solver iteration counts can depend on numerical libraries.
