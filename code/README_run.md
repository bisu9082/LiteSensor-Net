# Re-Experiment Run Guide — Molecules MS-4274054 R1

**Editor decision:** Major Revision, 9 May 2026
**Re-experiment scope:** 8 reviewer-mandated items (E1–E8)
**Deadline target:** ≤ 2026-06-08

---

## 0. Why this re-experiment

Three latent issues the reviewers correctly identified — fix in code, not text:

1. **R3.16 — chronological data leakage.** Random 70:30 splits inside target batches
   leaked future-to-past, inflating Task A accuracy to ~100%.
   → Fixed by `stratified_chronological_split()` in `modules/data_loader.py`.
2. **R1.4 — comparison unfair.** KD-DM used 20% labeled target while NC/DRCA did not.
   → Fixed by `drca_fair_adapt()` and labeled-fraction ablation (5 / 10 / 20 / 0%).
3. **R3.14 — pruning vs INT8 mis-attribution.** "78% reduction" was mostly INT8
   precision-scaling (~75% by definition); true structural sparsity ~12%.
   → Fixed by `precision_vs_sparsity_breakdown()` in `modules/compression.py`.

The remaining 5 items extend baselines (MobileNet-1D, InceptionTime-1D), expose the
PTQ-vs-QAT gap under drift (R3.13), and re-state edge claims honestly
(SBC-class, not MCU-class — STM32 board not available).

---

## 1. Environment

```bash
cd mdpisensors/data/Step4
pip install -r requirements.txt --break-system-packages
```

RTX 3090 (already available) is fast enough — full 5-seed × 100-epoch run takes
~1.5 h on CUDA. CPU fallback works in ~6 h for the full pass.

---

## 2. Data is already in place

```
mdpisensors/data/raw/gas_drift/Dataset/
  batch1.dat   batch2.dat   ...   batch10.dat   (libsvm format, 13,910 total)
```

UCI Vergara 2012 dataset, pulled directly from the repository.

**Per-batch class distribution** (verified — submitted manuscript did not flag this):

| Batch | n     | NH₃ | C₂H₄ | C₂H₅OH | CH₃CHO | (CH₃)₂CO | C₆H₅CH₃ |
| ----- | ----- | --- | ---- | ------ | ------ | -------- | ------- |
| 1     |   445 |  90 |   98 |     83 |     30 |       70 |      74 |
| 2     | 1,244 | 164 |  334 |    100 |    109 |      532 |  **5**  |
| 3     | 1,586 | 365 |  490 |    216 |    240 |      275 |  **0**  |
| 4     |   161 |  64 |   43 |     12 |     30 |       12 |  **0**  |
| 5     |   197 |  28 |   40 |     20 |     46 |       63 |  **0**  |
| 6     | 2,300 | 514 |  574 |    110 |     29 |      606 |     467 |
| 7     | 3,613 | 649 |  662 |    360 |    744 |      630 |     568 |
| 8     |   294 |  30 |   30 |     40 |     33 |      143 |      18 |
| 9     |   470 |  61 |   55 |    100 |     75 |       78 |     101 |
| 10    | 3,600 | 600 |  600 |    600 |    600 |      600 |     600 |

> **Important:** Batches 2–5 have ≤ 5 toluene samples. `stratified_chronological_split()`
> auto-skips empty classes; report per-batch class-conditional metrics with N/A
> for empty cells (option a) or consolidate Batches 3–5 into a single block (option b).

---

## 3. Run

### Smoke (3 min, CPU)

```bash
python analysis_main.py --smoke --device cpu
```

Runs 2 seeds × 5 epochs and writes:
- `results/raw_results_benchmark.csv` — six-metric across architectures
- `results/raw_results_drift.csv` — Task A per-batch
- `results/experiment_summary.json` — sanity gates + sparsity breakdown

### Full (RTX 3090, ~1.5 h)

```bash
python analysis_main.py --device cuda
```

5 seeds × 100 epochs across 4 architectures, then drift compensation across
Batches 2–10 with NC / KD-DM-{05,10,20} / KD-DM-unsup / DRCA-fair-20.

---

## 4. Outputs feed the revision

After completion, `mdpisensors/data/Step4/results/` contains:

1. `raw_results_benchmark.csv` → revised **Table 3** (six-metric, 5 architectures)
2. `raw_results_drift.csv` → revised **Figure 6** + new **Table 4** (drift)
3. `experiment_summary.json` → Cohen's d, Wilcoxon p, sparsity breakdown for Abstract / Sec 2.5 / Sec 3.4

Step 5 (LaTeX revision) splices these numbers into the placeholder fields in
`mdpisensors/response/Response_to_Reviewers_v0_20260510.docx` and rewrites
the body in `mdpisensors/latex/`.

---

## 5. Re-experiment checklist (8 items)

| # | Description | Module | Reviewer | Status |
|---|-------------|--------|----------|--------|
| E1 | Chronological forward-chaining | `data_loader.stratified_chronological_split` | R1.9, R3.16 | implemented |
| E2 | DRCA-fair receives same 20% labeled | `kd_dm.drca_fair_adapt` | R1.4 | implemented |
| E3 | Labeled-fraction ablation 5/10/20% | orchestrator loop | R1.4 | implemented |
| E4 | LOO ablation on PTQ / Pruning / KD-DM | TODO in `analysis_main.py` | R2.2 | extend before run |
| E5 | Sparsity breakdown | `compression.precision_vs_sparsity_breakdown` | R3.14 | implemented |
| E6 | MobileNet-1D | `models.MobileNet1D` | R2.2 | implemented |
| E7 | InceptionTime-1D | `models.InceptionTime1D` | R3.18 | implemented |
| E8 | PTQ vs QAT under drift | TODO — switch quantization mode | R3.13 | extend before run |
| (E10) | Wörner 2025 cross-platform | TODO — second loader | R3.8 | optional |

E9 (STM32 measurement) is **dropped** — board not available; manuscript wording
will be downgraded to "edge-board-scale (Cortex-A class)" throughout.

---

## 6. Sanity gates (must pass before reporting)

1. **Monotonicity:** under NC, accuracy across Batches 2–10 trends ↓ (or ≤). If ↑, suspect leak.
2. **Baseline plausibility:** NC ≥ 1/6 (random ≈ 16.7%) on every batch. Below = corruption.
3. **Cross-condition:** |KD-DM-20 − DRCA-fair-20| < 0.30. Larger = silent feature-extractor bug.

If any gate fails, halt and inspect — do not push numbers downstream.

---

## 7. After re-experiment → next steps

- Step 5: LaTeX revision in `mdpisensors/latex/` (Molecules MDPI template, mdpi.cls)
- Step 6: Figure regeneration in `mdpisensors/figure/Step6/` (Fig 4 dropped, Fig 6 unified, new Contribution Table 1)
- Step 7: Citation re-validation
- Step 8: PRM scoring + marked / cleaned manuscript split for resubmission

— 2026-05-10
