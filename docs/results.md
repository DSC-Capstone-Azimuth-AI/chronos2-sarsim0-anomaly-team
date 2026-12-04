# Results

Experiments log. Regenerate the raw table with `uv run sfm results`; metrics are defined in [evaluation.md](evaluation.md#metrics). Runs are also on [W&B](https://wandb.ai/chewycrunch-ucsd/sarsim-fm).

Context length 512 for every model. Runs are named by the [naming convention](naming.md); the
early runs predate it, so their `outputs/` folders keep the old names listed there.

**Every row is on the same evaluation sets.** Sim columns use the standard held-out sets
(`sim_iid` `a038c2af…`, `sim_ood_season` `0df7f2b1…`; see
[evaluation.md](evaluation.md#standard-sim-copies-copy-dont-regenerate)), and all runs record the
same M4 dataset hashes. The early Chronos-2 rows and seasonal naive were re-scored on the standard
sim sets in `outputs/sim-rescore/` and reproduce their original sim scores to the 4th decimal; the
pretrained PatchTST-FM row and the two `*-1k-b8` rows had been scored on a locally regenerated
copy and show their standard-set scores here.

**Where runs were trained.** Rows with a 3070 Ti, CPU or MPS train time were trained locally.
Rows with a 4090 or A10 train time were trained on NRP on 2026-11-12/13; their `summary.json` and
`run-config.json` were copied from `/data/outputs/<run>/` with `scripts/nrp-transfer.sh`. Seed 42
unless the name says otherwise.

| Model | Series seen | Train time | sim_iid MASE | sim_iid SQL | sim_ood_season MASE | sim_ood_season SQL | M4 Q MASE | M4 Q Cov 98 | M4 M sMAPE % | M4 M MASE | M4 M Cov 98 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baselines** | | | | | | | | | | | |
| Seasonal naive | — | — | 1.1901 | 1.1901 | 1.1375 | 1.1375 | 1.6022 | 0.004 | 15.99 | 1.2597 | 0.014 |
| `amazon/chronos-2` (pretrained, zero-shot) | — | — | 0.6343 | 0.5255 | 0.6234 | 0.5102 | 1.2008 | 0.981 | 13.11 | 0.9221 | 0.973 |
| `patchtst_fm` (IBM PatchTST-FM r2, pretrained, zero-shot; Apple MPS, bf16) | — | — | 0.6229 | 0.5165 | 0.6190 | 0.5055 | 1.2223 | 0.950 | 13.88 | 0.9756 | 0.956 |
| **Chronos-2 fine-tunes** | | | | | | | | | | | |
| `chronos2-ft-1k-b8` (1k steps × batch 8, lr 1e-5) | 8k | 24.7 min (CPU) | 0.6333 | 0.5244 | 0.6163 | 0.5034 | 1.2571 | 0.978 | 13.08 | 0.9174 | 0.960 |
| `chronos2-ft-500` (`chronos2-ft-5k` cut to 500 steps × 256, lr 1e-5) | 128k | 11.0 min (3070 Ti) | 0.6248 | 0.5176 | 0.6105 | 0.4987 | — | — | **12.75** | **0.9038** | 0.973 |
| `chronos2-ft-500-seed7` (same recipe, seed 7) | 128k | 18.6 min (4090) | 0.6225 | 0.5156 | 0.6107 | 0.4981 | **1.1976** | 0.980 | 13.09 | 0.9226 | 0.973 |
| `chronos2-ft-500-seed13` (same recipe, seed 13) | 128k | 17.4 min (4090) | 0.6234 | 0.5157 | 0.6099 | 0.4978 | 1.2013 | 0.975 | 13.00 | 0.9198 | 0.971 |
| `chronos2-ft-5k` (full config: 5k steps × 256, lr 1e-5) | 1.28M | 1.83 h (3070 Ti) | 0.6176 | 0.5114 | 0.6054 | 0.4937 | — | — | 12.89 | 0.9242 | 0.965 |
| **PatchTST-FM r2 fine-tunes** | | | | | | | | | | | |
| `patchtst-fm-ft-1k-b8` (1k steps × 4 × grad_accum 2, lr 1e-5) | 8k | 42.9 min (MPS) | 0.6200 | 0.5132 | 0.6138 | 0.5011 | 1.2298 | 0.950 | 13.55 | 0.9466 | 0.957 |
| `patchtst-fm-ft-500` (500 steps × 16 × grad_accum 16, lr 1e-5) | 128k | 48.5 min (4090) | 0.6167 | 0.5109 | 0.6091 | 0.4971 | 1.1994 | 0.959 | 13.26 | 0.9260 | 0.962 |
| `patchtst-fm-ft-1k` (1k steps × 16 × grad_accum 16, lr 1e-5) | 256k | 1.44 h (4090) | 0.6163 | 0.5097 | 0.6067 | 0.4952 | 1.2089 | 0.959 | 13.22 | 0.9250 | 0.966 |
| `patchtst-fm-ft-5k` (5k steps × 16 × grad_accum 16, lr 1e-5) | 1.28M | 7.16 h (A10) | **0.6114** | **0.5060** | **0.6021** | **0.4915** | 1.2040 | 0.957 | 13.30 | 0.9313 | 0.965 |
| **From scratch (random init, SarSim0 only)** | | | | | | | | | | | |
| `chronos2-scratch-20k` (20k steps × 64 × grad_accum 4, lr 1e-4 cosine) | 5.12M | 7.21 h (3070 Ti) | 0.7024 | 0.5795 | 0.8300 | 0.6726 | — | — | 16.63 | 1.3712 | 0.867 |
| `patchtst-fm-scratch-20k` (20k steps × 16 × grad_accum 16, lr 1e-4 cosine) | 5.12M | 29.25 h (A10) | 0.6655 | 0.5505 | 0.7638 | 0.6220 | 1.5868 | 0.798 | 14.81 | 1.0198 | 0.850 |

M4 Q is M4 Quarterly, the validation set; M4 M is M4 Monthly, the test set. "—" means the run was
not scored on M4 Quarterly. Bold marks the best value in each error column.

Commands:
`sfm train configs/train/chronos2-ft-5k.yaml --set train.max_steps=500 --set name=chronos2-ft-500`,
`sfm train configs/train/chronos2-ft-5k.yaml`,
`sfm train configs/train/chronos2-scratch-20k.yaml`,
`sfm train configs/train/patchtst-fm-ft-cpu.yaml`;
NRP runs through `scripts/nrp-run.sh`. Zero-shot M4 Quarterly on Apple MPS:
`sfm eval --model patchtst_fm --device mps` and
`sfm eval --model seasonal_naive --model chronos2:amazon/chronos-2 --device mps --datasets m4_quarterly`.

## Findings

- The pretrained Chronos-2 M4 numbers reproduce the original pipeline exactly (sMAPE 0.1311438,
  MASE 0.9220801).
- **The `chronos2-ft-500` M4 gain does not replicate.** The seed-42 run lowered M4 Monthly MASE by
  2.0% vs. pretrained Chronos-2 (paired per-series bootstrap: ΔMASE −0.018, 95% CI
  [−0.020, −0.017]; also −0.010 on sim_iid [−0.017, −0.003] and −0.013 on sim_ood_season
  [−0.019, −0.008]). Seeds 7 and 13 of the same recipe give 0.9226 and 0.9198, level with
  pretrained (0.9221). Across the three seeds M4 Monthly MASE spans 0.904–0.923 (mean 0.915), so
  run-to-run variation is about as large as the reported gain. Treat "a short SarSim0 fine-tune
  improves M4 by 2%" as one lucky seed until more seeds or a fixed protocol (checkpoint chosen on
  M4 Quarterly) confirm it. Calibration is unaffected (M4 Monthly 98% coverage 0.971–0.973).
- **More simulated training improves sim scores but not M4, for both models.** `chronos2-ft-5k`
  beats pretrained Chronos-2 on both sim sets (ΔMASE −0.017 iid, −0.018 OOD) but not on M4 (ΔMASE
  +0.002, CI [−0.000, +0.004]), and its M4 98% coverage dropped to 0.965. Its training loss was
  flat after ~500 steps (2.82 → 2.80 averaged over 500-step windows). Likewise
  `patchtst-fm-ft-5k` is the best model on both sim sets, but 1k and 5k steps are no better than
  500 on M4 (Monthly 0.925 and 0.931 vs. 0.926; Quarterly 1.209 and 1.204 vs. 1.199). The extra
  steps move the models toward SarSim0-specific patterns: a sim-to-real gap or forgetting effect.
- **Zero-shot PatchTST-FM r2 ([patchtst-fm.md](patchtst-fm.md)) beats zero-shot Chronos-2 on
  simulated data but trails it on M4.** Sim MASE 0.623 vs. 0.634 (iid) and 0.619 vs. 0.623 (OOD);
  M4 Monthly MASE 0.976 vs. 0.922 (+5.8%; sMAPE 13.88 vs. 13.11) and M4 Quarterly 1.222 vs. 1.201.
  Its intervals are slightly narrow on M4 (98% coverage 0.950–0.956). It is ~10× slower to evaluate
  than Chronos-2. Run on Apple MPS, where IBM's code uses bf16; on 64 M4 Quarterly series this
  moved the aggregate quantile loss by 0.1% vs. CPU. Not yet checked: whether its pretraining data
  includes M4.
- **At batch 256, PatchTST-FM fine-tunes close most of the gap to Chronos-2.** `patchtst-fm-ft-500`
  lowers M4 Monthly MASE by 5.1% vs. zero-shot PatchTST-FM (0.926 vs. 0.976) and M4 Quarterly by
  1.9% (1.199 vs. 1.222), where it is level with zero-shot Chronos-2 (1.201). It still trails
  zero-shot Chronos-2 on M4 Monthly (+0.4%). PatchTST-FM fine-tunes also widen intervals toward
  nominal (M4 Monthly 98% coverage 0.956 → 0.962–0.966).
- **The small batch-8 fine-tunes are pipeline checks, not improvements.**
  - `patchtst-fm-ft-1k-b8` (8k series, matched to `chronos2-ft-1k-b8`) improved M4 Monthly
    (paired ΔMASE vs. zero-shot PatchTST-FM −0.029, CI [−0.030, −0.028]) but hurt M4 Quarterly
    (+0.007, CI [+0.005, +0.010]; 45% of series improved), so on the validation set it does not
    beat zero-shot. Training loss was flat and noisy (2.52 → 2.49); evaluation took 1.7 h on MPS.
  - `chronos2-ft-1k-b8` barely trained (loss 2.93 → 2.90) and narrowed M4 Monthly intervals
    (98% coverage 0.973 → 0.960). It is also clearly worse on M4 Quarterly (MASE 1.257 vs. 1.201
    for pretrained), even though its M4 Monthly MASE is slightly lower.
- **From-scratch runs beat seasonal naive on simulated data but are undertrained.** Both trail
  every pretrained-init model on the sim sets and degrade more on unseen seasonal periods
  (sim_ood_season MASE 0.83 and 0.76 vs. 0.70 and 0.67 iid). `chronos2-scratch-20k` is worse than
  seasonal naive on M4 Monthly (MASE 1.371 vs. 1.260); `patchtst-fm-scratch-20k` beats it (1.020)
  but trails every pretrained model. Both have intervals far too narrow (M4 Monthly 98% coverage
  0.867 and 0.850). `chronos2-scratch-20k`'s training loss was still falling at the end
  (4.10 → 3.11 averaged over 2,000-step windows, vs. ~2.80 for the fine-tunes): it saw 5.12M
  series, while the Chronos-2 paper trains 250k–500k steps at batch 1,024–4,096 (App. E).

## Caveats

- Paired bootstrap CIs exist only for the locally trained runs. The NRP runs' per-series
  `eval/*.parquet` files were not copied, so their deltas above are point estimates.
- Apart from the three `chronos2-ft-500` seeds, every configuration was trained once; the CIs
  cover eval-set sampling, not run-to-run noise.
- `chronos2-ft-500` used the 200-step warmup sized for 5,000 steps, so 40% of its run was warmup.
  Only the last checkpoint was kept (`save_total_limit: 1`), so we cannot see where between step
  500 and 5,000 M4 performance peaked.

## Next

- Keep every checkpoint (or evaluate during training) to find where real-data performance peaks.
  Choose that step on **M4 Quarterly or another non-M4-Monthly set**; picking checkpoints by
  M4 Monthly would make it no longer a zero-shot test.
- Run more seeds before claiming any fine-tune beats pretrained Chronos-2 on M4.
- Also worth trying: a lower fine-tuning learning rate, and a much longer from-scratch run (or a
  larger effective batch), since `chronos2-scratch-20k`'s loss had not plateaued.
