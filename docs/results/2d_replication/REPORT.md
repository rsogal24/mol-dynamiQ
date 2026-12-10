# Three-model 2D evaluation: significance analysis

The average of the three independently trained checkpoints exceeds all five baselines on both evaluation sets after Holm correction across ten comparisons. This is evidence of transfer within the tested 2D landscape distributions, including the held-out curved-channel family.

## Design and interpretation

Training seeds: 42, 20042, and 40042. Each evaluation set contains 20 landscapes, with 20 matched simulation seeds per landscape and 100,000 simulation steps per campaign. Checkpoints were selected using validation only. Models were evaluated separately; the reported average is not an ensemble policy.

For each landscape, average the 20 campaigns and then the three models. Compare that average with the baseline on the same landscape using a two-sided paired t-test (20 differences, df=19). These primary tests condition on the three trained checkpoints; the 60 model-landscape combinations and 1,200 DQN campaigns are not independent observations. This retrospective analysis follows earlier inspection of aggregate results and is exploratory, not a preregistered confirmation.

## Primary comparisons

Intervals below are pointwise 95% t intervals; p-values use Holm correction jointly over both sets and all five baselines. Gains are additional unique cells on the 64-cell grid.

| Set | Baseline | DQN mean | Baseline mean | Gain [95% CI] | Adjusted p |
|---|---|---:|---:|---:|---:|
| test | continuous | 29.22 | 18.75 | +10.47 [7.95, 12.99] | 3.85e-07 |
| test | random_restart | 29.22 | 24.67 | +4.55 [3.37, 5.73] | 7.6e-07 |
| test | least_visited | 29.22 | 25.96 | +3.25 [2.43, 4.08] | 6.66e-07 |
| test | inverse_count | 29.22 | 26.57 | +2.65 [1.89, 3.42] | 2.16e-06 |
| test | frontier | 29.22 | 27.09 | +2.13 [1.36, 2.90] | 2.97e-05 |
| holdout | continuous | 27.05 | 19.20 | +7.86 [6.68, 9.04] | 1.99e-10 |
| holdout | random_restart | 27.05 | 24.71 | +2.35 [1.77, 2.93] | 4.98e-07 |
| holdout | least_visited | 27.05 | 25.23 | +1.82 [1.40, 2.24] | 2.08e-07 |
| holdout | inverse_count | 27.05 | 25.43 | +1.63 [1.18, 2.07] | 1.18e-06 |
| holdout | frontier | 27.05 | 25.78 | +1.27 [0.76, 1.79] | 5.62e-05 |

## Sensitivity and diagnostics

Exact landscape-level sign-flip tests agree for all ten comparisons after their own Holm correction. Exact enumeration does not remove the assumption of symmetric differences under the null. The holdout comparison with random restart is visibly right-skewed (skewness 1.76; two IQR-flagged observations); all observations were retained.

A crossed bootstrap (50,000 draws) resamples training-model IDs jointly across landscapes and resamples landscapes within each fixed family. All methods remain paired. All ten pointwise intervals and Bonferroni-adjusted bootstrap intervals exclude zero. This captures observed model and landscape variation, but only three models weakly characterize training variability; campaign means are treated as fixed within each landscape.

| Set | Gain over frontier | Crossed-bootstrap 95% interval | Landscape wins / ties / losses |
|---|---:|---:|---:|
| test | +2.13 | [1.34, 2.91] | 17 / 0 / 3 |
| holdout | +1.27 | [0.79, 1.78] | 16 / 2 / 2 |

All 30 individual-model comparisons also pass Holm correction over those 30 tests (largest adjusted p=0.000335). A separate model-level t-test sensitivity analysis (three benchmark averages, df=2) passes Holm correction for all ten comparisons. Its normality assumption is essentially uncheckable with three models. Removing any one landscape leaves every average gain positive.

The ordinary test set fixes equal weights for four families (five instances each). Its pooled t analysis assumes approximate independence across landscapes; the stratified bootstrap preserves the family balance. Parameter-spacing constraints in dataset generation mean the landscapes are not strictly IID. These results establish neither universal landscape performance nor 3D/MD transfer. Training and inference cost comparisons are outside this analysis.

## Audit and reproducibility

This is a versionable summary snapshot of the local completed analysis. The `runs/` directory, original statistical helper scripts and trained checkpoints are not included in this snapshot. The command below requires those local artifacts; it is not a standalone fresh-clone reproduction command.

All expected campaign rows were present and matched by landscape and simulation seed. Dataset parameters, simulation settings and selected-checkpoint hashes were verified. The original holdout baseline simulator hash differs from the later simulator only by a `# type: ignore` comment: removing that comment reproduces the exact original hash, and the parsed Python ASTs are identical.

Run from the project root:

```sh
dyn-rl/bin/python runs/mixed_replication/seeds42_20042_kv3yjuvf/statistics/analyze.py
```

The script reuses the earlier saved statistical helpers; preserve those files and the input run directories. `plan.json` records analysis choices. `provenance.json` records source/input hashes and Python/NumPy versions. `comparisons.csv` contains all test statistics, effect sizes, adjusted p-values and simultaneous intervals. `per_model.csv` and `landscape_gains.csv` retain individual results.

![Paired gains and crossed-bootstrap intervals](gain_intervals.png)

Diagnostic plots: [test](test_diagnostics.png), [holdout](holdout_diagnostics.png).

## Smallest useful 3D next step

Freeze these 2D results. First verify a 3D simulator with U(x,y,z)=U_2D(x,y)+k_z*z^2 and gradient (dU/dx, dU/dy, 2*k_z*z). This separable extension tests the implementation; a coupled 3D landscape is needed for a substantive exploration experiment.

Generalize the existing position, grid/archive and observation helpers to a dimension argument. At eight bins per axis, 3D has 512 actions and (3+2)*512+1=2,561 observation features. The current 257-input/64-output checkpoint cannot operate unchanged: training a resized model is a new 3D learning experiment, not demonstrated zero-shot transfer. Start with fresh initialization as the reference; any weight-transfer scheme needs its own comparison.

Benchmark the same five heuristics on the chosen 3D grid with matched budgets before training. Keep grid resolution explicit: 4^3 retains 64 actions but is coarser per axis than 8^3. Compare methods within a shared 3D setup, not raw cell counts between dimensions. Freeze new training/validation/test instances before model selection. No 3D code or runs were created in this analysis.
