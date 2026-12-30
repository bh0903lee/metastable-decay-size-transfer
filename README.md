# metastable-decay-size-transfer

Code and processed results for the paper

> Byounghwa Lee, *Metastable decay across system sizes: neural simulators and droplet theory in the kinetic Ising
> model*, submitted.

The study predicts the survival function of the magnetization-reversal time of the two-dimensional kinetic Ising model
(checkerboard heat-bath dynamics, all spins up in a negative field) at system sizes L = 96-256 from data at
L = 24-64. Five predictors are built at development conditions: an empirical curve, a single-droplet model, a
nucleation-and-growth (NG) model, a convolutional and an attention-based neural simulator. At seven test conditions
(called holdout conditions in the code) they are compared with selection among them, with refits of the NG nucleation
rate (and delay) to small-system data, with a time-scale factor and with a droplet theory with two fitted constants.
The predictions at the target sizes are scored against reference simulations, and the mean reversal times are
compared with one scaling curve in the crossover size and time of the NG model. The same comparison is made at two further
conditions at T = 1.8 (|h| = 0.08 and 0.07), and further analyses test the assumptions of the NG model.

The version that accompanies the submitted manuscript is the release `v1.1-submission`.

## Quick start: score the predictions again (CPU)

```
sha256sum -c MANIFEST.sha256                       # every file of the release; MANIFEST.sha256 does not list itself
python3.10 -m venv .venv && . .venv/bin/activate && pip install numpy==1.26.4 scipy==1.15.2   # Python 3.10; enough for the first four checks
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B scripts/rescore.py OUT_DIR --jobs 4 --main-only
```

`OUT_DIR` must be a new or empty directory. The command scores the 28 cases of the seven test conditions at the target
sizes (2000 paired resamples per case) with the scoring functions of `research/cand/policy_score.py` and compares the
average losses and the paired differences with their 95% intervals and verdicts (all budgets together and per
budget) with `results/a_final/score_copy/result.json`. It
prints the name of every finished case and ends with

```
groups ['main']: 236 of 236 losses and differences equal to result.json
```

(exit code 0). It took 21 minutes with four processes on a shared workstation. Without `--main-only` all 88 cases are
scored and every group of `result.json` is compared (1205 values); the 28 cases at the small sizes of the test
conditions take much longer than those at the target sizes (86 minutes in all with four processes). `--resume` keeps
the case files of an interrupted run; use it only on an output directory of this script, because it deletes every
`*.part.npz` there and every case file of the expected name that cannot be read. Before scoring, every input is
checked against `MANIFEST.sha256`, and the tables and reference times against the sha256 that `result.json` records
for the files as run (`RELEASE_EDITS.tsv`).

```
CUDA_VISIBLE_DEVICES= python -B scripts/check_additional.py
```

recomputes, in a few seconds, the point losses of the further comparisons (time-scale factor, selection from other
lists, rate grid) from the recorded choices in `results/a_final/checks/`, and compares them and the ranges of the
fitted rates and factors with the stored values. It ends with `165 of 165 comparisons agree (22 lines for information
only)`; the information lines are values without a stored counterpart (intervals of the time-scale factor that the
stored file does not hold, medians of the rate-and-delay refit).

```
CUDA_VISIBLE_DEVICES= python -B scripts/check_scaling.py
```

recomputes, in a few seconds, the scaled mean reversal times of Fig. 4 from the reference means, the velocity of the
fixed NG model and the rates and delays of the rate-and-delay refit, and compares them, their ratios to the scaling
curve and the ranges over the replicates with `results/a_final/scaling/scaling_points.json`. It ends with `89 of 89
comparisons agree`. 

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B scripts/check_further.py
```

recomputes, in about a minute, the point losses of all methods at the two further conditions (Table 2, Table S10,
Section S16) and the ratios of their mean reversal times to the reference from the stored curves and choices and the
reference reversal times, the scaled means of the reference in Fig. 4a, and the shape ratios R of the reference in
Fig. 4b. The intervals and the points of the simulators and of the NG model in Fig. 4 are not recomputed. It ends with
`182 of 182 comparisons agree`.

```
python -m pip install torch==2.9.0
CUDA_VISIBLE_DEVICES= python -B scripts/check_networks.py
```

loads the weights of the six networks, simulates 1024 trajectories with each at one condition and size
(T = 2.0, |h| = 0.12, L = 24), each followed until reversal or the end of the scoring window, and compares the survival functions with the stored predictions of the same networks
(4096 trajectories each). New random numbers are used, so the curves agree within the sampling error only. It took
ten minutes on a shared workstation (CPU) and ends with `6 of 6 networks agree with the stored predictions`. To run the
networks elsewhere, use `load_network` of this script with `reversal` of `research/cand/rollout.py` at the temperatures,
field magnitudes and sizes of the paper.

The scaling curve itself (`results/a_final/scaling/ng_scaling_curve.json`) is made by
`python -B scripts/ng_scaling_curve.py OUT.json`, a simulation of growing discs that needs numpy only.

## What the paper reports and where it is

Losses are averages over the replicates, the four target sizes of a condition, the seven test conditions and the three
data budgets, in this order; `all` is the average and `budgets` the values for N = 256, 1024, 4096. Differences are
`"a - b"` with `value` and `interval95`.

| In the paper | File and key |
|---|---|
| Fig. 1b (reference restricted means at the test conditions, with selection and rate refit) | `result.json` `cells[*].mean_life`, `truth.npz`; selection and rate refit: median over the 64 replicates of the restricted means of the curves that `pred_<tag>.npz` `pick:main\|L<L>` and `R1\|L<L>` (largest data budget, index 2) select from `curves_L<L>` |
| Fig. 3 (restricted means and survival functions) | `tables.json` (fixed curves), `pred_<tag>.npz` (rate refit: the median and range over the 64 replicates are taken from the per-replicate curves `curves_L<L>[R1\|L<L>]` at budget index 2), `truth.npz` (reference); `condition_breakdown.json` `life[tag][L]` holds replicate means per budget for the two conditions with strong size dependence only (`R1` there is the mean over the replicates, not the median) |
| Fig. 5, Table S1 (losses by test condition; ratio of the reference means at L = 96 and 256) | `time_factor_rate_grid.json` and `lists_measures.json`: `condition[tag].loss` (selection from the list of five: `pick:main`); reference restricted means per case: `result.json` `cells[*].mean_life` |
| Fig. 5c, Table S2 (differences from the rate refit by test condition; predictor chosen most often, predictor with the lowest loss) | `result.json`: `groups.main.condition[tag]["pick:main - R1"]`, `["K3 - R1"]`; `lists_measures.json`: `condition[tag].difference["list:five+K2K3 - R1"]` (selection from seven); `result.json` `applied[tag].chosen`; losses as for Table S1 |
| Fig. S1a, Table S3 (average losses, three settings) | `result.json`: `groups.main.loss[k].all` (test conditions, target sizes), `groups.condition_transfer.loss[k].all` (test conditions, small sizes), `groups.size_transfer.loss[k]` (development conditions, target sizes) |
| Fig. S1b, Table S4 (average losses and differences, by data budget) | `result.json`: `groups.main.loss[k].budgets`; `groups.main.difference["pick:main - R1"]`, `["single - R1"]`, `["pick:main - single"]`, `["pick:main - measured"]`, `["3 - R1"]`, `["R2 - R1"]`, `["K3 - R1"]`, `["K2 - R1"]` with `budgets`; without the two conditions with strong size dependence: `condition_breakdown.json` `without_two` |
| Fig. 4, Section S13 (scaled mean reversal times; crossover sizes in Table S8) | `scaling/scaling_points.json`: `points[tag]` (`L`, scaled size `x`, scaled times `ref` and `att`), `Lx`, `td` (median delay of the rate-and-delay refit at N = 4096, not the delay `t3` of the fixed NG model), `left` (share of trajectories with tau >= W, i.e. S(W - 1); `result.json` `left_at_W` is the share with tau > W), smallest and largest ratio to the curve (`ref_big_all`, `ref_small_all`, `ref_big_two`, `att_big_two`, `att_big_five`; with the constants of the fixed NG model `fixed_big_all`, with the median rate of the rate refit `rate_big_all`; single replicates `rep4096`, `rep256`); curve: `scaling/ng_scaling_curve.json`; finite initial radius: `scaling/ng_radius.json` |
| Share of each condition in the difference between selection and the rate refit (Section 4.3: the difference comes almost entirely from the two conditions with strong size dependence); restricted means of the predictors; share of the trajectories reversed by the last recording | `condition_breakdown.json`: `contribution`, `life`, `seen` |
| Fig. 6a, Table S5 (time-scale factor; Section S9) | `time_factor_rate_grid.json`: `loss["scale:k"]`, `loss[k]`; intervals of fitted minus fixed: `checks/time_factor_draws.npz`; fitted factors: `checks/selection_choices.json` `conditions[tag].time_factor_exponent` |
| Fig. 6b, 6c (NG model by condition, refitted rates; Section S5) | `time_factor_rate_grid.json` `condition[tag].loss`, `info[tag].R1_rate_over_frozen`; `checks/rate_and_delay_refit.json`; theory rates from `results/models/theory_v1/fits.json` |
| Fig. 7a, Table S6 (other lists; Section S10) | `lists_measures.json`: `loss["list:..."]`, `difference["list:... - R1"]` for the lists with theory curves; the list of five is not repeated there: its loss is `loss["pick:main"]` and its difference `result.json` `groups.main.difference["pick:main - R1"]`; shares of the choices `info[tag][list].share_of_choices` and choices per replicate `checks/selection_choices.json` `conditions[tag].lists` (both including `list:five`); rows and columns of the list of seven separated: `lists_rows_columns.json` |
| Fig. 7b, Table S7 (rate grid) | `time_factor_rate_grid.json`: `loss["grid:<grid>:<rule>"]`, `difference["grid:... - R1"]`, `info[tag].grid_at_end`; choices: `checks/selection_choices.json` `conditions[tag].rate_grid`; curves: `checks/rate_grid_curves.npz` |
| Table S8 (fixed NG model at the test conditions; constants of Fig. 4) | `tables.json` `conditions[*]` (`I3` = I0, `t3` = delay, `gv` = velocity, `r0`); last four columns: medians over the replicates at N = 4096 (budget index 2) of `checks/rate_and_delay_refit.json` `conditions[tag].rate_and_delay_refit_I` and `rate_and_delay_refit_delay`, and L_x = (gv/I)^(1/3), t_x = L_x/gv (`scaling/scaling_points.json` `Lx`, `td`) |
| Sections S1, S2 (predicted medians, fitted coefficients) | `results/a_policy/frozen/fit_F.json`, `results/models/theory_v1/fits.json` |
| Section S6 (goodness of fit) | `result.json` `applied[tag].fit_statistic` |
| Section S8 (variants of the rule and of the list; one condition left out) | `result.json`: `groups.main.sensitivity`, `groups.main.without_condition` |
| Section S11 (other measures and windows) | `lists_measures.json`: `measures` |
| Time-scale factor that stretches only the time after the delay (Section 4.4); single attention networks (Section S12) | `scaling/time_factor_after_delay.json`: `after[tag]`, `whole[tag]` (average loss of the NG model with the factor after the delay and with the ordinary factor), `lam["whole\|tag"]`, `lam["after\|tag"]` (median fitted factors at N = 4096), `net[tag]` [network][size] (ratio of the mean reversal time of one attention network to that of the reference, sizes 24 to 256), `fall[tag]` (mean at L = 96 over mean at L = 256: reference, attention simulator) |
| Recorded intervals and longer records (Section S12) | `scaling/longer_records.json`: `select["tag\|record\|allocation\|list"]` (`share` of the choices per curve and average `loss`; records `original`, `extended`, `added`; allocation `cost` as in the paper or `equal` numbers of trajectories; list of 5 or 7), `interval["tag\|L"]` (per fixed predictor: mean log likelihood per trajectory with the original recording times (`loglik`) and with six more (`loglik_added`), loss over the window and up to the last recording; `left`: share of the reference trajectories not reversed at the last original recording time t13; `loss_recorded` sums over 0 <= t < t13) |
| Section S12 (further results) | losses per case: `result.json` `cells[*].loss`; `time_factor_rate_grid.json` `condition[tag].loss`. `condition_breakdown.json` `temperature_input` (the standardized first network input, 2/T) is an additional check that is not discussed in the paper |
| Fig. 2 (example configurations) | `further/example_configurations.npz`: `spins_L<L>` [four times, L, L] (+1 up, -1 down; the figure shifts them periodically), `sweep_L<L>`, `reversal_time_L<L>`, `fraction_down` |
| Fig. 1c, Section 4.8, Table 2, Table S10, Section S16 (two further conditions) | `new_conditions/result.json`: `condition[tag].loss[k]`, `.difference["a - b"]`, `scales[tag]` (crossover size and time per model), `reference_ratio_96_256`, `windows["tag_L<L>"][k].mean_ratio` (mean reversal time over the reference), `info[tag].chosen` (counts of the choices, order `1, 2, 3, 4, 5, K2, K3`) |
| Fig. 4 at the two further conditions; last rows of Table S8 | `new_conditions/scaled.json` `rows` (`x`, `ref`, `att`, `R`, `R_NG`, `R_one`; lower panels: (a) `ratio`, reference over the NG model with radius and window, (b) `minus`, (c) `att_curve`; `curve`: reference over the scaling curve); `info_<tag>.json` `rates` |
| Fig. 4a, lower panel | `further/window_and_radius.json` `rows[*].ratio.r0_cut` (reference over the NG model with radius and window; the other keys: without radius, without window) |
| Fig. 4b, Section S13 (shape ratio R) | `further/distribution_shape.json` `rows` (`R` reference, `R_NG`, `R_one`, `minus_NG`); grey curve: `further/shape_curve.json` `points[*].R` |
| Section 4.5, Table S9, Section S14 (one growing droplet) | `further/one_droplet.json`: `all.loss`, `weak.loss`, `condition[tag].loss`, `cell["<tag>_L<L>"].loss`, `.difference` with `one:R1`, `one:R2` (refits), `same:R2` (constants of the NG refit kept), `small[tag].loglik`; other growth velocities: `further/growth_velocity.json` `mean[factor]` |
| Section 4.4 (rate-and-delay refit against the K = 3 theory with a time-scale factor) | `further/refit_and_scaled_theory.json` `all.value`, `all.interval95` (loss of `R2` minus loss of `scale:K3`) |
| Sections 4.2, S15 (droplet counts) | `further/droplet_counts.json` `rows` |
| Numerical checks in Sections S1, S5 and S9 | `further/check_time_grid.json`, `check_random_numbers.json` (`R1`, `R2`: pairs of the loss in the paper and the recomputed loss), `check_factor_grid.json` |

The files give the point estimates and the paired differences in the supplementary tables. The loss bars in Figs. S1,
6a and 7 show intervals for mean losses. Rescoring produces the case resamples for Fig. S1. The additional check reports
intervals for fitted minus fixed losses in Table S5. It does not reproduce the mean-loss bars in Figs. 6a and 7. The
plotting and typesetting scripts are not part of the repository.

### Names in the files

| Name | Meaning |
|---|---|
| `1`, `2`, `3`, `4`, `5` | the five fixed predictors: empirical curve, single-droplet model, NG model, convolutional simulator, attention simulator |
| `4s0` ... `5s2` | the curve of one trained network (training seed 0, 1, 2) of predictor 4 or 5 |
| `K2`, `K3` | the two-constant theory with K = 2 and K = 3 |
| `KJMA` | KJMA step curve, a control that is not used in the paper; it is excluded from selection and the oracle |
| `single` | predictor 5, the predictor with the lowest loss in the development tests (`tables.json` `single`) |
| `pick:main` | selection; `pick:<variant>` the variants of the rule and of the list |
| `mix:main` | the curves of predictors 1-5 averaged with the posterior weights of the selection |
| `scale0:k` | as `scale:k` (same fitted factor), with the curve set to 0 instead of kept flat beyond its last recording time; `scale:pick`, `scale0:pick`: the scaled predictor (1-5) with the largest likelihood |
| `R1:eps_small`, `R1:eps_large` | rate refit with the likelihood floor eps = 1e-4 and 1e-2 instead of 1e-3 |
| `R1`, `R2` | rate refit, rate-and-delay refit |
| `one:R1`, `one:R2` | the same refits of the model with one growing droplet |
| `pick:seven` | selection from the five predictors and the two theory curves |
| `measured` | the measured L = 64 curve |
| `hindsight` | the oracle selection |
| `scale:k`, `grid:<grid>:<rule>`, `list:<list>` | time-scale factor on predictor k; copies of the NG model on a rate grid (rule ML: largest likelihood, EL: selection rule); selection from another list |
| `tag` | a condition, e.g. `T1.6_h0.12` (T = 1.6, h = -0.12) |

Array layout: `truth.npz` holds `<tag>_L<L>` with shape [2, 16384], the reversal times of the 32768 reference
trajectories of a case in two halves (the value W + 1 means not reversed within the window W). `pred_<tag>.npz` holds
`curves_L<L>` [curve, recording time] on the times `tables.json` `conditions[*].cells[L].times`; its first 14 rows are
the curves of `tables.json` in the order `1, 2, 3, 4, 5, KJMA, K2, K3, 4s0, 4s1, 4s2, 5s0, 5s1, 5s2`. `<method>|L<L>`
(for example `pick:main|L96`, `R1|L256`) has shape [3 data budgets, 64 replicates] and gives the row of `curves_L<L>`
that the method produced. `new_conditions/truth.npz` and `new_conditions/pred_<tag>.npz` have the same layouts (without the `.json` records),
`new_conditions/table_<tag>.json` that of one entry of `tables.json` `conditions`. The layouts of `results/a_final/checks/` are described in the `about` field of each JSON
file and below.

## Contents

| Path | Content |
|---|---|
| `scripts/rescore.py`, `scripts/check_additional.py`, `scripts/check_scaling.py`, `scripts/check_further.py`, `scripts/check_networks.py` | the five checks above |
| `scripts/ng_scaling_curve.py` | the scaling curve of the NG model with zero initial radius and no delay (growing discs; no Ising simulation) |
| `research/cand/` | the predictors: empirical curve, single-droplet and NG models (`classical.py`, `nucgrow.cpp`), band and disc observables (`observe.py`, `nucslab.cpp`), the two-constant theory (`theory.py`), the neural simulators (`learned.py`, `pack.py`, `verdict.py`, `component.cpp`, `rollout.py`, `search.py`, `runstore.py`, `predict88.py`), selection, refits and scoring (`policy.py`, `policy_tables.py`, `policy_apply.py`, `policy_score.py`), the stored predictions (`freeze.py`, `freeze_files.py`, `recheck.py`, `loaders.py`); `test_*.py` are their tests |
| `research/a_dev/` | development stage: task generation, analysis of the development runs (natural, band and disc arms), the median regressions and the scoring design, the rate refit, and the further comparisons at the test conditions (`holdout_condition_breakdown.py`, `holdout_time_factor_rate_grid.py`, `holdout_lists_measures.py`, `holdout_lists_rows_columns.py`) |
| `research/further/` | further analyses: `analysis.py` (one growing droplet, shape of the distribution, growth velocity, numerical checks), `gpu_run.py`, `design.json` (simulations of the two further conditions and of the example configurations), `newcond.py`, `new_scaled.py` (predictions and scoring there), `shape_curve.py`, `droplet_count.py` |
| `main/` | Monte Carlo simulation: GPU checkerboard heat-bath kernel (Triton), CPU kernels (C++), the task runner and queue, the condition grid and the checks on the order of the runs, exact L = 4 references |
| `main/verify/` | tests of the kernels and of the runner |
| `results/` | processed results (below) |
| `RELEASE_EDITS.tsv` | files that differ from the versions that were run: sha256 of the original and of the released file, and the change |
| `MANIFEST.sha256` | sha256 of every file except itself |

### Processed results (`results/`)

| File | Content |
|---|---|
| `a_policy/frozen/tables.json` | curves of the five fixed predictors and of the theory for every case, scoring windows, recording times, data budgets, NG constants per condition |
| `a_query/work/pred_<tag>.npz`, `.json` | the curves that selection, the refits and the measured L = 64 curve gave from the small-system data at each test condition, for every data budget and replicate |
| `a_final/score_copy/truth.npz` | reference reversal times at every condition and size (32768 trajectories per case, in two halves) |
| `a_final/score_copy/result.json` | the scoring: losses of every predictor and procedure per condition, size and data budget, paired differences with 95% intervals |
| `a_final/condition_breakdown.json` | share of each condition in the difference between selection and the rate refit, the comparison without the two conditions with strong size dependence, restricted means |
| `a_final/time_factor_rate_grid/time_factor_rate_grid.json` | time-scale factor, rate grid, mixture of the five curves |
| `a_final/lists_measures/lists_measures.json`, `lists_rows_columns.json` | selection from other lists; other measures and windows; rows and columns of the list of seven |
| `a_final/checks/time_factor_draws.npz` | for k in 1-5, K2, K3: `factor_minus_fixed_<k>_draws` [2000 resamples, 3 budgets] and `_point` [3 budgets], the 28-case average of fitted minus fixed; interval = 2.5 and 97.5 percentiles of `draws.mean(axis=1)` |
| `a_final/checks/rate_and_delay_refit.json` | per condition: I0 and delay of the fixed NG model; per budget and replicate the rate of the rate refit and the rate and delay of the rate-and-delay refit |
| `a_final/checks/selection_choices.json` | per condition, budget and replicate: the choice of every list (per target size), the exponent i of the time-scale factor 2^(i/16) of every predictor, the rate-grid choices j (rate I0 2^(j/2)) |
| `a_final/checks/rate_grid_curves.npz` | `<tag>_L<L>` [33 rates, recording time]: the NG copies of the rate grid, `rate_exponent_j` = -16..16 |
| `a_final/scaling/ng_scaling_curve.json` | scaled reversal time of the NG model against the scaled size (`points`: `x`, `mean`, standard error `se`, realizations `n`), and its large-size limit |
| `a_final/scaling/scaling_points.json` | scaled sizes and mean reversal times of the reference and of the attention simulator at every test condition and size, crossover sizes, delays and ratios to the curve |
| `a_final/scaling/ng_radius.json` | NG model with the initial radius of the fixed NG model (`rho` = r0/L_x) at the scaled sizes of L = 96 and 256 of the five conditions with weak size dependence: scaled mean, standard error, and the ratio of the reference to it |
| `a_final/scaling/time_factor_after_delay.json` | time-scale factor applied only after the delay; ratios of the mean reversal times of the single attention networks to the reference |
| `a_final/scaling/longer_records.json` | selection with longer records and with another allocation, redrawn from the reference trajectories of the small sizes at the two conditions with strong size dependence |
| `a_final/new_conditions/` | the two further conditions: `table_<tag>.json` (fixed curves, windows, recording times, NG constants), `pred_<tag>.npz` (curves and the row that each method gives), `info_<tag>.json` (choices, fitted rates and delays per replicate), `truth.npz` (reference reversal times), `result.json` (scoring), `scaled.json` (points of Fig. 4) |
| `a_final/further/` | the further analyses listed in the table above |
| `a_policy/frozen/fit_F.json` | fitted coefficients of the median regression and of the first three predictors |
| `a_policy/frozen/seeds.json` | random-seed labels, the fixed rules and the refit constants |
| `models/theory_v1/fits.json` | constants of the two-constant theory (K = 2 and 3) and the theory inputs per temperature |
| `models/learned_v1/{attention,cnn}/F_*_s{0,1,2}/config.json` | settings of the six final network trainings (two architectures, three seeds) |
| `models/learned_v1/{attention,cnn}/F_*_s{0,1,2}/weights.npz` | the weights used in the paper: the parameters and the two input-normalization buffers of `Model` in `research/cand/learned.py`, float32, one array per name (epoch 60 of 60, the lowest validation loss in all six trainings) |

The files in `results/a_final/checks/` were extracted from the stored results of the further comparisons and from the
fits to the small-system data. With `tables.json` and `truth.npz` they give the point losses of these comparisons and
the intervals of fitted minus fixed losses of the time-scale factor (Table S5). The paired-difference intervals of the
other further comparisons need the per-case resamples and are given in the JSON files only; the mean-loss intervals
drawn as bars in Figs. 6a and 7 are not part of the files.

## What runs from this repository and what is for reference

Runs as released (CPU): `scripts/rescore.py`, `scripts/check_additional.py`, `scripts/check_scaling.py`,
`scripts/check_further.py`, `scripts/check_networks.py` (torch), `scripts/ng_scaling_curve.py`, `research/further/shape_curve.py` (argument: number of
processes; about five million realizations), and the tests

```
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python -B research/cand/test_policy.py unit         # made-up data, no simulation
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TMPDIR=/tmp python -B research/cand/test_policy_score.py   # made-up data; builds nucgrow.cpp and runs small NG-model simulations, no Ising simulation
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TMPDIR=/tmp python -B research/cand/test_freeze.py         # made-up predictions and records in a temporary sandbox (about 8 minutes)
```

`test_policy_score.py` builds and loads `libnucgrow.so` in a temporary directory; on a network file system the removal
of that directory can fail after the checks have passed, so a local `TMPDIR` is recommended.

For reference (they document how the results were produced, but do not run from this repository alone):

- The Monte Carlo runner and kernels (`main/`) need a GPU, the installation-specific values below, and the lock and
  registry files of the original installation. The random stream of a test-condition or target-size run is keyed by
  the sha256 of the registered lock files, so a new installation produces other streams; the original trajectories are
  not reproduced bit for bit. The GPU kernel uses Philox streams, the CPU kernel mt19937_64.
- The predictor scripts (`research/cand/classical.py`, `theory.py`, `observe.py`, `learned.py`, `search.py`,
  `rollout.py`, `predict88.py`, ...) need the development runs and training data, which are not included. Their tests
  `test_classical.py` and `test_freeze_files.py` also read result files of the development stage that are not
  included, and stop there. Some check the code version of the runs they read. Network training on GPUs is not bitwise
  reproducible across card types.
- `research/further/` (except `shape_curve.py`) needs the small-system observations, the fits, the stored network runs or
  the simulation output. `newcond.py` and `gpu_run.py` accept only inputs and scripts with the recorded sha256
  (`design.json` names the script as run). The label in the keys
  of the random streams of `gpu_run.py` is not the one of the runs, so new runs give other trajectories.
- Scripts that record or bind the sha256 of the specification documents of the study (not part of this repository)
  take their paths from environment variables: `SCORING_SPEC_PATH`, `POLICY_SPEC_PATH`, `CANDIDATE_SPEC_PATH` and
  `REFIT_DESIGN_PATH` (`main/alock.py` `DOC_ENV`); `research/cand/freeze_files.py` also takes the script that shared the
  prediction jobs among cards from `WORK_SPLIT_SCRIPT_PATH`. When a variable is not set or does not name a file, these
  scripts stop before writing anything, and the registration of the policy lock is refused.
- Many reference scripts check the sha256 of their inputs and of other code against the values recorded when the
  results were made. These checks are kept, so the scripts accept only the files as run (sha256 in
  `RELEASE_EDITS.tsv`), not the released copies; for example `research/a_dev/holdout_lists_rows_columns.py` accepts the
  released `lists_measures.json` but requires the original scripts and results named in its stamp, and
  `holdout_time_factor_rate_grid.py` likewise. The scripts of the further comparisons (`research/a_dev/holdout_*.py`)
  also need the per-case resamples and the fits to the small-system data; adding those alone does not make them run.

Folder, file and module names of the stored results and code (for example `theory_v1`, `learned_v1`, `refit_v2`,
`d6_design.py`) are kept as they were in the runs, because recorded paths and hashes refer to them.

The runner (`main/runner.py`, `main/plan.py`, `main/lib.py`) admits data at a test condition and at the target sizes
only from one designated copy of the code (`plan.CANONICAL_HOME`), on a designated shared file system and lock node,
and only after the registered lock files. These installation-specific values (`CANONICAL_HOME` in `main/plan.py`,
`POOL_HOME_*`, `LOCK_ADDR`, `SERVER_ADDR` and `LOCAL_LOCKS` in `main/lib.py`, and the assumption that the shared file
system is mounted under `/home/`) are placeholders or the original values and must be set for a new installation.

## Data not included

The full raw simulation output (records and checkpoints), the small-system observations and complete fit
records, the per-case resampling draws and the training data are not included because of their size. They are
available from the author on reasonable request. The reference reversal times and the configurations of Fig. 2 are
included as processed data.

## Environment

- Python 3.10 with numpy 1.26.4, scipy 1.15.2, torch 2.9.0 (CUDA 12.8 build) and triton 3.5.0 (`requirements.txt`,
  or `environment.yml` for conda). The checks (except `check_networks.py`, which needs torch) and the scaling curve need only numpy and scipy.
- A C++ compiler with OpenMP (`g++`; g++ 7.5 and 9.4 were used) for `main/cpu_kernels.cpp`, `research/cand/nucgrow.cpp`,
  `nucslab.cpp` and `component.cpp`, which are compiled on first use.
- The simulations and the network training ran on NVIDIA RTX A5000 GPUs (driver 525 and 535) on Linux
  (glibc 2.27 and 2.31). Fitting, selection and scoring run on the CPU.

## Differences from the code as run

The released files differ from the versions that were run as listed in `RELEASE_EDITS.tsv`; sha256 values recorded
inside the result files are those of the files as run, except the sha256 of `lists_measures.json` in
`lists_rows_columns.json`, which is that of the released file, and the input paths of `condition_breakdown.json`.
Comments and docstrings were shortened and installation-specific values replaced. The program logic differs only as
follows:

- The Monte Carlo runner also served two other kinds of simulation that the paper does not use; their code is
  removed: their conditions, roles, locks, record rules and calibration in `main/plan.py`; task bundles, their branch
  of the CPU path and the binding of calibration runs in `main/runner.py`; their GPU kernel (`gpu_c.py`) and one
  verify script; their modes in `main/cpu_kernels.cpp` and their functions in `main/exact4.py`; their cases in
  `main/verify/`. `main/lib.py` no longer lists the removed kernel among the files of the code hash. `main/plan.py`
  accepts only specifications of the kind used here (`exp="A"`); any other kind raises `ValueError`, and a task given
  as a list is refused. Some error messages are worded differently. The modes of `main/cpu_kernels.cpp` used here are
  unchanged.
- `main/runner.py`: the interpreter of the task subprocesses is `sys.executable` instead of an absolute path; the
  canary runs the natural-path task only; the `rng` text of the output metadata names `gpu_kernel.py` only.
- `main/verify/`: `v_label.py` checks the GPU labelling against a reference labelling (`label_down_reference`) and
  takes one argument, the output directory; the cluster generator it uses is in the file. `v_queue.py` uses
  specifications of the kind used here in place of the removed task bundles; `v_resume.py` and `v_units.py` lose the
  cases of the removed kinds; two output keys of `v_resume.py` were renamed (`foreign_outputs`,
  `recovery_by_load_all`). The GPU tests in `main/verify/` were not run in their released form.
- `research/cand/policy_score.py`: the three groups that leave out one case or one condition are named after it
  (`condition_transfer_without_T1.6_h0.24_L24`, `main_without_T1.6_h0.24`, `condition_transfer_without_T1.6_h0.24`)
  in `results/a_final/score_copy/result.json` too; `test_policy_final.py` checks the new
  names.
- `research/a_dev/holdout_*.py`: file names, output file names, module imports, the stamp keys that name scripts or
  outputs, and the corresponding keys of the three result files follow the names of the comparisons; the small-system
  results are read from `results/a_query`; `holdout_lists_rows_columns.py` checks the sha256 of the released
  `lists_measures.json` (constant `LISTS_MEASURES_SHA`).
- `research/further/`: file names, paths and output names follow the repository; `gpu_run.py` loses a list of excluded
  conditions and the checks of the name of the repository folder and of the parent of the output folder, and the label in
  its random-stream keys is replaced; `analysis.py` omits the hash of the plan from new stamps. The result files are
  unchanged except for their names; the key `ng_master.py` in the stamp of `shape_curve.json` is the original name of
  `scripts/ng_scaling_curve.py`.
- `research/cand/pack.py`, `research/a_dev/stage2_natural.py`, `stage2_clock.py`: the constants that hold the runner
  code hash of the development runs are named after those runs (values unchanged).
  `research/a_dev/disk_definition_analysis.py` was renamed and its recorded criteria, selection rationale and verdict
  text reworded (the selection conditions are the same); the refit procedure text in `freeze_files.py` and
  `seeds.json` no longer cites a document.
- `research/cand/search.py`: the search writes and checks a new scoring label. It rejects choice files with the
  original label. The choice itself and the scoring are unchanged.
- Specification documents: the file names that `main/alock.py` required for the three specification roles of the
  policy lock, and the fixed paths under which `classical.py`, `observe.py`, `theory.py`, `verdict.py`,
  `freeze_files.py` and `research/a_dev/refit.py` read the documents whose sha256 they record, are replaced by the
  environment variables above. The lock check requires a specification role to hold a file of the name given by its
  variable (the original runs used the original names) and refuses when a variable is not set or does not name a file;
  the recorded sha256 is that of the given file. `freeze_files.py` copies the given documents and records the sha256
  of the work-split script given in `WORK_SPLIT_SCRIPT_PATH` instead of a file next to it. The tests `test_freeze.py`,
  `test_freeze_files.py`, `test_classical.py` and `main/verify/v_alock.py` create stand-in documents and set the
  variables.
- Result files: in `tables.json` four input paths were made relative; in `pred_*.json` host names were replaced by
  `nodeN`; the `note` fields of the further comparisons and the key names above were reworded.
- `scripts/`, `results/a_final/checks/` and `results/a_final/scaling/` are new (`scripts/ng_scaling_curve.py` is the script
  that made the scaling curve, with the output file as an argument). The files `ng_radius.json`,
  `time_factor_after_delay.json` and `longer_records.json` were computed from the stored results with scripts that
  read them through the plotting code, which is not part of the repository. The placeholder network addresses in `main/lib.py` and
  `main/verify/v_alock.py` are documentation addresses (192.0.2.0/24).

## Citation

```
Byounghwa Lee, Metastable decay across system sizes: neural simulators and droplet theory in the kinetic Ising
model, submitted.
```

## License

MIT License (`LICENSE`), for the code and the result files.
