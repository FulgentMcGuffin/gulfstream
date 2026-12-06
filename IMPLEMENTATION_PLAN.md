# Implementation plan

Comparison basis: there is no `specs/` folder. Requirements come from the technical manual `Gulfstream-Manual.pdf` (Chapter 18, "Behaviour notes and known gaps", items 1–26) checked against the code at HEAD `87eda9d`. Items marked *measured* were reproduced by running this repo's own functions on simulated data. The numbers quoted are the acceptance bar a fix must move, not targets to hit exactly.

Ground rules for every item below:
- Default behaviour may change only where the item says so. Otherwise add an opt-in setting whose default reproduces today's output, and record the setting in `README.md` and the relevant config model in `common/config.py`.
- Every new config field needs a `FieldSpec` in `gui/spec.py`, or `tests/gui/test_spec_coverage.py` fails.
- Tests must be fast and deterministic (fixed seeds, small `n`). Anything that spawns a subprocess or takes more than a few seconds gets `@pytest.mark.slow`.
- Keep polars at the boundaries, pydantic for config, and `StrEnum` options in `common/options.py`.

## Prioritised checklist

## 1. Statistical validity of the breakpoint tests

- [x] Block permutation null for autocorrelated data (manual §8.6, item 20, *measured*)
  - [x] Add `test.permutation` with `scheme: iid | block` (default `iid`) and `block_length: int | "auto"` to `TestConfig` and `test_param_combos` (`PermutationScheme` / `PermutationConfig` in `common/options.py` and `common/config.py`; `FieldSpec`s `test.permutation.scheme` and `test.permutation.block_length`; `_permutation_setting` copied by `test_param_combos`; `tests/detection/test_permutation_config.py` 9 passed; gate `uv run pytest -x -q -m "not slow"` 123 passed)
  - [x] Implement a circular block permutation in `stat_tests._permutation_test`: cut the pooled `[left; right]` rows into consecutive blocks of length `L`, shuffle whole blocks, and split at `n_left`. With `"auto"`, set `L = ceil(1 / (1 - rho))`, clipped to `[1, n/4]`, where `rho` is the lag-1 autocorrelation of the first pooled column (`_circular_block_permute`, `_auto_block_length`, `_lag1_autocorr`, `_resolve_block_length`; `scheme`/`block_length` kwargs, default `iid` leaves callers unchanged; `tests/detection/test_block_permutation.py` 4 passed; gate `uv run pytest -x -q -m "not slow"` 127 passed)
  - [x] Thread the scheme through `test_breakpoint` to every permutation-based test (`mmd_*`, `energy_distance`, `multivariate_cusum`) (`_permutation_setting` read in `test_breakpoint` and passed as `scheme` / `block_length` through `run_mmd_test`, `run_energy_distance_test`, `run_multivariate_cusum_test`; Hotelling T² and KS-PCA unchanged; `tests/detection/test_breakpoint_permutation.py` 12 passed; gate `uv run pytest -x -q -m "not slow"` 139 passed)
  - [x] Test: on AR(1) series with no break (n = 2·(40 + lag) + 2, window 40, 150 seeds), the default `iid` MMD rejection rate at rho = 0.8 is above 0.30 (today about 0.46), and `scheme: block, block_length: auto` brings it to at most 0.12. At rho = 0 both schemes stay at or below 0.10 (`tests/detection/test_block_permutation_size.py`, seeds 0–149, lag 5, n=92, midpoint, `mmd_no_ts`; iid rho=0.8 89/150=0.593, block auto 15/150=0.100, rho=0 both schemes 5/150=0.033. `ceil(1/(1-rho))` left the rho=0.8 block rate at 29/150=0.193, so `_auto_block_length` now uses the AR(1) integrated autocorrelation time `ceil((1+rho)/(1-rho))`, still clipped to `[1, n/4]`. Size test passed in 46s with the unit tests; gate `uv run pytest -x -q -m "not slow"` 139 passed, 5 deselected)
  - [x] Test: with `scheme: iid` the p-values are bit-identical to today's for a fixed input (regression guard) (`tests/detection/test_iid_permutation_regression.py` `test_iid_scheme_pvalues_match_historical_row_shuffle`: seed 0, n=80, `f0 += 0.3` from row 40, windows of 20 at index 40; historical in-place `Generator(0)` shuffle; null-ge counts mmd_no_ts/mmd_ts 6/50 p=7/51, mmd_perm 7/100 p=8/101, mmd_unbiased 6/50, mmd_linear 6/50, energy 7/50 p=8/51, cusum 0/50 p=1/51; omitted permutation and default runner kwargs match; 7 passed; gate `uv run pytest -x -q -m "not slow"` 146 passed, 5 deselected)

- [x] Permutation count must allow the configured α (manual §8.3, item 2)
  - [x] Add `test.n_permutations` (default `None` = today's 50, or 100 for `mmd_perm`). When `None`, raise the count to `max(default, ceil(2 / alpha) - 1)` so that `1 / (N + 1) < alpha` (`TestConfig.n_permutations`; `test_param_combos` copies it; `_resolve_n_permutations` / `_historical_n_permutations` / `_configured_n_permutations` in `detection/stat_tests.py` feed `test_breakpoint` for `mmd_*`, `energy_distance`, and `multivariate_cusum`; FieldSpec `test.n_permutations`; README permutation section; at α = 0.05 the count stays 50 or 100, at α = 0.01 unset `mmd_no_ts` uses 199 because `ceil(2/0.01)-1 = 199` and `1/200 = 0.005 < 0.01`; explicit counts are not raised; gate `uv run pytest -x -q -m "not slow"` 146 passed, 5 deselected)
  - [x] Log a warning when an explicit `n_permutations` makes `1 / (N + 1) >= alpha` (`_warn_explicit_permutation_floor` in `detection/stat_tests.py`, called from `_resolve_n_permutations` when the count is set; logged once per `(choice, N, alpha)` for permutation tests; explicit count is not raised; Hotelling T² and KS-PCA stay silent; README permutation section; `tests/detection/test_n_permutations.py` 6 passed; gate `uv run pytest -x -q -m "not slow"` 152 passed, 5 deselected)
  - [x] Test: with `significance_level = 0.01` and a strong 2σ mean shift (40 v 40), `mmd_no_ts` accepts (today it can never accept, because the p-value floor is 0.0196) (`tests/detection/test_n_permutations.py` `test_mmd_no_ts_accepts_two_sigma_shift_at_alpha_0_01`: seed 0, n=80, `f0 += 2` from row 40, window 40, omitted `n_permutations` resolves to 199; stat 0.746, p=0.005=1/200 so the null never beat the observed; body 0.26s; gate `uv run pytest -x -q -m "not slow"` 153 passed, 5 deselected, 96s)
  - [x] Test: with α = 0.05 and no explicit count, the p-values equal today's for a fixed seed (`tests/detection/test_n_permutations.py` `test_alpha_0_05_unset_count_pvalues_match_historical`: seed 0, n=80, `f0 += 0.3` from row 40, window 20 at index 40, omitted `n_permutations`, α=0.05; `_resolve_n_permutations` stays 50, or 100 for `mmd_perm`; p-values mmd_no_ts/mmd_ts 7/51, mmd_perm 8/101, mmd_unbiased/mmd_linear 7/51, energy 8/51, cusum 1/51; file 14 passed in 13.49s; gate `uv run pytest -x -q -m "not slow"` 160 passed, 5 deselected, 93s)

- [x] Robustness perturbations must not include an unattainable α (item 2)
  - [x] In `metrics/robustness.py` and `metrics/uncertainty.py`, drop any `significance_level` perturbation value below `1 / (N + 1)` for the configured test and permutation count, and log it once (`omit_unattainable_significance_levels` in `metrics/robustness.py`, called from `evaluate_robustness` and `metrics/uncertainty.py` `_collect_robustness_samples`; drops when `1/(N+1) >= alpha` for any configured permutation test, using the explicit count or the raised unset count; logged once per `(alpha, blocking choices)`; input mapping not mutated; Hotelling T² and KS-PCA unchanged; `tests/metrics/test_unattainable_significance.py` 7 passed in 13.20s; gate `uv run pytest -x -q -m "not slow"` 167 passed, 5 deselected, 101s)
  - [x] Test: with a permutation test, 50 permutations and the default perturbations, the persistence of a clear break is 1.0 (today it is capped at 8/9 because the α = 0.01 run returns no breaks) (`tests/metrics/test_unattainable_significance.py` `test_clear_break_persistence_is_one_with_fifty_permutations`: seed 0, n=120, `f0 += 2` from row 60, `mmd_no_ts`, explicit `n_permutations=50`, depth-1 baseline, raw dimred and raw feature map, default perturbations with no custom dict so α=0.01 is dropped; baseline bkpts `[60]`, persistence `{60: 1.0}`; probe baseline 0.15s and 8 runs 0.77s; pytest 12.84s; gate `uv run pytest -x -q -m "not slow"` 168 passed, 5 deselected, 94s)

- [x] Selection-bias control across candidates (manual §8.6, item 21, *measured*)
  - [x] Add `test.multiple_testing: none | bh` (default `none`). With `bh`, collect `(candidate, p)` for every tested candidate inside `find_and_test_bkpts` and apply `metrics.evaluation.fdr_control_breakpoints` at `significance_level` before the final `valid` list is returned. Candidates removed by BH move to `invalid_bkpts` (`MultipleTesting` in `common/options.py`; `TestConfig.multiple_testing`; FieldSpec `test.multiple_testing`; `_multiple_testing_mode` copied by `test_param_combos`; `_apply_bh` in `detection/algorithm.py` filters `valid` and appends BH rejects to `invalid_bkpts`; `tests/detection/test_multiple_testing.py` 9 passed; gate `uv run pytest -x -q -m "not slow"` 177 passed, 5 deselected, 94s)
  - [x] Test: on 40 pure-noise 600×4 series (seeds 1000–1039, `default_core.yaml`, depth 2), the share of runs with at least one break is reported (today 0.125). With `bh` it is no higher than with `none`, and a single clear 2σ break is still found (`tests/detection/test_multiple_testing_size.py` `test_bh_null_share_is_no_higher_and_clear_break_remains`, marked slow: none 5/40=0.125, bh 2/40=0.050, seed 1000 all-column `+= 2` from row 300 kept at 300 under bh; a depth-2 family of 3 made the rank-1 line `0.05/3` sit under the 50-permutation floor `1/51`, so `_raise_unset_permutations_for_bh` / `_bh_family_cap` in `detection/stat_tests.py` raise an unset count to `max(default, ceil(M / alpha) - 1)` — depth 2, one split, α=0.05 → 59 — and `find_and_test_bkpts` calls it; explicit counts and `none` stay put; `tests/detection/test_multiple_testing.py` `test_bh_depth2_unset_count_meets_rank1_floor`, `test_bh_leaves_an_explicit_permutation_count`, `test_none_does_not_rewrite_the_permutation_count`; size test 25.41s with the unit file; gate `uv run pytest -x -q -m "not slow"` 180 passed, 6 deselected, 100s)
  - [x] Note in the README that BH does not remove the bias from testing the search's own best split. Sample splitting is a possible follow-up item (add it if BH proves insufficient) (`README.md` multiple-testing section: BH still tests the search-chosen split on the same rows and only filters the returned list; sample splitting not implemented. Not added as a plan item: `tests/detection/test_multiple_testing_size.py` met its bar, none 5/40 = 0.125 and bh 2/40 = 0.050. `AGENTS.md` operational note)

- [x] Small test-level corrections
  - [x] `ks_pca`: Bonferroni-correct the reported p-value (`min(1, k * min_p)` over `k` components). Test: under the null (40 v 40, 3-D, 300 seeds) the rejection rate at 5 % is at most 0.07 (`_ks_pca_test_arrays` returns `min(1, k * min_p)`; statistic stays the max KS statistic; `tests/detection/test_ks_pca_bonferroni.py` `test_reported_p_value_is_bonferroni_across_components`; size test `test_null_rejection_rate_is_at_most_0_07` marked slow: seeds 0–299, i.i.d. N(0,1), 40 v 40, 3-D, α=0.05, uncorrected 20/300=0.0667, Bonferroni 10/300=0.0333, 13.22s; README KS row; gate `uv run pytest -x -q -m "not slow"` 181 passed, 7 deselected, 101s)
  - [x] `mmd_ts`: either test on `mapped_df_diffs` (the first-difference map already built in `kernel_map._get_diffs_if_needed`) or stop building it. Pick the former. Pass the diff segment into `test_breakpoint` for `mmd_ts` only. Test: on a random walk whose increments change variance at the midpoint, `mmd_ts` rejects while `mmd_no_ts` result is unchanged from today (`test_breakpoint` uses `mapped_df_diff` only when `choice` is `mmd_ts`; `find_and_test_bkpts` slices `mapped_df_diffs[0]` on `[start, end)` and passes it for that choice; `tests/detection/test_mmd_ts_diffs.py` seed 0, n=80, increment scale ×3 from row 40, window 40, 50 permutations: `mmd_no_ts` stat 1.1799603008894999 p=1/51 accept, `mmd_ts` stat 0.3372798263021187 p=1/51 accept; README MMD row; `tests/detection/test_mmd_ts_diffs.py` 2 passed; gate `uv run pytest -x -q -m "not slow"` 183 passed, 7 deselected, 99s)
  - [x] Keep `mmd_no_ts` and `mmd_perm` outputs identical to today (regression test on a fixed input) (`tests/detection/test_mmd_level_regression.py` `test_level_outputs_match_historical_and_ignore_diff_frame`, `test_find_and_test_keeps_the_level_statistic`: seed 0, n=80, `f0 += 0.3` from row 40, window 20 at index 40; both choices statistic 0.0826395089853662; `mmd_no_ts` p 7/51 accept False; `mmd_perm` p 8/101 accept False; a zero `mapped_df_diff` leaves `test_breakpoint` unchanged and `find_and_test_bkpts` records the same level statistic; file 4 passed in 13.29s; gate `uv run pytest -x -q -m "not slow"` 187 passed, 7 deselected, 101s)

## 2. Candidate search does what the config says

- [x] Honour `search_method` inside the recursion (manual §7.2, item 1)
  - [x] In `detection/algorithm.candidate_breakpoints`, stop routing `pelt`, `wbs`, `bocpd` and `mosum` to `rpt.Dynp` when `n_bkps == 1`. Run the named method and keep its strongest candidate (largest cost reduction for PELT and WBS, highest run-length-0 posterior for BOCPD, largest statistic for MOSUM) (`_strongest_cost_reduction` ranks PELT's penalty set, and a multi-index WBS result, by ruptures cost; WBS `n_bkps=1` already returns its max CUSUM gain; `bayesian_online_changepoint_detection(..., strongest_only=True)` keeps the highest run-length-0 posterior among threshold crossings; MOSUM still returns its largest statistic. Seed 1, n=180, rows 60:120 `+= 3`, l2, min_size 10: pelt 120, wbs 121, bocpd 24, mosum 121; Dynp on that series is 120. Seed 0, n=120, `f0 += 2` from row 60 still gives PELT 60, matching Dynp. `config/graph1/graph1_mosum_search.yaml` comment no longer says n_bkps=1 falls back to Dynp. Gate `uv run pytest -x -q -m "not slow"` 187 passed, 7 deselected, 97s)
  - [x] Keep the current Dynp behaviour reachable as `search_method: dynp` and make it the documented default in `default_core.yaml` so existing default results do not change. Change `pelt` in the shipped configs to `dynp` where the intent was the old behaviour (`SearchMethod.DYNP` in `common/options.py`; `AlgoConfig.search_method`, `late_algo_param_combos`, `find_and_test_bkpts`, and `candidate_breakpoints` default to it; `candidate_breakpoints` calls `rpt.Dynp(model, params, min_size, jump=5).fit_predict(..., n_bkps=n_bkps)`; `workflow/defaults.py` and `config/graph1/default_core.yaml` plus the twelve Graph 1 configs whose `search_method` was `pelt` now say `dynp`; `wbs`/`bocpd`/`mosum`/`kcp` configs and `graph1_ruptures_dimred.yaml` `ruptures_algorithm: [pelt]` unchanged; GUI label, spec help, run-plan fallback, and README search table; `tests/detection/test_search.py` `test_candidate_breakpoints_dynp_matches_ruptures_dynp` seed 1, n=180, rows 60:120 `+= 3`, l2, min_size 10 returns `[120]`; `tests/gui/test_editing.py` default is `["dynp"]`; gate `uv run pytest -x -q -m "not slow"` 188 passed, 7 deselected, 96s)
  - [x] Set `recursive_n_bkps` in `config/graph1/graph1_wbs_search.yaml` and `graph1_bocpd_search.yaml` (match the MOSUM/KCP configs: `[5]`) (`graph1_wbs_search.yaml` and `graph1_bocpd_search.yaml` `algo.recursive_n_bkps: [5]`; WBS caps CUSUM peaks at 5; BOCPD leaves `strongest_only` off so every threshold crossing is returned, then subsampled at 40; gate `uv run pytest -x -q -m "not slow"` 188 passed, 7 deselected, 96s)
  - [x] Test: on one fixed signal with two breaks, `pelt`, `wbs`, `bocpd` and `mosum` called through `candidate_breakpoints(..., n_bkps=1)` return at least two different candidate locations (today all four return the identical Dynp split) (`tests/detection/test_search.py` `test_one_break_named_searches_disagree_on_a_two_break_signal`: seed 1, n=180, rows 60:120 `+= 3`, l2, min_size 10, `n_bkps=1`; pelt `[120]`, wbs `[60]`, bocpd `[24]`, mosum `[121]`; four locations, call 1.12s; gate `uv run pytest -x -q -m "not slow"` 189 passed, 7 deselected, 100s)
  - [x] Test: `search_method: dynp` reproduces today's `pelt` output exactly (`tests/detection/test_search.py` `test_dynp_recursion_matches_historical_one_break_pelt`; `_historical_one_break_pelt` is the pre-fix one-break `pelt` path, `rpt.Dynp(..., min_size, jump=5).fit_predict(..., n_bkps=1)`; seed 0, n=120, `f0 += 2` from row 60, `f1` from the same generator, l2, depth 2, Hotelling T², window 20; `find_and_test_bkpts` with `search_method: dynp` matches that path: bkpts `[60]`, invalid `[40, 110]`, hierarchy `{60: 1, 40: 2, 110: 2}`, stats 31.693532779253292 / 1.3394782487964729e-05, 3.571978536703196 / 0.18975083302659201, 5.769828693687758 / 0.07970651959131077; labels 60 zeros then 60 ones; test 12.21s; gate `uv run pytest -x -q -m "not slow"` 190 passed, 7 deselected, 97s)

- [x] Search-cost bandwidth on the right scale (item 19)
  - [x] In `kernel_ruptures_generator` / `_resolve_ruptures_gamma`, compute the ruptures RBF γ on the mapped segment the search runs on, not on the reduced frame. When the feature map is not `raw`, default the cost kernel to `linear` (ℓ2 on φ) unless the user set `ruptures_kernel_params` explicitly (`_resolve_ruptures_gamma`, `_implicit_ruptures_kernel`, `_ruptures_kernel_spec` in `detection/algorithm.py`; `find_and_test_bkpts` resolves γ on the mapped slice before `candidate_breakpoints`; `pipelines/graph1.py` and `pipelines/hamilton/segmentation.py` pass the first mapped frame into `kernel_ruptures_generator`. Omitted `ruptures_kernel_params` is `kernel: linear` when the feature map is not `raw`; `raw` and an unset method stay `kernel: rbf`. An explicit spec is kept. Shipped Graph 1 configs still set RBF. README search section)
  - [x] Test: for an RFF-mapped signal, the γ passed to ruptures equals the median heuristic on that mapped signal (`tests/detection/test_ruptures_gamma.py` `test_rff_gamma_passed_to_ruptures_matches_mapped_median`: seed 0, n=40, 2 columns, RFF `n_components=8`, `random_state=0`, `gamma=0.5`; mapped median γ 0.5169510472215822, level-frame median γ 0.1966963210641992; `find_and_test_bkpts` depth 1 passes the mapped γ into `candidate_breakpoints`. `test_omitted_kernel_on_rff_defaults_to_linear`, `test_explicit_rbf_is_kept_and_raw_omission_stays_rbf`; file 3 passed. Gate `uv run pytest -x -q` 200 passed in 210s; `uv run mypy src` Success, 131 files, with the 44 modules that already had errors under `ignore_errors` so the command can spawn)

## 3. Reproducibility

- [x] Seed the kernel feature maps (manual §6.5, item 17)
  - [x] Pass `random_state` into `map_data` / `_rff_data` / `_nystroem_data`. Take it from `algo.random_state` (first value). Use the unused `SEEDS` list for mappings `i > 0` (`SEEDS[i % len(SEEDS)] + algo.random_state`), or delete `SEEDS` (`map_data` keyword `random_state`; `_base_random_state` / `_mapping_random_state` in `features/kernel_map.py`; `feature_map_generator` and `classical_feature_map_generator` pass the first `algo.random_state`; mapping 0 uses that seed, mapping `i > 0` uses `SEEDS[i % 5] + base` with `SEEDS = [41, 42, 100, 200, 500]`; empty or omitted stays `None`; `tests/features/test_kernel_map_seed.py` 4 passed; gate `uv run pytest -x -q` 204 passed in 208s; `uv run mypy src` Success, 131 files)
  - [x] Make sure the workflow seed broadcast (`workflow/bundle.py`) reaches it (`resolved_stage_config` already writes `Workflow.seed` into an empty `algo.random_state` when `reproducible` is true; `materialize` writes that into `config_graph1.yaml`, and `feature_map_generator` reads it via `_base_random_state`. `tests/workflow/test_bundle.py` `test_broadcast_seed_seeds_the_kernel_feature_map`: seed 11, n=24, RFF `n_components=4`, `gamma=0.5`; maps after `np.random.seed(1)` and `np.random.seed(99)` match `map_data(..., random_state=11)`; test 12.94s; gate `uv run pytest -x -q` 205 passed in 209.21s; `uv run mypy src` Success, 131 files)
  - [x] Test: two `run_single_segmentation` calls on the same non-synthetic frame, with `np.random` deliberately re-seeded differently in between, return identical breakpoints and identical mapped arrays (`tests/features/test_kernel_map_seed.py` `test_run_single_segmentation_ignores_global_rng_reseed`: fixed frame from `default_rng(0)`, n=40, raw dimred, RFF `num_features=4`, `gamma=0.5`, `algo.random_state=[11]`, depth 1, dynp, Hotelling T², window 10; `np.random.seed(1)` then `np.random.seed(99)`; both return bkpts `[10]` and one mapped frame of shape (40, 5) summing to 37.464748604967895; test 12.20s; gate `uv run pytest -x -q` 206 passed in 205.18s; `uv run mypy src` Success, 131 files)

- [x] Seed the Gaussian HMM and fit several starts (manual §11.3, item 23, *measured*)
  - [x] In `detectors/hmm.py` and `dimred/model_based/hmm.py`, pass `random_state` and add `hmm_n_init` (default 1, to preserve today's single fit). Fit `n_init` models with seeds `random_state + i` and keep the highest `score()` (`fit_best_gaussian_hmm` / `_hmm_start_seed` in `detectors/hmm.py`, used by `gaussian_hmm_predict_regimes` and by `_hmm_dimred`; generators yield `hmm_n_init` and `random_state`; empty `AlgoConfig.hmm_n_init` is one start; FieldSpec `algo.hmm_n_init`; README HMM section. `tests/detectors/test_hmm_n_init.py` 9 passed in 19.6s: seeds 10 and 11 keep 11; omitted seed with 3 restarts uses 0, 1, 2; `hmm_n_init` 1 with no seed matches a direct `GaussianHMM` after `np.random.seed(0)` on n=80, `f0` mean 0 then 2 at row 40, `hmm_n_iter` 25; gate `uv run pytest -x -q` 215 passed in 212s; `uv run mypy src` Success, 131 files)
  - [x] Test: on the A→B→A→C fixture from manual Figure 11.1 (seed 41, σ 0.8, 700 rows), `hmm_n_init: 5` returns exactly 3 breaks for 10 different base seeds (today 4 of 12 unseeded starts give 311–549 breaks) (`tests/detectors/test_hmm_n_init.py` `_figure_11_1_frame` / `test_five_restarts_find_three_breaks_on_figure_11_1`, marked slow: `default_rng(41)`, σ 0.8, breaks at 200/350/500, equilateral means of side 1.6 — a side of 0.8 leaves the best likelihood with 5 breaks, so five restarts cannot return 3; side 1.6 matches the manual k-means flicker, 314 breaks vs 312. Bases 0–9, `regimes` 3, `hmm_n_init` 5 each return bkpts `[199, 349, 499]` (manual good fit 199, 347, 500). Probe 13.12s; test 25.48s. Gate `uv run pytest -x -q` 216 passed in 227.27s; `uv run mypy src` Success, 131 files)

- [ ] `num_mappings > 1` is currently ignored (item 18)
  - [x] In `find_and_test_bkpts`, use all `mapped_dfs`: average the search cost across mappings by concatenating them column-wise for the search, and test on the first mapping (document this). Or remove `num_mappings` from the config and the grid. Pick one and record it in the README (`_search_and_test_frames` in `detection/algorithm.py` concatenates every mapping for the ruptures search and the bandwidth heuristic; the two-sample test, including `mmd_ts` on `mapped_df_diffs[0]`, stays on mapping 0; one mapping is that frame. README search section; FieldSpec help `algo.num_mappings`. Probe: 3 RFF maps, 4 components, seeds 11–13, n=40, search width 12, test width 4. Gate `uv run pytest -x -q` 216 passed in 218.14s; `uv run mypy src` Success, 131 files)
  - [ ] Test: with `num_mappings: [3]`, the search signal width is `3 * num_features`, or the field is rejected by `coerce_params`

## 4. Classical detectors

- [ ] Sticky HDP-HMM must not crash at its default truncation (manual §11.5, item 22, *measured*)
  - [ ] Wrap the fit in `sticky_hdp_hmm_predict_regimes`. On a non-positive-definite covariance error, raise `min_covar` tenfold and retry, then halve `hdp_max_states` and retry, down to 2 states. Record retries in the result params
  - [ ] Hold the transition matrix fixed at the sticky prior during EM when a new flag `hdp_fix_transitions: true` is set (default false keeps today's behaviour)
  - [ ] Test: on the Figure 11.1 fixture, 10 seeds with `hdp_max_states=8` all return a result (today 7 of 10 raise)

- [ ] `ms_var` cannot see dynamics (manual §11.8, item 24, *measured*)
  - [ ] Replace the diagonal stacked-lag HMM with a Markov-switching VAR(1) likelihood on the reduced PCs: emission `y_t | y_{t-1}, s_t ~ N(c_s + A_s y_{t-1}, Σ_s)`, fitted by EM with a Hamilton filter and Kim smoother. Keep the current implementation reachable as `ms_var_method: stacked_hmm`
  - [ ] Test: on the oscillation→drift series (rotation ρ 0.95/θ 0.35 → ρ 0.97/θ 0.04, break at 300, 600 rows, seed 6), at least 80 % of days are labelled on the correct side of the break (today 52 %)

- [ ] Volatility thresholds must not assume equal regime sizes (manual §11.6, item 25, *measured*)
  - [ ] Add `vol_labeling: quantile | hmm` (default `quantile`) to `garch` and `stochastic_vol`. With `hmm`, fit a `K`-state Gaussian HMM on `log σ̂_t` and use its Viterbi path before dwell smoothing
  - [ ] Test: on the calm→stressed→calm fixture (900 rows, vol ×3 on days 300–599, seed 43), `vol_labeling: hmm` returns breaks within 20 days of 300 and 600 and no others (today's `quantile` output: 24, 46, 255, 291, 309, 671, 709, 723)

- [ ] Keep recurring-state identity from hard-label detectors (item 10)
  - [ ] Carry the detector's own state labels through `convert_results` / `algo_results_to_segment` into a new optional `SegmentResults.state_labels`, and leave `labels` as contiguous run ids
  - [ ] Test: the HMM on the Figure 11.1 fixture gives both A periods the same `state_labels` value

## 5. Dimensionality reduction and kernel maps

- [ ] DMD breakpoints must map back to original rows (manual §5.5, item 3)
  - [ ] In `time_index.convert_results`, when `algo.dimred == "dmd"`, map every breakpoint with `convert_dimred_index_to_original_index` before clamping and building labels
  - [ ] Test: a VAR(1) whose dynamics change at row 300 (600 rows, `dmd_rolling_window` 40, `dmd_stride` 4) yields a final break within 25 rows of 300 (today the break index is in window units, roughly `(300 − 20) / 4 ≈ 70`)

- [ ] Nelson–Siegel λ units (manual §5.6, item 5)
  - [ ] Change the default `ns_lambda` to 0.7308 (per year) in `_nelson_siegel_dimred` and `config/graph1/graph1_nelson_siegel_dimred.yaml`. Document that maturities are parsed in years and that 0.0609 is the per-month Diebold–Li value
  - [ ] Test: on a simulated 10-tenor curve whose slope steps at day 600 (manual Figure 5.6 setup), the default λ fit gives `corr(β0, β1)` above −0.9 (with 0.0609 it is −0.993), and the curvature loading peaks between 1.5 and 4 years

- [ ] ESS window must see the data (manual §9.1, item 4)
  - [ ] In `hyperparams._select_hyperparameters`, pass `df` (the PCA frame if available, else the dimred frame) into `select_window`
  - [ ] Test: with `window: {method: ess, ess_fraction: 0.25, min_window: 10, max_window: 200}` on an AR(1) with rho 0.5 and n 1000, the selected window is 42 ± 3 (today it is always 40)

## 6. Post-processing, uncertainty, evaluation

- [ ] Post-processing options that silently pass through (item 9)
  - [ ] Implement `include_last_regime: false` (drop the last breakpoint if the final regime is shorter than `min_regime_length`), or remove the field
  - [ ] Either implement `entropy` and `neighbor_comparison`, or reject them in `coerce_params` with a clear message. Pick rejection unless a spec exists
  - [ ] Test: a config with an unsupported post-processing method fails validation; `include_last_regime: false` drops a 10-row final regime with `min_regime_length: 20`

- [ ] Block bootstrap that preserves positions (manual §14.4, item 6)
  - [ ] In `metrics/uncertainty._block_bootstrap`, add `bootstrap_scheme: circular | within_regime` (default `within_regime`; this changes `bkpt_ci` output and is intended). `within_regime` resamples blocks only inside each baseline regime and keeps the regimes in order
  - [ ] Test: on a series with one clear break at 300, every bootstrap replicate under `within_regime` has its break within ±10 of 300, and the resulting 90 % band has width at most 20

- [ ] Covering metric (manual §14.5, item 7)
  - [ ] Change `covering_metric` to intersection over union, `|S ∩ S'| / |S ∪ S'|`. Keep the old one as `containment_metric` for anyone relying on it
  - [ ] Test: true breaks `[100, 200]`, prediction `[]`, n 300 → covering < 1 (today 1.0). Prediction equal to truth → 1.0

- [ ] Regime z-score mixture covariance (item 14)
  - [ ] Add the between-regime term `Σ_j w_j (μ_j − μ̄)(μ_j − μ̄)ᵀ` in `mixture_z_vectors`
  - [ ] Test: for two regimes with identical covariance and means ±2, the mixture covariance's first diagonal entry is 1 + 4 (not 1)

- [ ] LASSO breakpoint candidates (item 13)
  - [ ] In `bkpt_selection.lasso_breakpoint_candidates`, order candidates by the step at which they first enter the LARS path, drop the all-ones column (index `n − 1`), and then take the first `k_max`
  - [ ] Test: on a 200-point step signal with two steps at 60 and 140, the first two candidates are within ±3 of 60 and 140

- [ ] `bkpt_selection` reaches only the classical backend (README known gap)
  - [ ] Thread `algo.regimes` into the kernel_ruptures path as an upper bound on accepted breaks (`regimes − 1`): stop the recursion once that many breaks are accepted, taking candidates in order of p-value then statistic
  - [ ] Test: with `bkpt_selection.enabled` learning 2 regimes, a kernel_ruptures run on a 4-break series returns at most 1 break

## 7. Graph 2

- [ ] Seed breakpoints keep their statistics (item 26)
  - [ ] Let `seed_regimes_from_results` add optional `Stat` / `P Value` columns, and let `regimes_df_to_bkpts` read them into `bkpt_stats`. Fall back to `DEFAULT_STATS` only when absent
  - [ ] Test: `refine_regimes(df, cfg, seed=graph1_result)` returns the seed break with its Graph 1 p-value (manual §12.2 example: break 400, p 0.0196)

- [ ] Noise-relative threshold default (manual §12.5, item 26)
  - [ ] Add `retrain.threshold_mode: absolute | relative` (default `absolute` keeps today's behaviour). With `relative`, compare `max S` against `threshold × median(S)`. Ship `config/graph2/full_graph2.yaml` with `relative` and 1.25, and keep a commented absolute example
  - [ ] Test: on the manual §12.2 fixture (20 features, hidden shift in f0–f1 on days 200–399, seed 5), `relative, 1.25` performs exactly one iteration and returns `[200, 400]`. On pure noise it performs zero iterations

- [ ] `mmd_split` estimator default (item 26)
  - [ ] Default `retrain.score.mmd_estimator` to `biased`
  - [ ] Test: on the manual Figure 12.2 regime, `mmd_split` with the default ranks the mean-step and volatility-change features above the i.i.d. feature

- [ ] Hierarchy levels of breaks found in a slice (manual §12.6)
  - [ ] In `trees.attach_retrain_tree`, store `parent_level + local_level` instead of the local level, where `parent_level` is the larger level of the slice's two bounding breaks (0 at the series ends)
  - [ ] Test: refining inside a regime bounded by a level-1 break records the new break as level 2

## 8. API and documentation

- [ ] `detect_regimes` result and the grid (item 15)
  - [ ] Return the grid-enriched result (with `regime_zscores` / `forecast` when enabled) when the grid has exactly one combination, so `detect_regimes` and `refine_regimes` carry the same opt-in fields
  - [ ] Test: with `zscore.enabled`, `detect_regimes` on a single-combination config returns a result whose `regime_zscores` is set

- [ ] Documentation drift (item 16)
  - [ ] Replace the root `CLAUDE.md` template placeholders with this project's name, one-line description, non-negotiables, and the commands listed in `AGENTS.md`
  - [ ] Update `.mex/context/architecture.md`: `bkpt_selection`, `regime_zscores` and `forecast` are wired into both graphs (not "standalone")
  - [ ] README: state that the default `pelt` recursion was a single-split Dynp until the search fix, document every new config field added above, and add a "Statistical caveats" section (autocorrelation, selection bias, permutation floor) pointing to the manual

- [ ] Transition matrices are similarity heuristics (manual §15.5)
  - [ ] Rename the gallery titles to "Distance-similarity matrix" and "Tree leaf-mass matrix", and add an empirical transition matrix computed from `state_labels` (from section 4) when a classical backend is used
  - [ ] Test: for the Figure 11.1 HMM labels, the empirical matrix rows sum to 1 and the A→B entry is non-zero
