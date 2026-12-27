# DEA - Dynamic Expert Activation

## Key idea

Dynamic Expert Activation (DEA) selects a variable number of MoE experts per token and per layer based on the router prediction values, instead of always activating the model's fixed `n_expert_used` (top-k) experts.

For each token and MoE layer:

1. Compute the normal router scores and sort the top-`n_expert_used` candidate experts descending by router value (`w[0] >= w[1] >= ... >= w[n_expert_used - 1]`).
2. Accumulate candidates in order until the cumulative weight reaches the layer's threshold `T[il]`.
3. Always keep at least `--min-exps` experts (default `3`, clamped to `[1, n_expert_used]`) for safety.

### Example

In layer 5 with `n_expert_used = 8` and threshold `T[5] = 0.40`:

- Top-1 expert weight: `0.12` (cumulative `0.12`)
- Top-2 expert weight: `0.11` (cumulative `0.23`)
- Top-3 expert weight: `0.10` (cumulative `0.33`)
- Top-4 expert weight: `0.07` (cumulative `0.40 >= 0.40`)

DEA activates only these **4 experts** for that token in layer 5, skipping the remaining 4.

## Staging

### Proof

- default layer thresholds
- minimum active experts at 40% of nominal by default (example: 3 of 8)
- maximum stays at nominal
- evaluate if renormalization of selected subset or smaller residual impact is better
- use as experimental testbed to evaluate layer thresholds

### expert overshoot and layer skip

- allow less than 40% experts for low impact layers (for the current token) including skipping a layer
- allow to use more experts than nominal if threshold is not reached (example 120%: 10 of 8)

### MUC eviction criteria

- update eviction criteria to include weight
- keep current replacement algorithm

### MUC Cache-aware expert substitution

- implement expert substitution

---

## Configuration

| Option | Default | Meaning |
|---|---|---|
| `--dea` | off | Enable Dynamic Expert Activation on MoE layers |
| `--min-exps <N>` | `3` | Minimum number of experts activated per token and layer (clamped to `[1, n_expert_used]`) |
| `T[il]` (initial threshold) | TBD (e.g. `0.40`) | Initial cumulative-weight threshold per layer before learning adapts it |

Open choice: evaluate whether `T[il]` should compare against raw router probabilities (`probs` before top-k renormalization) or post-top-k normalized `weights`, and whether the kept subset `w[0..k-1]` should be renormalized to match the full `norm_w` sum.

---

## Per-layer threshold learning

Different MoE layers have different router sharpness and sensitivity to dropped experts. `T[il]` starts as an initial guess and is learned over time per layer:

- **Observation phase (calibration / online stats):** track per-layer cumulative weight curves, chosen `k` distribution, and (optionally) MoE output error between the truncated set `k` and the full `n_expert_used` set.
- **Adaptation options to compare:**
  1. **Output-error target (preferred for quality):** during calibration, pick the smallest `T[il]` per layer whose relative L2 / cosine error against the full top-k MoE output stays below a target tolerance.
  2. **Budget target (preferred for predictable speed):** adjust `T[il]` with a slow EMA so the layer's rolling average active expert count stays near a target `k_target` (respecting `--min-exps`).
- **Safety floor:** never drop below `--min-exps`, and cap at `n_expert_used`.

---

## Integration notes (`llama.cpp`)

In `src/llama-graph.cpp` (`build_moe_ffn`), `selected_experts` and `weights` are computed around lines 2637-2696 (`ggml_argsort_top_k`, `ggml_get_rows`, optional `SOFTMAX_WEIGHT`, `norm_w`, and `w_scale`).

Two execution strategies for skipping unselected slots:

1. **Sentinel / masked skip (simplest first prototype):** keep the `[n_expert_used, n_tokens]` graph tensor shapes unchanged (avoiding dynamic shapes and graph rebuilds) and mark dropped slots so `mul_mat_id` / custom MoE ops skip reading those experts' weights.
2. **Compacted `k` dispatch (`n_tokens == 1`):** pack only the `k` selected experts when running single-token decode so memory reads and compute scale directly with `k / n_expert_used`.

### Normalization and fewer-than-nominal experts

In `src/llama-graph.cpp:2659-2690`, `build_moe_ffn` applies gating, normalization, and scaling in this order:

1. Optional `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT` (`ggml_soft_max` over `n_expert_used` slots).
2. Optional `norm_w` (`weights = weights / max(sum(weights), eps)`, where `eps` is `1e-20f` for DEEPSEEK41, `hparams.expert_weights_norm_eps`, or `6.103515625e-5` F16 clamp).
3. Optional `w_scale` (`weights = weights * w_scale` when `w_scale != 0.0f && w_scale != 1.0f`).

When fewer than `n_expert_used` experts are kept (`k < n_expert_used`):

- **Do not zero dropped slots before `SOFTMAX_WEIGHT`:** `exp(0) = 1.0`, which would give dropped experts large weight. Apply DEA *after* `SOFTMAX_WEIGHT` (or mask dropped logits to `-INFINITY` before softmax).
- **When `norm_w` is enabled:** decide between:
  - **Renormalize kept `k` experts (`sum(w[0..k-1]) == 1.0`):** zero dropped weights, recompute `weights_sum` over the kept `k`, divide with the same `eps` clamp, then apply `w_scale`. Preserves total MoE branch magnitude relative to the residual stream.
  - **Keep original weights (no renormalization):** if `T[5] = 0.40`, the active sum is only `0.40`, which shrinks the MoE output relative to the residual stream. Compare both in perplexity/KL sweeps.
- **When `norm_w` is disabled:** models without `norm_w` use raw/absolute gating confidence (for example sigmoid or full-softmax probabilities). Do not blindly renormalize over `k`, since that would artificially amplify the kept experts; simply drop the tail experts (after `w_scale` is unaffected).
- **Sentinel safety:** `selected_experts` feeds `ggml_get_rows`, `ggml_add_id(down_exps_b)`, `post_exp_norm`, and `moe_cache::build_lookup`. Any dropped-slot sentinel (such as `-1`) must be skipped by all downstream consumers (or compacted to `k` entries for `n_tokens == 1`) so it cannot cause out-of-bounds reads or spurious cache fills.
- **Keep `eps` clamp:** always retain the minimum `eps` denominator clamp when renormalizing so tiny or zero weights cannot cause division by zero.

Composition: DEA is orthogonal to DNA/DNP (DEA chooses *which* experts run; DNA/DNP reduces work *inside* each active expert) and pairs naturally with `--measure` expert usage reporting.

---

## Future extension: Most Useful Cache (MUC)

`llama.cpp` already has a MoE cache (`src/llama-moe-cache.h`, `src/llama-moe-cache.cpp`) integrated into `build_moe_ffn`.

### Current eviction criteria in `llama-moe-cache.cpp`

`moe_cache_lru` (`src/llama-moe-cache.cpp:49-240`) implements **ClassLRU** using an unweighted **CRF (Combined Recency and Frequency)** score per `(layer, expert)` (retained across evictions):

- **CRF update on each use (`use()`, lines 166-169):**
  ```cpp
  crf[key] = std::fma(crf[key], std::exp2(-age / 128.0f), 1.0f);
  last_use[key] = clock[il];
  ```
  Half-life is `crf_half_life = 128.0f` tokens (`n_decay = 8192` table limit on the device). Every selection adds a flat `+ 1.0f`, ignoring the expert's router weight.
- **Frequency classes (`n_class = 8`):** each cached slot lives in the LRU list for `class = min(7, floor(log2(crf[key])))` as of its last use.
- **Victim selection (`victim()`, lines 217-240):**
  1. Return an unused slot (`key < 0`) if available.
  2. Otherwise, for each class `c = 0..7`, take the least-recently-used slot in list `c` that is not selected by the current `plan()` (and not already filled by this `plan()`), compute `score = age / 2^c` (where `age = clock[layer] - last_use[key]`), and evict the candidate with the largest `score`.

### Draft MUC extension

A rare expert that fires with a **high router contribution weight** can matter more to model quality than a frequent expert that only contributes tiny weights. Because `moe_cache_lru` already maintains decayed recency+frequency scores (`crf[key]`), MUC can extend `use()` directly by weighting each update by router contribution instead of a flat `+ 1.0f`:

```text
score[il][e] = fma(score[il][e], decay(age), contribution_weight^p)
```

where:
- `decay(age) = exp2(-age / half_life)` ages out stale experts over time.
- `contribution_weight` is the expert's router weight when selected.
- `p >= 1` controls how strongly high-contribution rare experts are prioritized over frequent low-weight experts.

Items to refine later:
- Interaction with DEA: experts skipped by DEA should not trigger cache loads or inflate usefulness scores.
- Eviction and pinning policy under a fixed memory budget.
- Cold-start handling for rarely seen experts and optional prefetching.

### Cache-aware expert substitution and shadow statistics

When the cache misses on a borderline candidate, substituting a nearly equivalent resident expert can avoid an expensive weight transfer from disk/RAM:

- **Example:** if top-5 has router weight `0.080` and is **not resident**, while top-6 has router weight `0.078` and **is resident**, execute top-6 instead of loading top-5.
- **Shadow statistics update:** still update the usefulness score for **both** experts:
  - **top-5 (paged out):** credit the contribution it *would have* made (`0.080`), so missed work accumulates while it is non-resident and eventually justifies bringing it into the cache.
  - **top-6 (executed):** credit the contribution it *actually* made (`0.078`).
- **Admission / eviction tie-in:** `moe_cache_lru` already keeps `crf[n_layer * n_expert]` across evictions, so shadow updates naturally track non-resident experts without extra arrays.
- **Safety margin:** define a substitution tolerance (absolute `w_miss - w_hit <= eps` or relative `w_hit / w_miss >= ratio`) so strongly dominant non-resident experts are always loaded rather than substituted.

---

## Validation plan

1. **Correctness firewall:** run with `T = 1.0` (or `--min-exps == n_expert_used`) and verify output/perplexity matches the unmodified MoE baseline.
2. **Quality vs sparsity sweep:** test on MoE models available on Ook with several `--min-exps` values and initial `T` values (static vs learned per-layer `T[il]`). Report per-layer mean/min/max `k`, perplexity/KL delta vs full top-k, and `pp`/`tg` throughput.
3. **Renormalization check:** compare dropping tail weights directly vs renormalizing `w[0..k-1]`.
