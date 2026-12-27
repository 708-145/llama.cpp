# DEA Stage 1: Proof Implementation Spec

This document specifies Stage 1 (`Proof`) of Dynamic Expert Activation (DEA) from [DEA.md](DEA.md). It is a self-contained guide for implementing variable-`k` expert selection per token and per MoE layer with a fixed threshold `T` and `--min-exps` safety floor, before adding online per-layer threshold learning or Most Useful Cache (MUC) changes.

## Scope and Two-Step Strategy

- **Fixed threshold `T` first:** use a single global threshold `LLAMA_DEA_T` (default `0.40`) and `--min-exps` (default `3`, clamped to `[1, n_expert_used]`).
- **Out of scope for Stage 1:** per-layer online threshold learning, MUC cache scoring, and cache-aware expert substitution (see [DEA.md](DEA.md)).
- **Two-step rollout (keeps quality testing simple and safe):**
  1. **Step 1 (Quality / routing proof):** keep tensor shapes `[n_expert_used, n_tokens]` unchanged and zero out dropped entries in `weights` (after `SOFTMAX_WEIGHT`, before `w_scale`). No downstream indexing changes are needed, so `down_exps_b`, `post_exp_norm`, `moe_cache`, and `ggml_add` reduction all stay valid. Use this to sweep `T`, `--min-exps`, and renormalization for perplexity/KL and per-layer `k` distributions.
  2. **Step 2 (Speed proof):** skip dropped slots (`selected_experts == -1` or masked by a zero-weight flag) inside CPU `ggml_compute_forward_mul_mat_id` (and in `llama_dna::op_expert_route` when DNA/DNP is active) so weight reads and compute scale with `k / n_expert_used`.

---

## Step-by-Step Changes

### 1. CLI, Common Params, and CAPI Plumbing

Follow the existing `--dna` / `--nodown` pattern:

- **`include/llama.h`** (`struct llama_context_params`):
  - Add `bool dea;` (default `false`).
  - Add `uint32_t dea_min_exps;` (default `3`).
- **`src/llama-cparams.h`** (`struct llama_cparams`):
  - Add `bool dea;`
  - Add `uint32_t dea_min_exps;`
- **`common/common.h`** (`struct common_params`):
  - Add `bool dea = false;`
  - Add `uint32_t dea_min_exps = 3;`
- **`common/arg.cpp`**:
  - Add `--dea` (sets `params.dea = true`).
  - Add `--min-exps <N>` (parses `N >= 1`, sets `params.dea_min_exps = N`).
- **`common/common.cpp`** (`common_context_params_to_llama`):
  - Copy `dea` and `dea_min_exps` into `cparams`.
- **`src/llama-context.cpp`**:
  - Copy `cparams.dea` and `cparams.dea_min_exps` in constructor and set defaults (`false`, `3`) in `llama_context_default_params()`.

Environment tuning knobs (read once when creating the DEA helper):

| Env var | Default | Meaning |
|---|---|---|
| `LLAMA_DEA_T` | `0.40` | Cumulative router weight threshold |
| `LLAMA_DEA_RENORM` | `1` | When `norm_w` is enabled: `1` renormalizes kept `k` weights to sum to `1.0`, `0` leaves original weights |
| `LLAMA_DEA_VERBOSE` | `0` | Print per-layer `k` stats (min/avg/max, histogram) at context destruction |

### 2. DEA Helper / Stats (`src/llama-dea.h`, `src/llama-dea.cpp` or small section in `llama-graph`)

Keep per-layer state minimal:

```cpp
struct llama_dea_layer_stats {
    std::atomic<uint64_t> n_tokens{0};
    std::atomic<uint64_t> sum_k{0};
    std::atomic<uint32_t> min_k{UINT32_MAX};
    std::atomic<uint32_t> max_k{0};
    std::vector<std::atomic<uint64_t>> hist; // [n_expert_used + 1], count of tokens selecting k
};
```

Custom op `op_dea_select(ggml_tensor * dst, int ith, int nth, void * userdata)`:

- Inputs:
  - `dst->src[0]`: `weights` `[1, n_expert_used, n_tokens]` (F32, after `SOFTMAX_WEIGHT` and `norm_w`, **before** `w_scale`).
  - `dst->src[1]` (optional for Step 2): `selected_experts` `[n_expert_used, n_tokens]` (I32).
- Output:
  - `dst`: filtered `weights` `[1, n_expert_used, n_tokens]` (F32).
- Per token `t` partitioned across threads (`t0 = n_tokens * ith / nth`, `t1 = n_tokens * (ith + 1) / nth`):
  1. Read the `n = n_expert_used` weights `w[0..n-1]`.
  2. Sort slot indices `idx[0..n-1]` descending by `w[idx[s]]`. (Because `n_expert_used` is typically `2..16`, a tiny stack array insertion sort is fast and allocation-free.)
  3. Set `const int min_k = std::min(n, std::max(1, (int) dea->min_exps));`.
  4. Walk `j = 0 .. n - 1`:
     - Accumulate `cum += w[idx[j]]`.
     - Mark slot `keep[idx[j]] = true`.
     - `k = j + 1`.
     - If `k >= min_k && cum >= T`: break.
  5. Compute `kept_sum = sum of w[s] for keep[s] == true`.
  6. Write `dst[s, t]`:
     - If `!keep[s]`: write `0.0f` (and in Step 2, optionally mark `selected_experts[s, t] = -1` once all downstream ops handle `-1`).
     - Else if `renorm && norm_w`: write `w[s] / std::max(kept_sum, eps)` (using the same `eps` clamp as `build_moe_ffn`).
     - Else: write `w[s]`.
  7. Update `stats.n_tokens`, `stats.sum_k`, `stats.min_k`, `stats.max_k`, and `stats.hist[k]`.

### 3. Graph Hook in `src/llama-graph.cpp` (`build_moe_ffn`)

Insert DEA **after** `SOFTMAX_WEIGHT` (line 2664) and `norm_w` (line 2685), and **before** `w_scale` (line 2687):

1. Applying DEA after `SOFTMAX_WEIGHT` guarantees dropped slots cannot receive `exp(0) = 1.0` weight.
2. Applying DEA before `w_scale` ensures `w_scale` multiplies the final (possibly renormalized) kept weights cleanly, matching `src/llama-graph.cpp:2687-2690`.
3. Do not break the early `ggml_build_forward_expand(gf, weights)` call at line 2694.
4. Keep tensor shapes `[1, n_expert_used, n_tokens]` and `[n_expert_used, n_tokens]` unchanged so the `cur_experts` view/add loop at lines 3017-3032 needs no dynamic shape changes.

Pseudo-diff inside `build_moe_ffn`:

```cpp
    // ... after norm_w (line 2685), before w_scale (line 2687) ...
    if (cparams.dea && !cparams.warmup && il >= 0) {
        ggml_tensor * w_dea_args[1] = { weights };
        weights = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, n_expert_used, n_tokens, 1,
                w_dea_args, 1, llama_dea::op_dea_select, GGML_N_TASKS_MAX, dea_layer_userdata);
        cb(weights, "ffn_moe_weights_dea", il);
    }

    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }
```

### 4. Step 2 (Speed Proof): Skipping Dropped Slots

Once Step 1 confirms the quality-vs-`k` curve:

- Add a second custom op or in-place write to `selected_experts` setting dropped slots to `-1` (or pass a `weights` mask to CPU `mul_mat_id`).
- Guard every consumer of `selected_experts` when a slot is `-1`:
  - `ggml_compute_forward_mul_mat_id` (CPU backend): skip any `(slot, token)` entry with `id < 0` and write zero to the output slice.
  - `ggml_add_id(down_exps_b)` (`src/llama-graph.cpp:2974`): skip `id < 0`.
  - `post_exp_norm` (`src/llama-graph.cpp:2980-2992`): guard `id < 0`.
  - `llama_moe_cache::build_lookup` (`src/llama-graph.cpp:2749`): ignore `id < 0` so dropped slots never trigger cache misses or inflate CRF scores.
  - `llama_dna::op_expert_route` (`src/llama-dna.cpp:1645`): already checks `if (e < 0 || e >= M.n_expert)` and zeroes `out`.
- Note: if `gating_op` does not require `SOFTMAX_WEIGHT`, `weights` can be filtered on the CPU before `build_experts` so `mul_mat_id` skips the dropped experts directly for both `gate`/`up` and `down`.

---

## Verification and Tuning Plan (on Ook)

1. **Correctness firewall:**
   Run with `--dea --min-exps <n_expert_used>` (or `LLAMA_DEA_T=1.0`). Verify exact token/logit match and identical perplexity vs the baseline MoE model.
2. **Quality vs active experts sweep (Step 1):**
   Use a MoE model available on Ook (for example `gemma-4` / `Qwen4-35B-A3B` depending on RAM budget). Sweep:
   - `LLAMA_DEA_T` in `{0.25, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90}`
   - `--min-exps` in `{1, 2, 3, 4}`
   - `LLAMA_DEA_RENORM` in `{0, 1}`
   Record per-layer `k` (min/avg/max and histogram) from `LLAMA_DEA_VERBOSE=1`, and perplexity/KL vs baseline.
3. **Throughput measurement (Step 2):**
   Measure prompt (`pp`) and generation (`tg`) tokens/s vs baseline at the sweet-spot `(T, min_exps)` found in Step 1.
