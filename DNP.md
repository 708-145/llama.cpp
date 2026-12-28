# DNP - Dynamic Neuron Precision

## Key idea

Dynamic Neuron Precision (DNP) replaces DNA's separate predictor pass (`pred_q`) with a two-precision execution scheme backed by two GGUF files:

- **HQ GGUF**: high-quality weights (for example `Q4_K` or `Q5_K`), used for attention, norms, embeddings, active MLP neurons, and (initially) the full `down` projection.
- **LQ GGUF**: low-quality weights (for example `TQ1_0` or `Q2_K`), used only for inactive MLP `gate` and `up` neurons.

Per token during generation (`n_tokens == 1`):

1. **Gate (`100%` of neurons, evaluated once):**
   - Neurons in `active[t-1]` are evaluated with HQ `gate` weights.
   - Neurons not in `active[t-1]` are evaluated with LQ `gate` weights.
   - Update `active[t]` from the resulting gate vector using the calibrated dead-zone rule (`|g[i] - med[i]| >= band[i]`).
2. **Up:**
   - Neurons in `active[t]` are evaluated with HQ `up` weights.
   - Inactive neurons are evaluated with LQ `up` weights (or optionally skipped using calibrated `mu[i]`).
3. **Down:**
   - Initially uses the regular full HQ `down` matrix (same as `DNA --nodown`).

Because every inactive `gate` neuron is still evaluated in LQ, silent neurons can turn back on when the input changes. This avoids the latching/collapse problem of reusing `active[t-1]` without an `x[t]` signal, while also avoiding DNA's duplicate `pred_q` + `gate` evaluation on active neurons.

## Staging

### Proof

- `n_tokens = 1` generation only
- Gate and Up projection only
- Use existing quant types.
- Use HQ from the regular GGUF (expect at least 4-bit) and LQ from a second GGUF. Prepare the LQ GGUF by transcoding to `Q2_K`; do not transcode at inference startup.
- The initial implementation is specified in [DNP_Proof.md](DNP_Proof.md) and selected with `--dnp-lq <PATH>`.
- use as test and tuning vehicle to find sweet spot predictor thresholds ("What's active?")

### Transposed down

- transposed down projection for Q2_K and for IQ4_XS
- for other types use slow compute path for perplexity comparisons
- use as test and tuning vehicle to find sweet spot overall quality over speed pareto frontier

### Q2_K LUT

- LUT based implementation for Q2_K and transposed Q2_K
- LUT based implementation for IQ4_XS and transposed IQ4_XS
- measure speedup over regular code

### Prefill and `n_tokens > 1` validation

- neuron-major LUT based codepath for validation and prefill for Q2_K and for IQ4_XS
- needs activation prediction and correction
- measure validation and prefill speedup


---

## Discussion: Generation vs Prefill

### Generation (`n_tokens = 1`)

In [DNA_performance.md](DNA_performance.md), `DNA --nodown` on `gemma-4-E2B-it-UD-IQ3_XXS` (`3.06 bpw`) was slower than dense in part because the `iq4_xs` predictor (`4.25 bpw`) evaluated 100% of neurons *in addition to* ~35% active HQ `gate` evaluations (`4.25 + 0.35 * 3.06 = 5.32 bpw` for `gate` alone).

DNP fixes two issues for generation:
- **No duplicate `gate` work:** `gate` is evaluated once per neuron (`active[t-1]` in HQ + `inactive[t-1]` in LQ).
- **Higher accuracy on inactive `up`:** Computing `silu(g_LQ) * u_LQ` for inactive neurons avoids the static `mu[i]` bias-fill approximation that caused +25-30% perplexity loss in [DNA.md](DNA.md) at `T=0.5`. (Skipping LQ `up` via `mu[i]` remains an optional speed-vs-quality knob.)

However, DNP only yields a large bandwidth reduction when **HQ is significantly larger than LQ**. On an already-small `IQ3_XXS` (`3.06 bpw`) model, switching 65% of `gate` to `1.69 bpw` saves little bandwidth. On `Q4_K` (`4.50 bpw`) or `Q5_K` (`5.50 bpw`), the savings are substantial.

### Prefill (`n_tokens > 1`)

Because `med[i]` and `band[i]` are fixed per neuron after calibration, `active[t-1, i]` depends only on neuron `i`, not on other neurons. A **neuron-major** loop (outer loop over neurons `i`, inner loop over `t = 0 .. n_tokens - 1`) therefore avoids reloading weights per token:

- **Weights stay in L1/L2 across the ubatch:** At `n_embd = 1536`, `Q4_K` (`864 B`) + `TQ1_0` (`324 B`) for one neuron is ~1.2 KiB, so `gate_HQ[i]` and `gate_LQ[i]` are loaded once and reused across all `n_tokens` tokens while `x_q8k[0..n_tokens-1]` streams.
- **Speculative `nr1 > 1` for `gate`:** Although `active[t-1, i]` serializes `t` within neuron `i`, multi-token `vec_dot` (`nr1 > 1`) is still possible under speculation: evaluate a small group of `nr1` tokens (for example 2 or 4) assuming `active` stays equal to `active[t-1, i]`. Since precision rarely flips between adjacent tokens, the speculation is usually right; if any token `k` in the group flips `active`, re-evaluate only the remaining suffix after `k`.
- **No `t`-dependency for `up`:** Once neuron `i`'s `gate` loop finishes, `active[0..n_tokens-1, i]` is known, so `up_HQ[i]` and `up_LQ[i]` can batch active and inactive tokens directly with `nr1 > 1`.
- **Keep `HQ` and `LQ` separate (not interleaved per block):** Storing `HQ` and `LQ` in separate arrays/GGUFs avoids pulling `HQ` bytes into cache when reading `LQ` during generation (`n_tokens = 1`), while still keeping `gate_HQ[i]` and `gate_LQ[i]` sequential per neuron in prefill.

---

## Quant Choice: HQ = `Q4_K` / `Q5_K`, LQ = `TQ1_0`

### Weight traffic comparison (35% active)

In `ggml`:
- `Q4_K`: `4.50 bpw`, `vec_dot_type = GGML_TYPE_Q8_K` (`QK_K = 256`).
- `Q5_K`: `5.50 bpw`, `vec_dot_type = GGML_TYPE_Q8_K` (`QK_K = 256`).
- `TQ1_0`: `54 bytes / 256 weights = 1.6875 bpw`, `vec_dot_type = GGML_TYPE_Q8_K` (`QK_K = 256`).

A key advantage of pairing `Q4_K` / `Q5_K` with `TQ1_0` is that **all four weight matrices (`gate_HQ`, `gate_LQ`, `up_HQ`, `up_LQ`) share `vec_dot_type = GGML_TYPE_Q8_K`**. The input activation `x` is quantized to `Q8_K` **once** per token and reused across both precisions and both projections.

MLP weight bytes read per token at `35%` active (with HQ `down`):

| Mode | `gate` (bpw) | `up` (bpw) | `down` (bpw) | Total MLP (bpw) | vs Dense |
|---|---:|---:|---:|---:|---:|
| Dense `Q4_K` | 4.50 | 4.50 | 4.50 | 13.50 | - |
| DNP `Q4_K` + `TQ1_0` (LQ `up`) | 2.67 | 2.67 | 4.50 | 9.84 | -27.1% |
| DNP `Q4_K` + `TQ1_0` (`mu` skip `up`) | 2.67 | 1.58 | 4.50 | 8.75 | -35.2% |
| Dense `Q5_K` | 5.50 | 5.50 | 5.50 | 16.50 | - |
| DNP `Q5_K` + `TQ1_0` (LQ `up`) | 3.02 | 3.02 | 5.50 | 11.54 | -30.0% |
| DNP `Q5_K` + `TQ1_0` (`mu` skip `up`) | 3.02 | 1.93 | 5.50 | 10.45 | -36.7% |

### Risks and open questions for `TQ1_0`

1. **Ternary quantization error on non-ternary models:** `TQ1_0` restricts weights to `{-1, 0, +1}` per 256-weight block. Standard `Q4_K`/`Q5_K` models were not trained for ternary weights, so `corr(g_HQ, g_LQ)` and dead-zone routing accuracy must be measured before committing to `TQ1_0` (and compared against `TQ2_0` at `2.0625 bpw` and `Q2_K`, both also `Q8_K`).
2. **SIMD kernel assumption:** With a smart SIMD `TQ1_0` kernel that avoids slow scalar/LUT unpacking, `TQ1_0` can be assumed high speed (`1.6875 bpw`). A fast `nr1 > 1` `Q8_K` x `TQ1_0` path is needed so prefill speculation and `up_LQ` batching match `Q4_K`/`Q5_K` compute density.

---

## Implementation Plan

1. **Dual-GGUF loading and tensor pairing (Stage 1 implemented):**
   - `--dnp-lq <model_lq.gguf>` loads the LQ GGUF alongside the primary HQ model.
   - Pair `ffn_gate` and `ffn_up` tensors by layer and shape (including per-expert and merged MoE layouts), requiring readable host buffers and supported CPU dot-product traits.
2. **Calibration and state:**
   - Reuse DNA's calibration phases to learn per-neuron `med` and `band` on `gate_LQ` (and `mu` if optional `up` skipping is enabled).
   - Maintain an `active_prev` bitmask (`[n_ff]`) per layer/expert, initialized to all-active or updated after each token.
   - Note: neurons that transition from `inactive[t-1]` to `active[t]` can either keep their `g_LQ` value for `silu(g) * u_HQ` or optionally re-evaluate `g_HQ` (measure PPL impact of both).
3. **Generation operator (`n_tokens == 1`):**
   - Quantize `x` once to `Q8_K`.
   - Split threads over `n_ff`: evaluate `vec_dot_gate_hq` for `active_prev[i]` and `vec_dot_gate_lq` for `!active_prev[i]`.
   - Compute `active_curr[i] = |g[i] - med[i]| >= band[i]`, evaluate `vec_dot_up_hq` or `vec_dot_up_lq` (or `mu[i]`), compute `act(g[i]) * u[i]`, and store `active_prev = active_curr`.
   - Feed output into the regular HQ `down` `build_lora_mm`.
4. **Prefill path (`n_tokens > 1`):**
   - Quantize all `n_tokens` inputs once to `Q8_K`.
   - Implement the neuron-major mixed-precision kernel: parallel over neurons `i`, loading `gate_HQ[i]` and `gate_LQ[i]` once per ubatch, stepping across `t` with speculative `nr1 > 1` `vec_dot` (re-evaluating the suffix only when `active` flips mid-group), then running `up_HQ[i]` / `up_LQ[i]` batched over the resulting active/inactive token sets.
   - Keep standard dense HQ `build_ffn` as the baseline for crossover comparison.
5. **Validation and benchmarking (on Ook):**
   - Measure `corr(g_HQ, g_LQ)`, perplexity, and `pp`/`tg` throughput on `Q4_K` and `Q5_K` models comparing `TQ1_0`, `TQ2_0`, and `Q2_K` as the LQ GGUF.

---

## Future Work

- **Transposed HQ/LQ `down` projection:** Extend DNP to the `down` projection by storing a transposed (output-tiled) `down` matrix in both HQ and LQ (or IQ3_CXS2 + `mu`/`c0` delta form) and accumulating active neurons in HQ and inactive neurons in LQ per output tile.
