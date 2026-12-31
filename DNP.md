# DNP - Dynamic Neuron Precision

## Key idea

Dynamic Neuron Precision (DNP) replaces DNA's separate predictor pass (`pred_q`) with a two-precision execution scheme backed by two GGUF files:

- **HQ GGUF**: high-quality weights (for example `Q4_K` or `Q5_K`), used for attention, norms, embeddings, active MLP neurons, and (initially) the full `down` projection.
- **LQ GGUF**: low-quality weights (for example `TQ1_0` or `Q2_K`), used only for inactive MLP `gate` and `up` neurons.

DNP comes in two flavours (see [DNP_Proof.md](DNP_Proof.md) §Modes for the full spec):

- **DNP-only** (`--dnp-lq`, no `--dna`): no calibration phase. Prediction **always starts with HQ**: every neuron starts HQ-active and only flips to LQ state after its LQ estimate has been inactive for `LLAMA_DNP_WAIT` consecutive tokens (default 1). Routing uses a safe seed threshold (`LLAMA_DNP_T`, default 0.3) that is refined online from observed LQ gate estimates; with `LLAMA_DNP_R` set (default 0.95) each expert's threshold is solved per-expert for preserved deviation energy. The safe default (`med = 0`, `band = 0`) evaluates everything in HQ, so the run starts bit-identical to dense HQ.
- **DNA+DNP combined** (`--dna --dnp-lq`): DNA calibrates first (dense HQ + observers), then DNA's activity decision selects precision instead of skipping — with one hard rule: **inactive neurons skip LQ but never touch HQ weights**.

Per token during generation (`n_tokens == 1`), DNP-only:

1. **Gate (`100%` of neurons, evaluated once):**
   - Neurons in `active[t-1]` are evaluated with HQ `gate` weights (prediction always starts HQ: all neurons start active).
   - Neurons not in `active[t-1]` are evaluated with LQ `gate` weights.
   - Update `active[t]` from the resulting gate vector using the dead-zone rule (`|g[i] - med[i]| >= band[i]`), with the HQ-first latch: a neuron flips to LQ state only after `LLAMA_DNP_WAIT` consecutive inactive tokens (default 1); while latching it stays HQ.
2. **Up:**
   - Neurons in `active[t]` are evaluated with HQ `up` weights.
   - Inactive neurons are evaluated with LQ `up` weights.
3. **Down:**
   - Initially uses the regular full HQ `down` matrix (same as `DNA --nodown`).

Per token during generation, combined DNA+DNP:

1. **Gate (`100%` of neurons, evaluated once, always LQ):**
   - Every neuron is evaluated with LQ `gate` weights — the calibrated predictor *is* `gate_lq`, so HQ gate rows are never touched.
   - Update `active[t]` using the calibrated dead-zone rule (`|g[i] - med[i]| >= band[i]`).
2. **Up:**
   - Neurons in `active[t]` are evaluated with HQ `up` weights.
   - Inactive neurons are evaluated with LQ `up` weights (or optionally skipped using calibrated `mu[i]`).
3. **Down:**
   - Initially uses the regular full HQ `down` matrix (same as `DNA --nodown`).

Because every `gate` neuron is still evaluated (in LQ in combined mode, in LQ/HQ by `active[t-1]` in DNP-only mode), silent neurons can turn back on when the input changes. This avoids the latching/collapse problem of reusing `active[t-1]` without an `x[t]` signal, while also avoiding DNA's duplicate `pred_q` + `gate` evaluation on active neurons. In combined mode it additionally guarantees that an inactive neuron never faults in HQ `gate` pages merely because it was active last token.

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
3. **LQ quality dominates the knee:** DNP-only sweeps on granite-3.1-1b-a400m (HQ = `IQ4_XS`, LQ = plain `Q2_K` without imatrix) show a strong knee — 2.4% HQ evals rescue most of the quality between `T=4` and `T=2` — but even 56% HQ only reaches +11.9% PPL. An imatrix-quantized `Q2_K` (and quantizing from the 16-bit source, not double-quantizing) is expected to move the whole curve; quality comparisons across LQ quants must use the same tuning protocol below.

---

## Per-expert thresholds: preserved deviation energy

> **Empirical conclusion (granite-3.1-1b-a400m, imatrix HQ=`Q5_K_M` /
> LQ=`IQ3_XXS`, DNP-only): a single global threshold is sufficient.**
> Sweeping the global `T` over 0.2–1.0 is flat (PPL 9.4356–9.5607), and
> solving per-expert `T_e` for preserved deviation energy over
> `R_target` 0.80–0.99 is equally flat (PPL 9.4700–9.5398, HQ share
> 1.8–2.6%) — the R=0 control (global T only) matches the best R point.
> The remaining ~+10% PPL vs dense HQ is bulk LQ approximation error on
> the inactive neurons, not threshold misallocation. **Default:
> `LLAMA_DNP_T = 0.3`** (best measured, middle of the flat region);
> `LLAMA_DNP_R` (default 0.95) remains available but is not required for
> quality on this pair. Revisit per-expert tuning only if a future pair
> shows a non-flat global-T curve.
>
> Measured results (WikiText-2, 4×512 chunks, `-b 512 -t 4 --fit off -ub 1`,
> DNP-only, HQ-first latch WAIT=1; HQ = `Q5_K_M` dense PPL 8.6366,
> LQ = `IQ3_XXS` dense PPL 11.2181):
>
> | global `T` | PPL | vs dense HQ | HQ evals |
> |---:|---:|---:|---:|
> | 0.2 | 9.4984 | +10.0% | 3.1% |
> | **0.3** | **9.4356** | **+9.2%** | 2.6% |
> | 0.4 | 9.5102 | +10.1% | 2.3% |
> | 0.5 | 9.5226 | +10.3% | 2.2% |
> | 0.6 | 9.5607 | +10.7% | 2.1% |
> | 0.8 | 9.5368 | +10.4% | 1.9% |
> | 1.0 | 9.4933 | +9.9% | 1.9% |
>
> | `R_target` (per-expert `T_e`) | PPL | vs dense HQ | HQ evals | median `T_e` |
> |---:|---:|---:|---:|---:|
> | 0.80 | 9.4928 | +9.9% | 1.8% | 0.944 |
> | 0.85 | 9.4891 | +9.9% | 1.9% | 0.834 |
> | 0.90 | 9.5299 | +10.3% | 2.0% | 0.711 |
> | 0.95 | 9.5060 | +10.1% | 2.1% | 0.549 |
> | 0.97 | 9.5398 | +10.5% | 2.2% | 0.456 |
> | 0.99 | 9.4700 | +9.7% | 2.6% | 0.311 |
> | 0 (control, global T=0.3) | 9.4356 | +9.2% | 2.6% | — |

Different layers/experts differ in `corr(g_HQ, g_LQ)`, activation scale,
routing frequency and downstream sensitivity, so a per-expert threshold
`T_e` optimized for preserved deviation energy (below) was implemented as
the principled option — it is kept for pairs where the global curve is
not flat, per the conclusion above.

For expert `e` at threshold `T_e`, with `dev[t,i] = g~[t,i] - med[i]` over
routed tokens `t` and neurons `i`:

```text
R_e(T_e) = Σ_{t} Σ_{i: active_e(T_e)} dev[t,i]²  /  Σ_{t} Σ_{i} dev[t,i]²
```

`R_e` is the fraction of the total squared gate deviation that stays in HQ.
Choose the **largest** `T_e` (most LQ work) such that
`R_e(T_e) >= R_target`, with `R_target` a single global knob (start with
0.90–0.95; fix it from perplexity sweeps). Equivalently: rank neurons by
their `dev²` contribution and keep the top-energy prefix in HQ.

Why deviation energy, not active fraction:

- It measures the signal that actually escapes the dead zone — the part
  the `down` projection sees — instead of counting neurons.
- `band[i] = T_e * mean|g|` (zmode 0) / `T_e * sd_est[i]` (zmode 1) with a
  per-expert `T_e` makes the *energy* criterion uniform across experts even
  when their scales and correlations differ.
- The empirical knee (small HQ share rescues most quality) is exactly the
  signature of heavy-tailed `dev²`: a few neurons carry most of the energy.

Implementation notes (implemented; `LLAMA_DNP_R`, default 0.95, `0` = off):

- Combined mode: compute `R_e` during calibration (STATS/BIAS observers
  already see `g`, `g~`, `med`, `band`); solve `T_e` at finalize time
  (binary search on the `res_est` reservoir) instead of shrinking a global
  `band` via `min_active`.
- DNP-only: estimate `E[dev²]` per neuron online from the Welford sums
  (`sd_est[i]²`); at refinement milestones solve `T_e` with a Gaussian
  tail-energy model (`a·φ(a) + Q(a)`), replacing the global `LLAMA_DNP_T`
  seed (default 0.3, best measured on the imatrix Q5/IQ3 pair).
  `LLAMA_DNP_T` remains the seed before enough routed tokens accumulate.
- Report per-expert `R_e` alongside the existing `DNP use:` HQ/LQ counters
  so sweeps can plot PPL vs HQ share *at fixed preserved energy*.

---

## Implementation Plan

1. **Dual-GGUF loading and tensor pairing (Stage 1 implemented):**
   - `--dnp-lq <model_lq.gguf>` loads the LQ GGUF alongside the primary HQ model.
   - Pair `ffn_gate` and `ffn_up` tensors by layer and shape (including per-expert and merged MoE layouts), requiring readable host buffers and supported CPU dot-product traits.
2. **Calibration and state:**
   - Reuse DNA's calibration phases to learn per-neuron `med` and `band` on `gate_LQ` (and `mu` if optional `up` skipping is enabled).
   - **Thresholds:** a single global `T` is sufficient in practice (`LLAMA_DNP_T = 0.3` default; see *Per-expert thresholds* conclusion). Per-expert `T_e` from preserved deviation energy (`R_e(T_e) >= R_target`, `LLAMA_DNP_R`) is implemented but optional — DNP-only mode seeds with the global safe `LLAMA_DNP_T` and refines `T_e` online from Welford sums when `R` is set.
   - Maintain an `active_prev` bitmask (`[n_ff]`) per layer/expert, initialized to all-active or updated after each token.
   - Note: neurons that transition from `inactive[t-1]` to `active[t]` can either keep their `g_LQ` value for `silu(g) * u_HQ` or optionally re-evaluate `g_HQ` (measure PPL impact of both).
3. **Generation operator (`n_tokens == 1`):**
   - Quantize `x` once to `Q8_K`.
   - Split threads over `n_ff`. DNP-only: evaluate `vec_dot_gate_hq` for `active_prev[i]` and `vec_dot_gate_lq` for `!active_prev[i]`. Combined DNA+DNP: **always** `vec_dot_gate_lq` (HQ gate rows are never touched; inactive neurons skip LQ but never HQ).
   - Compute `active_curr[i] = |g[i] - med[i]| >= band[i]`, evaluate `vec_dot_up_hq` (active) or `vec_dot_up_lq`/`mu[i]` (inactive), compute `act(g[i]) * u[i]`, and store `active_prev = active_curr`.
   - Feed output into the regular HQ `down` `build_lora_mm`.
4. **Prefill path (`n_tokens > 1`):**
   - Quantize all `n_tokens` inputs once to `Q8_K`.
   - Implement the neuron-major mixed-precision kernel: parallel over neurons `i`, loading `gate_HQ[i]` and `gate_LQ[i]` once per ubatch, stepping across `t` with speculative `nr1 > 1` `vec_dot` (re-evaluating the suffix only when `active` flips mid-group), then running `up_HQ[i]` / `up_LQ[i]` batched over the resulting active/inactive token sets.
   - Keep standard dense HQ `build_ffn` as the baseline for crossover comparison.
5. **Validation and benchmarking (on Ook):**
   - Measure `corr(g_HQ, g_LQ)`, perplexity, and `pp`/`tg` throughput on `Q4_K` and `Q5_K` models comparing `TQ1_0`, `TQ2_0`, and `Q2_K` as the LQ GGUF.

---

## Ablation diagnostics: why is the LQ a bad predictor? (Qwen4-35B-A3B-UD)

Measured on `ook` (WikiText-2, 4×512, `-b 512 -t 10 --fit off -ub 1`,
DNP-only with loaded calibration `qwen35.calib`, T=0.3 seed; HQ=`Q4_K_XL`
dense PPL **5.7229**, LQ=`IQ1_S` dense PPL **6.4862**, DNP baseline
**6.4906** @ 1.07% HQ). Ablations via `LLAMA_DNP_ABLATE` replace exactly
one LQ ingredient with HQ (diagnostic only):

| Mode | PPL | vs dense HQ | vs dense IQ1 | HQ share |
|---|---:|---:|---:|---:|
| baseline (ablate=0) | 6.4906 | +13.4% | +0.07% | 1.07% |
| 1 oracle_route (HQ gate decides) | **5.9059** | +3.2% | **−8.9%** | 60.9% |
| 2 hq_gate_active (HQ gate magnitude if active) | 6.4906 | +13.4% | +0.07% | 1.07% |
| 3 hq_up_inactive (HQ up if inactive) | 6.1971 | +8.3% | −4.5% | 50.6% |
| 4 hq_gate_inactive (HQ gate magnitude if inactive) | 6.0431 | +5.6% | −6.8% | 1.06%* |
| combined (`--dna --dnp-lq`, CALIB=16) | 5.6659 | −1.0% | −12.7% | — |

\* mode 4's extra HQ gate dots are currently uncounted in `pred_hq`
(true HQ gate work ≈97% of gate evals); mode 5 (below) counts honestly.

Paired gate diagnostics (combined-mode STATS, 4,950 experts):
`corr(g, g̃)` mean **0.914** (p10 0.890, p90 0.942), OLS slope `a`
mean **0.883** (≈12% scale bias), affine residual `sqrt(1−corr²)` mean
**0.378**, dead-zone disagreement mean **14.1%**.

Interpretation:

- **Routing is the biggest lever**: oracle routing alone recovers ~76%
  of the DNP→dense-HQ gap. Active-neuron gate magnitude is irrelevant
  (mode 2 = baseline exactly).
- **Inactive gate magnitude is second**: mode 4 recovers most of the
  rest at (uncounted) full HQ gate cost.
- **Up error matters too** (mode 3: −4.5% vs IQ1), but at ~50% HQ share.
- IQ1_S is **not** "completely off" (corr ≈ 0.91) — it has scale bias
  (≈0.88×), ~38% unexplained residual RMS, and 14% routing disagreement.
  Thresholds cannot fix any of these; better LQ estimates can:

Implemented follow-ups:

- **Per-neuron affine gate correction** `ĝ = a·g̃ + b` (fitted in
  combined `finalize_stats` from paired sums, shrunk toward identity,
  persisted in the calibration file flag bit 16; applied to LQ gate
  estimates for decision + `silu` magnitude in both DNP route paths).
  Attacks the scale bias and part of the routing disagreement for ~free.
- **Borderline HQ recompute** (`LLAMA_DNP_ABLATE=5`): HQ gate dot only
  when `|dev|` ∈ [`LLAMA_DNP_BORDER_LO`, `LLAMA_DNP_BORDER_HI`]×band
  (decision uncertain), counted separately in `pred_border`. Measured
  hit rates (Qwen4-35B, loaded affine calibration): [0.9, 1.1] → **3.8%**
  of gate evals; [0.5, 1.5] → **13.5%** of gate evals.

Middle-tier (MQ) estimator check — is `IQ3_XXS` a materially better
routing estimator than `IQ1_S`? Dense `IQ3_XXS` PPL is **5.7578**
(vs dense HQ 5.7229, dense IQ1_S 6.4862; WikiText-2 4×512, same flags).
Combined-mode diagnostics with `IQ3_XXS` as the LQ estimator
(`--dna --dnp-lq IQ3_XXS`, `LLAMA_DNA_CALIB=32`, 3,788 expert
`finalize_stats` lines aggregated):

| Estimator | corr(g, g̃) | a_ols | resid √(1−corr²) | disagree |
|---|---:|---:|---:|---:|
| `IQ1_S` | 0.914 | 0.883 | 0.378 | 14.1% |
| `IQ3_XXS` | **0.991** | **0.984** | **0.130** | **8.2%** |

IQ3 nearly eliminates the scale bias (0.884→0.984) and cuts the affine
residual by ~3× (0.378→0.130) and routing disagreement by ~40%
(14.1%→8.5%). Combined-mode PPL with IQ3 as LQ (cold calibration,
CALIB=32) was **5.7490** — already at dense-HQ level, though that run
routes inactive neurons to IQ3 magnitudes, not IQ1. The honest
3-precision-layer question — IQ3 gate decides, IQ1 magnitudes below
the band, HQ above — is `LLAMA_DNP_ABLATE=6` (`LLAMA_DNP_MQ=<iq3.gguf>`,
every gate costs one MQ dot, counted in `pred_mq` / `DNP MQ dots =`;
loaded affine IQ1 calibration, T=0.3):

| Case | PPL | vs dense HQ | eff. bpw* |
|---|---:|---:|---:|
| MQ-oracle (ablate=6, IQ3 decides / IQ1 below / HQ above) | **5.7879** | +1.1% | **4.32** |
| borderline [0.5, 1.5] (2-level, above) | 5.7457 | +0.4% | 3.14 |
| borderline [0.8, 1.25] (2-level, above) | 6.0514 | +5.7% | 2.40 |
| oracle_route, HQ decides (ablate=1) | 5.9059 | +3.2% | — |

Aggregated `print_stats` for the MQ-oracle run: **78.5% HQ share** of
gate+up evals (520.8M HQ vs 142.6M LQ across 8,065 expert lines /
647,800 routed tokens), plus one IQ3 gate dot per evaluated neuron.
With IQ3_XXS ≈ 3.44 bpw (`e5m6` scale + 110 B `qs` per 256 weights =
3.44 bpw, vs IQ1_S 1.5625 bpw), honest cost ≈
0.785·4.6 (HQ) + 0.5·1.5625 (IQ1 gate+up below band, gate share) +
1.0·3.44·0.5 (MQ gate only) ≈ **4.3–4.8 eff. bpw** — i.e. near-dense-HQ
cost for dense-HQ quality, strictly worse than the 2-level borderline
[0.5, 1.5] (5.7457 @ 3.14 bpw). **Verdict: 3-tier routing is not
worthwhile on this pair.** Better *estimation* is real (above), but
paying IQ3 bytes for every gate to save IQ1 bytes below the band
loses to simply spending HQ bytes only near the boundary. If a
3rd tier is ever revisited, it should be as the *magnitude* tier
(IQ1 below / IQ3 middle / HQ above), not as a universal gate
estimator — and only after beating borderline [0.8, 1.25] at equal
bpw.

Per-neuron affine correction + borderline recompute, measured
(`qwen35-aff.calib`, combined-mode warmup, 16 chunks, CALIB=64 → 5,226
experts refined; DNP-only T=0.3 seed; WikiText-2 4×512):

| Case | PPL | vs dense HQ | HQ share | borderline hits | eff. bpw* |
|---|---:|---:|---:|---:|---:|
| DNP-only baseline (no affine, sweep5 T=0.3) | 6.4906 | +13.4% | 1.07% | — | 1.60 |
| **+ affine correction** | **6.2617** | +9.4% | 8.79% | — | 1.83 |
| + borderline [0.9, 1.1] | 6.1814 | +8.0% | 18.2% | 3.8% of gate | 2.20 |
| + borderline [0.8, 1.25] | 6.0514 | +5.7% | 27.6% | n/m† | 2.40† |
| + borderline [0.5, 1.5] | 5.7457 | +0.4% | 41.8% | 13.5% of gate | 3.14 |
| + borderline [0.0, 2.0] | 5.7704 | +0.8% | 57.0% | n/m† | 3.29† |

\* effective bpw = bytes touched per FFN parameter per token, nominal
quants HQ `Q4_K_XL` ≈ 4.6 bpw, LQ `IQ1_S` = 1.5625 bpw
(`block_iq1_s`: 16-bit `d` + 32 B `qs` + 16 B `qh` per 256 weights);
borderline HQ dots counted at HQ bpw. † pre-counter runs: eff. bpw
undercounts borderline dots (HQ share from `pred_hq` only).

Reading: affine correction alone buys −3.5% PPL for +0.23 eff. bpw.
Borderline widening is a smooth dial to oracle-routing quality
(oracle_route PPL 5.9059 @ 60.9% HQ); [0.5, 1.5] matches dense HQ
(5.7457 vs 5.7229) at 3.14 eff. bpw vs 4.6 dense. The knee is around
[0.8, 1.25].

---

## Memory: models larger than RAM, RAM left for other apps

Tested on `ook` (CPU-only, German locale) with HQ=`Q5_K_M` (939 MB) +
LQ=`IQ3_XXS` (520 MB), DNP-only:

- **Expert (MoE) cache is not usable for DNP's purpose**: `--moe-cache-mib`
  fails context creation with `MoE cache requires a GPU backend` on
  CPU-only builds (it is a VRAM cache for experts computed/uploaded on a
  GPU). Even where available it still reads the host (mmap'd) weights, so
  it does not remove the mmap/host-residency question.
- **What actually bounds memory**: weights are zero-copy `CPU_Mapped`
  buffers over `mmap`; the real anonymous-memory consumers are KV cache
  (default ctx = `n_ctx_train`, e.g. 131072 → 6 GiB) and the CLI prompt
  cache (default cap 8192 MiB). With `--cache-ram 0 -c 512 -ub 32 -b 32`
  the same run peaks at only ~2.2 GiB RSS uncapped (kernel keeps faulted
  pages resident) and completes under hard cgroup caps.
- **No-prefetch + `MADV_RANDOM` ( DNA/DNP loads):** whole-file prefetch
  (`MAP_POPULATE` + `POSIX_MADV_WILLNEED`) is disabled when
  `llama_model_params.dna` is set (now also for DNP-only via
  `mparams.dna = params.dna || !dnp_lq.empty()`, and for the LQ model),
  and `*exps.weight` ranges are advised `POSIX_MADV_RANDOM`
  (`llama_model_loader::dna_no_prefetch`, `llama_mmap` random ranges) so
  the kernel pages in only touched expert rows and evicts aggressively.
- **Measured under `systemd-run MemoryMax` (swap off):** OOM-killed during
  load at 1.2/1.8/2.6/4.0 GiB before the overhead fixes; after the fixes
  the full DNP-only run (807 tokens, 94.9% LQ evals) **completes under a
  1.1 GiB cap** and under **900 MiB with `-c 512 -ub 32`**, i.e. with
  combined GGUFs (1.46 GiB) larger than the cap and RAM left over for
  other apps. The remaining floor is context/KV/compute buffers, not
  weights.

Recipe for bounded-RAM DNP:

```sh
systemd-run --user --scope -p MemoryMax=1100M -p MemorySwapMax=0 \
  ./build/bin/llama-cli -m <hq.gguf> --dnp-lq <lq.gguf> \
  --fit off --cache-ram 0 -c 512 -ub 32 -b 32 -t 4 ...
```

---

## Future Work

- **Transposed HQ/LQ `down` projection:** Extend DNP to the `down` projection by storing a transposed (output-tiled) `down` matrix in both HQ and LQ (or IQ3_CXS2 + `mu`/`c0` delta form) and accumulating active neurons in HQ and inactive neurons in LQ per output tile.

---

## Posterior σᵢ routing (plan, tracked here)

**Idea:** replace the three independent proxy heuristics (dead-zone for
gate, binary active/inactive for up, always-HQ for down) with one
loss model: upgrade a neuron to a higher tier iff its expected
downstream squared error exceeds `λ · Δbytes` (single global price
knob tracing the PPL-vs-bpw front).

Signal: with affine correction `ĝ = aᵢ·g̃ + bᵢ`, the true gate is
`g = ĝ + ε`, `ε ~ (0, σᵢ²)`, `σᵢ = sd_g(i)·√(1−corrᵢ²)` — computable
in `finalize_stats` from the paired sums already accumulated, stored
per neuron (shrunk toward the expert mean), persisted in the calib
file (flag bit 32). Gate rule candidates: flip-probability
`P_flip = Φ((band−|dev|)/σᵢ)` (per-neuron borderline width ∝ σᵢ
instead of the fixed `[lo,hi]×band` window) plus magnitude loss
`|silu′(ĝ)|·σᵢ·|uᵢ|`; up rule: three-way ladder
(mu-skip / LQ / HQ) by `err·‖W_down[:,i]‖²` vs `λ`; down rule (needs
transposed down, see §Future Work): HQ down iff
`|δᵢ|·σ_down,i > λ·Δbytes` in the δ-form
`y = c0 + Σ δᵢ·W↓colᵢ`, `δᵢ = hᵢ − muᵢ`.

Steps (each with a kill gate):

1. **σᵢ diagnostics** — per-neuron σᵢ distribution + flip-probability
   reliability check in `finalize_stats`. *Kill if σᵢ ≈ homogeneous
   (posterior degenerates to the fixed window).* → **DONE (see below)**
2. **Gate posterior** (`LLAMA_DNP_ABLATE=7`): must beat `ablate=5`
   at equal borderline hit rate, else stop. → **DONE — KILL GATE HIT
   (see Step-2 results below)**
3. **Up ladder:** paired up sums → σ_u,i; three-way choice. →
   **DONE — KILL GATE HIT (see Step-3 results below)**
4. **Transposed down:** pair `down_lq`, dual-pack (IQ3_CXS2), tiered
   `op_down`/`op_expert_down`. → **DONE — KILL GATE HIT (see Step-4
   results below)**
5. **Joint λ sweep:** one knob, PPL vs total eff. bpw.

Future options (noted, not in steps 1–5):

**Step-1 results** (Qwen4-35B, combined `--dna --dnp-lq IQ1_S`,
`LLAMA_DNA_CALIB=32`, 3,788 expert `finalize_stats` lines aggregated;
σᵢ = `sd_g·√(1−corrᵢ²)` shrunk toward the expert mean with
`w = nt/(nt+16)`, persisted flag bit 32 in `qwen35-sigma.calib`):

- σᵢ is **heterogeneous**: median expert σᵢ p10/med/p90 =
  **0.134 / 0.172 / 0.220** (p90/p10 = 1.64×); normalized σᵢ/sdᵢ
  p10/p90 = 0.269 / 0.515 (**1.91×**). Not constant×sd — proceed.
- Flip-probability reliability (predicted `1−Φ(|margin|/σᵢ)` vs
  realized flip rate, pooled): bins by `z=(band−|dev|)/σᵢ` track
  monotonically — z∈[0,1): pred 0.288 / real 0.281; z∈[-1,0):
  0.319 / 0.435; z∈[1,2): 0.077 / 0.086 (good); deep-inactive
  z<−2: 0.003 / 0.103 and deep-active z≥2: 0.009 / 0.047
  (underestimates the tails — Gaussian tails are lighter than the
  real residual; expect a widening factor ~1.3–1.5 on σᵢ in Step 2,
  or an empirical reliability table).
- Combined-mode PPL in this diagnostics run: **5.7292** (dense HQ
  5.7229). IQ3_CXS2 note: none of this depends on the LQ quant type —
  σᵢ is computed from paired sums for *any* estimator (IQ1_S here).
  IQ3_CXS2 enters at Step 4 as the transposed-down packing (and
  optionally as the MQ tier: its packed MR4 path already exists for
  dense/sparse down; a gate-MQ tier would need the same packing for
  gate rows, which `llama_dna_pack_mr4_rows` already supports when
  `LLAMA_DNA_MR4` is set).

**Step-2 results** (`LLAMA_DNP_ABLATE=7` posterior recompute: HQ gate
dot iff `|band−|dev|| ≤ Z·W·σᵢ`, corrected units, `W`=σ widening;
loaded `qwen35-sigma.calib`, T=0.3; WikiText-2 4×512, same flags;
eff. bpw = HQshare·4.6 + LQshare·1.5625 + border/evals·4.6):

| Case | PPL | HQ share | border/evals | eff. bpw |
|---|---:|---:|---:|---:|
| border [0.9, 1.1] (ablate=5) | 6.3344 | 20.1% | 1.79% | 2.25 |
| **border [0.8, 1.25] (ablate=5)** | **5.8939** | 29.2% | 3.56% | **2.61** |
| border [0.5, 1.5] (ablate=5) | 6.0565 | 42.9% | 6.41% | 3.16 |
| post Z0.5 W1.4 (ablate=7) | 5.8197 | 51.0% | 7.39% | 3.45 |
| post Z1.0 W1.0 (ablate=7) | 5.9295 | 57.1% | 8.51% | 3.69 |
| post Z1.0 W1.4 (ablate=7) | 6.0589 | 62.3% | 9.24% | 3.88 |
| post Z1.5 W1.4 (ablate=7) | 5.9890 | 68.4% | 9.72% | 4.09 |
| post Z2.0 W1.4 (ablate=7) | 5.7630 | 72.1% | 9.85% | 4.21 |

**Verdict: posterior gate recompute is dominated — stop here.**
At comparable PPL (~5.82–5.89) the fixed window costs 2.61 bpw vs
3.45 bpw posterior (+32%); interpolating the posterior front to
2.61 bpw lands well above 6.3 PPL. The symmetric σᵢ window catches
too much near-boundary mass on *both* sides (51–72% HQ share — a
recompute that flips active also drags HQ up), whereas the fixed
`[lo,hi]×band` window is effectively asymmetric in cost. Run-to-run
noise is ±~0.1–0.25 PPL (non-monotonic Z curve; identical-flag dense
runs quoted 5.7229–5.7578), but the bpw gap is far outside that.
σᵢ itself is not wasted: it remains the right signal where the loss
is additive error, not a boundary flip — Steps 3 (up ladder),
4 (down tier) and the DNA-neutral option below still use it.

**Step-3 results** (up ladder behind `LLAMA_DNP_UP_LADDER=1` +
`LLAMA_DNP_UP_TOL`, borderline [0.8, 1.25] fixed on top; calib built
combined CALIB=64 with paired up sums → `up_sigma` (flag 64),
`up_rms_inact` (128), `mu_sd` (256) in `qwen35-up.calib`; expected
`|Δh|` RMS priors `err_lq = |silu(ĝ)|·σ_u`, `err_mu = mu_sd`;
WikiText-2 4×512, same flags; eff. bpw as in Step 2):

| Case | PPL | HQ/LQ/mu share | eff. bpw |
|---|---:|---|---:|
| ref-baseline (border only) | 6.2423 | 34.0 / 66.0 / 0.0% | 2.74 |
| ref-ablate3 (HQ up inactive) | 5.9546 | 58.7 / 41.3 / 0.0% | 3.34 |
| upladder tol 0.02 | 6.5546 | 48.6 / 49.5 / 1.9% | 3.16 |
| upladder tol 0.05 | 7.4034 | 39.9 / 57.2 / 3.0% | 2.87 |
| upladder tol 0.1 | 8.7592 | 34.9 / 61.7 / 3.4% | 2.72 |
| upladder tol 0.2 | 9.9862 | 34.1 / 62.2 / 3.7% | 2.69 |
| upladder tol 0.4 | 10.8203 | 33.9 / 62.3 / 3.8% | 2.68 |

**Verdict: up ladder is dominated — stop here.** Every ladder point
sits strictly above the baseline front: at tol→0.4 the tier shares
converge to the baseline (2.68 vs 2.74 bpw) yet PPL is 10.82 vs
6.24. The failure is the mu-skip branch: `mu_sd` (std of `h` around
`muᵢ` over BIAS inactive tokens) underestimates the true cost of
skipping the LQ up at route time, so `err_mu ≤ err_lq` fires for
neurons that actually need their LQ estimate. The global mu-skip
reference (`LLAMA_DNP_SKIP_UP_LQ=1`) additionally segfaulted
(exit 139, core dump right after threadpool init) — mu-skip as
currently wired is unsafe independent of the ladder. Prior-based
(HQ-up statistic) `err` estimates are too optimistic vs the
per-token `|silu(ĝ)|·σ_u` error realised at route time. σ_u itself
is measured (expert means 0.09–0.13) and persisted, but a usable
ladder would need the *measured* `|û_LQ|` reorder variant (compute
LQ up first, then decide) — not worth it: `ablate=3` already shows
the whole HQ-up-on-inactive lever is worth only −4.5% PPL at ~50%
HQ share.

**Step-4 results** (down ladder behind `LLAMA_DNP_DOWN_LADDER=1` +
`LLAMA_DNP_DOWN_TOL2`; borderline [0.8, 1.25] fixed on top; loaded
`qwen35-up.calib`; δ-form sparse down `y = c0 + Σ δᵢ·W↓colᵢ`,
`δ = h − mu`; both tiers runtime-packed IQ3_CXS2 @ 3.20 bpw — HQ from
Q4_K_XL down, LQ from IQ1_S down; tier rule HQ iff
`|δᵢ|·σ_down,i > tol2`, `σ_down,i = ||col_HQ − col_LQ||`):

| Case | PPL (2-chunk) | downLQ share | eff. bpw* |
|---|---:|---:|---:|
| ref-baseline-nodown (dense HQ down, 4-chunk) | 6.2423 | — | 2.74 |
| sparse all-HQ tol0 (4-chunk) | 6.5298 | 0% | 2.74 |
| tol 0 | 5.5938 | 0% | 2.79† |
| tol 0.01 | 5.9429 | (high) | 2.79† |
| tol 0.02 | 5.5873 | 93.2% | 2.79† |
| tol 0.05 | 5.9705 | — | 2.79† |
| tol 0.1 | 6.0792 | — | 2.79† |
| tol 0.2 | 6.3317 | 99.9% | 2.79† |
| tol 999 (all LQ) | 6.4501 | 100% | 2.79† |

† eff. bpw identical across tol: both tiers are IQ3_CXS2 blocks
(3.20 bpw), so the tier switch changes *which* block is touched, not
how many bytes. 2-chunk gate/up shares (HQ 36.7% / LQ 63.3% /
border 3.4%) give ≈2.8 by the Step-2 formula; the 4-chunk baseline
convention gives 2.74. 1-chunk diagnostics confirm shares: tol0.02 →
93.2% LQ, tol0.2 → 99.9%, tol999 → 100% (PPL 4.2556 / 4.7451 / 4.7274
vs tol0 4.2878).

**Verdict: down ladder is dominated as a bpw lever — stop here.**
The `|δ|·σ_down` score ranks correctly (tol0.02 at 93% LQ matches
all-HQ quality; the ~7% of neurons above tol0.02 carry the quality),
but quality-at-constant-cost is not the objective: every tol point
costs the same eff. bpw, and `tol→∞` is strictly worse. Sparse
all-HQ down itself is also worse than the dense nodown baseline
(6.5298 vs 6.2423, +4.6%) — IQ3_CXS2 repacking of the down tensor
costs quality before tiering even starts. A bytes-changing variant
(LQ tier at IQ1-class bpw, or zeroing tiny-score δ contributions)
would be a different mechanism; as implemented (equal-bpw tiers),
the lever cannot move PPL-per-bpw. Fixes landed en route: empty-`mu`
defaulting for calib-missing experts (was SIGSEGV in δ-form route),
parallel `pack_down` (lazy pack was ~2.5 cores; now ~11), down-tier
counters (`pred_down_hq/lq`).

**Step-4b results** (true-bpw tiers: HQ sparse down = Q5_K via
`ggml_quantize_chunk` ref path, LQ sparse down = IQ1_S via flat unit
imatrix, MQ reference = IQ3_CXS2 both tiers; env
`LLAMA_DNP_DOWN_HQ_FMT=q5_k|iq3_cxs2`,
`LLAMA_DNP_DOWN_LQ_FMT=iq1_s|iq3_cxs2`; C-only generic accum via ggml
`to_float` per 256-block; WikiText-2 1-chunk, borderline [0.8, 1.25],
`qwen35-up.calib`; gate/up mix ≈ HQ 39.6% / LQ 57.4% / border 3.0% in
all sparse cases; eff. bpw = gate/up part (×⅔) + down tier (×⅓)):

| Case | Down format | PPL | downHQ share | eff. bpw |
|---|---|---:|---:|---:|
| nodown-base (dense HQ down) | Q4_K_XL dense | 4.3421 | — | 3.44 |
| mq-allhq (all CXS2) | IQ3_CXS2 3.20 bpw | 4.5974 | 100% HQ | 2.97 |
| hq-allhq (all Q5_K) | Q5_K 5.50 bpw | 4.7314 | 100% HQ | 3.73 |
| mix tol2 0.02 | Q5_K/IQ1_S | 5.7928 | 7.4% | 2.52 |
| mix tol2 0.1 | Q5_K/IQ1_S | 6.2608 | 0.5% | 2.44 |
| lq-alllq (all IQ1_S) | IQ1_S 1.5625 bpw | 8.5384 | 0% | 2.42 |

**Verdict: tiered sparse down is dominated on both ends — stop.**
(1) Pure Q5_K sparse down is *worse* than dense HQ down (4.7314 vs
4.3421) at *higher* eff. bpw (3.73 vs 3.44): the transposed δ-form
path itself costs quality, and requantizing the already-quantized
Q4_K_XL down source into Q5_K columns doesn't recover it — sparse
Q5_K even loses to sparse CXS2 (4.5974 @ 2.97). (2) Pure IQ1_S
sparse down is catastrophic (8.5384): down-column error at 1.56 bpw
dominates everything; no usable low-bit sparse down exists. (3) Mix
points interpolate but stay dominated by the nodown→MQ front.
Implementation kept behind the env knobs (default HQ=Q5_K/LQ=IQ1_S
when the ladder is on; non-ladder DNA unchanged); sparse-down
experiments remain closed. DNA unit tests
(`test-dna-lifecycle/-context-phase/-nodown/-iq3`, `test-dnp-*`) pass
with the new default tier.

**Step-4c results** (by-active partition behind
`LLAMA_DNP_DOWN_BY_ACTIVE=1`: route records per-neuron tier —
route-active → HQ down tier, route-inactive *computed* (LQ up) →
LQ down tier; overrides the score split; downHQ share 40.3% =
route-active share; 1-chunk, same calib/borderline):

| Case | HQ tier / LQ tier | PPL | eff. bpw |
|---|---|---:|---:|
| byactive CXS2/CXS2 | IQ3_CXS2 / IQ3_CXS2 | 4.4388 | 2.97 |
| byactive Q5_K/CXS2 | Q5_K / IQ3_CXS2 | 4.6925 | 3.20 |
| byactive Q5_K/IQ1_S | Q5_K / IQ1_S | 6.6204 | 2.95 |
| byactive CXS2/IQ1_S | IQ3_CXS2 / IQ1_S | 6.6631 | 2.63 |
| ref dense nodown | dense HQ down | 4.3421 | 3.44 |
| ref all-CXS2 (score tol0) | IQ3_CXS2 all | 4.5974 | 2.97 |
| ref score-mix 0.02 | Q5_K/IQ1_S score | 5.7928 | 2.52 |

**Verdict: by-active works with an MQ-grade inactive tier, fails
with IQ1_S — and adds nothing over dense.** Route-inactive δ's are
small, so MQ (CXS2) columns for them cost ~nothing: byactive
CXS2/CXS2 (4.4388 @ 2.97) matches dense nodown (4.3421 @ 3.44)
within noise and nominally beats all-HQ-CXS2 — but both tiers are
3.20 bpw, so this is the Step-4 equal-bpw situation again: quality
recovered, no bytes saved. With IQ1_S as the inactive tier it is
*worse* than score-mode mixing (6.62–6.66 vs 5.7928): route-inactive
≠ unimportant — inactive neurons still carry large δ (they were
computed via LQ up precisely because δ ≠ 0), so by-active selects
exactly the worst neurons for the bad tier, whereas the
`|δ|·σ_down` score selects for tiny δ. Q5_K vs CXS2 as the active
tier is a wash with IQ1_S below (6.6204 vs 6.6631) and a loss with
CXS2 below (byactive Q5_K/CXS2 4.6925 @ 3.20 vs CXS2/CXS2 4.4388
@ 2.97) — the active-tier problem is the δ-form column
requantization, not bit width, and Q5_K columns of the Q4_K_XL
source are consistently worse than CXS2 columns. Net: no partition
of {dense, Q5_K, CXS2, IQ1_S} × {score, by-active} beats the dense
nodown front; sparse-down line closed.

**Why Q5_K loses to CXS2 despite ~2.3 extra bpw** (mechanism,
verified in code; caveat: 1-chunk noise ±0.7, ordering consistent
across two independent partitions but not ironclad — a packed-tier
vs dequantized-source RMSE comparison would confirm directly):

1. **Error metric.** CXS2 minimizes MSE to the column itself:
   per-16-weight subblock coordinate descent on the scale
   (`dna_iq3_cxs2_subblock_mse_scale`, `ggml-iq3-cxs2.c:78`),
   non-uniform grid {1,3,9,27}×sign — exactly the quantity PPL
   feels, `δᵢ·(col−col̂)`. Q5_K ref path uses heuristic weights
   `av_x+|x|` and a min/max affine fit per 32-block with 6-bit
   block scales/mins (`quantize_row_q5_K_impl`,
   `ggml-quants.c:1793-1803`) — designed for matmul rows against
   activations, not standalone columns.
2. **Double quantization.** Both tiers requantize the already-
   lossy Q4_K_XL down. CXS2's MSE-optimal scale fits the
   dequantized values directly; Q5_K's affine fit re-spreads the
   source error across a min/max range — a second independent
   error term. More bits, more error sources.
3. **Block span.** CXS2: scale per 16 weights, 8 scales per
   160-line. Q5_K: scale+min per 32, 6-bit-quantized within a
   256-block. For a 1952-long heterogeneous column, CXS2's local
   adaptation beats Q5_K's single-range-per-256 fit.

- **DNA-skip combination:** inactive neurons need not touch LQ at
  all — emit the "neutral" value `muᵢ` (δ=0 in down form) instead of
  `silu(ĝ)·û_LQ`. The σᵢ model predicts exactly when the LQ estimate
  is worse than `muᵢ` (`err_LQ > err_mu`); combine with DNA's skip
  path so skipped neurons cost zero gate/up bytes.
- **3 precision levels (LQ/MQ/HQ):** with per-tier σ (σ_LQ from IQ1,
  σ_MQ from IQ3_XXS/CXS2) the ladder is the same rule at two λ
  thresholds: neutral/MQ below, HQ above. The MQ-oracle result above
  (78.5% HQ share, 4.32 eff. bpw) used MQ as a *universal* gate
  estimator; a σᵢ-driven ladder spends MQ bytes only where the LQ
  posterior is genuinely uncertain — that variant is still open.
