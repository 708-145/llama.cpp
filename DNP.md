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
