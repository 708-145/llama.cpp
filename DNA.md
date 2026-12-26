# DNA - Dynamic Neuron Activation

## Key idea

For each layer's MLP, use an approximated gate projection to decide which neurons are active.  
Compute the active neurons' gate/up/down in full precision, and replace silent neurons with their calibrated bias contribution.  
Compute the down projection only for active neurons (delta form) on the transposed matrix, with blocking and skipping.  
Use CPU-first design and implementation approach. Use CPU flexibility and SIMD parallelism.  

By default, DNA prepares a sparse transposed down matrix during calibration.
`--dna --nodown` skips that preparation and instead reconstructs the hidden
activation vector (active values plus calibrated `mu` for silent neurons) before
using the ordinary full down-projection matrix. This retains DNA routing for
gate/up while trading away down-projection skipping. `--nodown` has no effect
unless `--dna` is enabled.

## Core principles

1. **Per-neuron bias.** A neuron's gate pre-activation idles at a neuron-specific median (typically 0.7–2.1 std from 0). down_input median is near 0 because the symmetric up projection hides the offset. Bias holds 31–55% of down_input energy — ignoring it is not an option.

2. **Two-sided dead zone on gate deviation.** Silence is defined by distance from the per-neuron bias, not by raw gate magnitude. A neuron is silent when |z| < threshold where z = (g - median) / std (or a cheap proxy). Both large-positive and large-negative deviations are active. One-sided rules (only z > 0) fail end-to-end.

3. **Selection by distance-from-bias.** Select active neurons by |s - b| (deviation of SiLU(gate) from bias contribution), not by raw |gate| or |gate_approx|. Distance-from-bias selection + bias fill beats magnitude selection + zero fill by 15–22x in KL.

4. **Bias fill (mu[i], c0).** For silent neurons, h[i] = silu(g[i]) * u[i] is replaced by its calibration mean mu[i]. Precompute c0 = Wdown @ mu once per layer. Down projection: y = c0 + sum_active Wdown[:, i] * (h[i] - mu[i]). The delta form is exact: silent neurons contribute mu[i] (folded into c0); active neurons contribute their true h[i].

5. **Gate estimate is a router only.** The approximate gate (XOR sign scheme) is used only to decide silent vs active. It is never reused as the actual gate value — active neurons always get full-precision gate/up.

6. **Online calibration during llama execution, zero interface change.** Calibration runs inside normal inference with no model-file or interface changes:
   - **Collection mode (first N tokens / first pass):** every gate tensor that is computed for the first time is also packed into the binary gate predictor (`Sw` sign bits + per-block `aw` scales) on the fly, while simultaneously recording per-neuron gate statistics (`med`, `sd`, `b`) and the SwiGLU bias moments (`mu[i]` = mean h[i] when silent). No separate calibration script or precomputed npz is needed.
   - **Prediction mode (after collection):** once per-layer statistics are sufficient, the estimator and dead zone switch to using the calibrated values, and inference speeds up via active-neuron skipping. Collection can be re-triggered or frozen via a runtime flag.
   - **No interface impact:** model files, GGUF format, CLI args, and API surface are unchanged — calibration data lives in runtime memory alongside the existing K/V cache.

## Implementation

### Calibration (per layer, once)

For each gate neuron i:

1. Per-neuron bias statistics (from cached activations, ~10k tokens):
   - med[i] = median of gate_raw[i] over calibration tokens
   - sd[i] = std of gate_raw[i] over calibration tokens
   - b[i] = silu(med[i]) — the bias contribution to SwiGLU output
   - mu[i] = E[h[i] | silent] — mean SwiGLU output of neuron i when it is silent (computed with the same dead-zone rule used at inference)
   - c0 = Wdown @ mu — all-silent residual bias vector (n_embd), precomputed once per layer

2. Gate weight packing (for the XOR estimator):
   - For each gate row i, in blocks of B = 32 (B = 8 gives better quality):
     - Sw[i]: K bits, bit = (w >= 0), stored as K/32 uint32 per row
     - aw[i][b]: per-block scale, fp16 = mean(|w|) over the block (mean-abs is L2-optimal for a sign code; do not use block max — it inflates small weights)

   Cost: 1 + 16/B bits per weight (1.5 bpw at B=32, 3 bpw at B=8). Full-precision gate/up/down stay in memory unchanged.
   Optional: Encode fp16 as 3bit select for 5bit exponent + 3 bit mantissa into 6 bit. 1 + 6/B is 1.375 bpw at B=16.

### Online inference (per token, per layer)

1. Gate estimate (router signal only):
   - Quantize input x (after FFN norm) once per token:
     - Sx: K bits, bit = (x >= 0)
     - ax[b]: mean(|x|) per block of B
   - Per row i, per block b:
     agree = B - 2 * popcount(Sw[i][b] XOR Sx[b])   // sum of sign(w)*sign(x), range [-B, B]
     g~[i] += aw[i][b] * ax[b] * agree
   - g~[i] is used ONLY to decide silent vs active. Never reused as the actual gate value.
   - XOR + popcount = one op per 32 weights (AVX2 / AVX-512 VPOPCNT / NEON cnt). Memory traffic ~1/10 of f16 gate.
   - If estimator error is too high, first try 2-bit x (sign + large flag) or B = 8.

2. Dead zone (two-sided, bias-relative):
   - Per layer and token: m = mean_i |g~[i]| (one extra reduction), or calibrated per-layer constant.
   - silent[i] = |g~[i] - bias_proxy[i]| < T * m   // band around per-neuron bias
   - active[i] = !silent[i]                          // large positive OR large negative deviation
   - bias_proxy[i] is a cheap proxy for med[i] (e.g., per-row median of g~, or the calibrated med[i] itself).
   - Sweep T in {0.25, 0.5, 0.75, 1.0}; look for the knee. Floor: keep at least 2% active per layer.
   - Optional decode prior: active[i] |= prior_active[i] from previous token (exp11).

3. Active-neuron computation (full precision, delta down projection):
   For each active i:
   - g[i] = full-precision dot(Wgate[i], x)
   - u[i] = full-precision dot(Wup[i], x)
   - h[i] = silu(g[i]) * u[i]
   - d[i] = h[i] - mu[i]   // delta over silent baseline

   Down projection (transposed matrix, column i contiguous):
   y = c0 + sum_{i in active} Wdown[:, i] * (h[i] - mu[i])

   - c0 added once per layer (one vector add).
   - Axpy-style: for each active column i, add (h[i] - mu[i]) * Wdown[:, i] onto y.
   - Stripes of 16 columns; per-thread partial residual vectors summed at the end.

4. Optional sign-conditioned bias (only if calibration shows a gain):
   - mu_p[i], mu_n[i] = mean h[i] when silent with g~ > 0 / g~ < 0.
   - Build c0 from mu_n. For silent neurons with g~ > 0 add Wdown[:, i] * (mu_p[i] - mu_n[i]).
   - Restrict to a precomputed list of biased neurons (top ~1%).

## Validation plan (in order)

1. Collect offline information and analyze collected data.  
2. Check prediction quality and adjust deadzone size.  
3. Measure end-to-end perplexity and KL on a text set (wikipedia).  



## Implementation status (CPU, llama.cpp)

Code: `src/llama-dna.{h,cpp}` (state, calibration, kernels), hooks in `llm_graph_context::build_ffn` (`src/llama-graph.cpp`) and `llama_context` (`src/llama-context.cpp`). The CPU backend exports `ggml_get_type_traits_cpu` through `ggml_backend_reg_get_proc_address` so the active rows use the native quantized dot products.

## Predictor selection (`--dnapred`)

The neuron-activity predictor is a quant type: `--dnapred <ggml-type>` (default
`iq4_xs`) re-quantizes the dequantized gate rows into that type
(`ggml_get_type_traits(type)->from_float_ref`) and routes with the native CPU
`vec_dot` kernel (`get_traits(type)->vec_dot` against `vec_dot_type`-quantized
activations). The dead zone, `med_est`/`band`, and `mu` are unchanged. The
default mode also uses `c0` and the delta down projection; `--nodown` instead
uses the regular down matrix.

- `--dnapred` implies `--dna`; `LLAMA_DNA_PRED` is the env override, CLI wins.
- Predictor types need a CPU `vec_dot`, `n_embd % blck_size(type) == 0`, and an
  activation `from_float`. `iq3_xxs`, `iq2_xs`, `iq1_m`, and `iq1_s` are packed
  with `ggml_quantize_chunk` and a flat, unit-weight imatrix; other types need
  `from_float_ref` (so `iq2_xxs` and `iq2_s` remain unsupported).
- Predictor storage is `type_sizef(type)` bpw: `iq4_xs` 4.25, `iq3_xxs` 3.0625,
  `iq2_xs` 2.3125, `iq1_m` 1.75, `iq1_s` 1.5625, and `q8_0` 8.5. These are
  storage rates, not a predictor speed or quality comparison; routing still
  performs CPU dot products (`route` ms/token is reported in verbose stats).
- The XOR sign predictor (`--dnapred xor`, `LLAMA_DNA_BLOCK`) was removed: its
  `corr(g,g~) ≈ 0.58` is not competitive with any quant predictor even after the
  `mean|g~|` mis-scaling, and its block-scale code dominated `llama-dna.cpp` for
  no quality benefit. Use `--dnapred iq4_xs` (default) instead.

## Non-SwiGLU and MoE (Restriction 2, lifted)

Dense FFNs now accept any *linear* gate activation with a parallel gate:
`LLM_FFN_SILU` (SiLU), `LLM_FFN_GELU` (GeGLU, tanh approximation, exactly
`ggml_vec_gelu_f32`), `LLM_FFN_GELU_ERF`, and `LLM_FFN_RELU`. The activation is
carried in `llama_dna_layer::act` and used identically in `op_observe` (bias
phase `h = act(g)·u`) and `op_route` (`delta = act(g)·u - mu`).

MoE support covers the standard top-k MoE path in `build_moe_ffn` when the
routed expert weights are CPU-readable and the graph does not use one of the
unsupported features listed below:

- Shared expert (if present): a normal `build_ffn` with a linear activation, so
  the dense GELU/SiLU hook above already covers it.
- Routed experts: one `llama_dna_layer` per expert, created in
  `llama_dna::get_moe_expert` from the `gate_up_exps` ([n_embd, 2·n_ff, n_expert]
  PAR split) or separate `gate_exps`/`up_exps` tensors plus `down_exps`.
  State is keyed by both the `down_exps` tensor and expert index; every expert
  has its own predictor, calibration statistics, `med_est`/`band`/`mu`/`c0`,
  and, unless `--nodown` is set, IQ3_CXS2 down blocks and scales.
- Calibration: the dense MoE path runs in STATS/BIAS phases and
  `op_expert_observe` (x, gate out, up out, selected_experts) records
  only the routed tokens for each expert. A layer keeps using the dense MoE
  path until all its experts have completed calibration; an expert that is
  already calibrated is no longer observed while the other experts finish.
- Prediction by default: `op_expert_route` computes per-expert deltas
  `[n_ff, n_expert_used, n_tokens]` for the selected experts, and
  `op_expert_down` returns `y = sum_s w[s]·(D[e_s] @ delta[:,s] + c0[e_s])`.
  The router weights `w` are the already-normalized `weights` from `build_moe_ffn`
  (norm_w / w_scale already applied), so the outer `weights` multiply and
  ordinary expert-slot aggregation are skipped on this path.
- Prediction with `--nodown`: `op_expert_route` reconstructs each selected
  expert's hidden activation using `mu` for silent neurons; the regular indexed
  down matmul and normal router-weighted expert aggregation are used. No sparse
  down matrix is prepared.
- Supported MoE activations are SILU, GELU (tanh approximation), and RELU.
- Rejected (still dense): expert biases/scales, `weight_before_ffn` (LLAMA4),
  MoE-cache paths, `post_exp_norm`, `act_scales`, LoRA, rotated experts,
  swiglu_clamp, architectures with amax expert scaling, and activations not
  supported by the MoE graph path (including GELU_ERF, SWIGLU_OAI_MOE, SITU,
  GEGLU, REGLU, and RELU_SQR without gate).

### Hyperparameters (current)

| name | where | default | meaning |
|---|---|---|---|
| predictor quant | `--dnapred` / `LLAMA_DNA_PRED` | `iq4_xs` | any ggml type name (any quant) |
| dead zone half-width | `LLAMA_DNA_T` | 0.5 | `band = T * m_est` (zmode 0) or `T * sd_est[i]` (zmode 1) |
| calibration tokens/phase | `LLAMA_DNA_CALIB` | 256 | two phases: gate stats, then silent bias `mu` |
| min active floor | `LLAMA_DNA_MIN_ACTIVE` | 0.02 | band shrink at end of bias phase if active fraction is lower |
| batch limit | `LLAMA_DNA_MAX_BATCH` | 32 | larger ubatches use dense FFN |
| band basis | `LLAMA_DNA_ZMODE` | 0 | 0: per-layer mean, 1: per-neuron std |

Bias handling: `med_est`/`band` are fixed after the stats phase. In the default
mode, `mu`/`c0` and the IQ3_CXS2 down blocks/scales are fixed after the bias
phase. With `--nodown`, the phase still calibrates `mu` but skips `c0` and
sparse down preparation. There is no re-calibration after PREDICT starts.

### Perplexity results (Qwen3-0.6B-Q6_K, wikitext-2 test, `-c 512 --chunks 4 -t 8 --fit off`,
`LLAMA_DNA_MAX_BATCH=512`, `LLAMA_GRAPH_REUSE_DISABLE=1`, `n_calib=256`)

Dense baseline: `PPL = 19.1537 ± 2.07814` (chunks [1]12.5071,[2]17.8739,[3]18.2390,[4]19.1537).

Predictor quality (`corr(g, g~)`, per-layer mean over calibration):

| predictor | bpw | corr | mean |g~| |
|---|---|---|---|---|
| xor | 1.50 | 0.58 | — |
| iq4_xs | 4.25 | 0.997 | matches true sd |
| q8_0 | 8.50 | 0.999 | matches true sd |

End-to-end perplexity (final estimate over 4 chunks; calibration tokens are the first
512 of chunk 1; layer 27 never leaves calibration in perplexity because its ubatch is
1 token, so 27/28 layers predict — see constraint note below):

| pred | T | active % (mean) | PPL | Δ vs dense |
|---|---|---|---|---|
| xor | 0.5 | ~62 | 31.9262 ± 3.42903 | +67% |
| xor | 1.0 | ~22 | 100.3747 ± 11.11852 | +424% |
| xor | 2.0 | ~1 | 2781.5180 ± 333.04977 | +14426% |
| iq4_xs | 0.5 | ~41 | 44.1554 ± 4.97838 | +131% |
| iq4_xs | 1.0 | ~14 | 260.4509 ± 31.67293 | +1260% |
| iq4_xs | 2.0 | ~1 | 1882.5700 ± 249.58446 | +9729% |
| q8_0 | 0.5 | ~41 | 44.7044 ± 5.04597 | +133% |
| q8_0 | 1.0 | ~14 | 251.2477 ± 30.41226 | +1212% |
| q8_0 | 2.0 | ~1 | 1868.0688 ± 249.34419 | +9654% |

Takeaway: the quant predictors are near-exact routers (`corr ≈ 1.0`), so the
*selection* is no longer the bottleneck — the dead zone itself is. At equal `T`
the quant predictors silence *more* neurons (because `g~` is accurate, `|g~-med|`
exceeds the band more often) and lose *more* perplexity: the bias-fill
approximation is what costs quality, not routing error. In `zmode 0`,
`band = T * mean|g~|` is scale-sensitive: for the quant predictors `mean|g~| ≈
mean|g|` (≈ 3× the XOR estimate's 0.2–0.9), so the same `T` gives a wider band in
absolute terms but a tighter one relative to the gate distribution, silencing
neurons whose true `h[i]` deviates far from `mu[i]`. `zmode 1` (`T * sd_est[i]`)
is scale-free and should be compared before drawing conclusions about predictors.
At `T=2.0` the active fraction collapses to ~1% and perplexity explodes for all
predictors — the bias floor holds only ~30% of `h` energy at that sparsity.

### Perplexity results (Gemma-4-E2B-IQ3_XXS, `-c 512 --chunks 4 -t 4 --fit off`,
`LLAMA_DNA_MAX_BATCH=512`, `LLAMA_GRAPH_REUSE_DISABLE=1`, `n_calib=4096`, `--dnapred iq4_xs`)

All runs: `-t 4`, 2-minute cooldowns between CPU-intensive runs (see "Running perplexity sweeps").

Dense baseline: `PPL = 98.5901 ± 15.41499` (chunks [1]43.0294,[2]94.6609,[3]83.8523,[4]98.5901).

Calibration note — the table below mixes two different regimes and must be read
with the per-layer phase counters:

- `n_calib=256` (4 chunks × 512): layers 0–33 finalize at `n_tok=514`, layer 34
  stays `phase 0` (513 tokens, 1-token ubatch). 34/35 layers **do predict** on
  chunks 2–4 (`1024 tokens predicted` per layer at T=0.5). The T=0.5 point
  (`PPL = 128.2535 ± 16.79535`, ~42% active, `energy(bias) ≈ 1–25%`) is a *real*
  DNA loss vs dense 98.5901. The `n_calib=256` T=0.1 point (`86.2342 ± 12.87773`,
  88% active, `energy(bias) ≈ 0.2–6%`) is *below* dense — inside the chunk noise
  (dense chunks span 43.03–98.59) and confounded by the 514-token calibration sample
  (`mean|g~|` spans 0.19–2.98 across layers).
- `n_calib=4096` with 4 chunks: **no layer reaches PREDICT** (`phase 0, 1538
  calibration tokens` for layers 0–33, `phase 0, 513` for layer 34). The
  `PPL = 98.3143 ± 15.33638` for T=0.1/T=0.5 (zmode 0 and zmode 1, all
  four) is just the dense value — DNA was calibrated only, never used.
  Those rows are **invalid** for any T comparison.
  The T=0.0 firewall (`active = 100%`, `energy(bias) = 0.0%`, `PPL = 98.4483 ±
  15.41153`) confirms the MoE delta/c0 path is dense-exact, but it is *not*
  evidence that DNA at T>0 is dense-neutral.
- `n_calib=512, T=0.5, 8 chunks, -t 2` (today, per-layer finalize fix — see
  below): all 35 layers now **reach PREDICT** — 3072 predicted tokens for
  layers 0–33 (48% active mean), 1024 for layer 34 (44.4% active). Active
  mean ≈ **43.3%**, `energy(bias) ≈ 10–25%` of `h`. Full run `Final estimate:
  PPL = 164.1809 ± 14.80054` (not comparable to the 4-chunk dense `98.5901`;
  the per-chunk values drift upward over the 8-chunk corpus, and chunks 5–8
  are the DNA-predicted ones).

Remeasured 8-chunk dense baseline: `PPL = 131.3753 ± 14.19330`
(chunks [1]43.0294,[2]94.6609,[3]83.8523,[4]98.5901,[5]103.6114,
[6]111.3037,[7]124.4560,[8]131.3753).

For a like-for-like comparison, the cumulative estimates give a PPL over chunks
4–8 of **171.99** for the dense baseline and **191.27** for DNA (+11.21%).
For equal-sized chunks, this is recovered in log space as
`exp((8 ln PPL[8] - 3 ln PPL[3]) / 5)`. These are point estimates; the
chunk-4–8 uncertainty cannot be recovered from the cumulative estimates alone.
As a reference for the prediction-on chunks 5–8, the dense baseline is **175.06**
(point estimate), recovered as `exp((8 ln PPL[8] - 4 ln PPL[4]) / 4)`.

| T | n_calib | chunks | active % (mean) | PPL | Δ vs dense |
|---|---|---|---|---|---|
| dense reference | — | 5–8 | 100 | 175.06 (point estimate) | — |
| 0.5 | 512 | 1–8 (prediction on for 5–8) | ~43 (chunks 5–8) | 191.27 (point estimate) | +9.26% |
| 0.0 | 256 | 4 | 100 | 98.4483 ± 15.41153 | −0.14% |
| 0.1 | 256 | 4 | ~88 | 86.2342 ± 12.87773 | −12.5% (noise, see above) |
| 0.5 | 256 | 4 | ~42 | 128.2535 ± 16.79535 | +30.1% (real loss) |

#### Matched predictor sweep

Fresh matched runs used `/home/tobiulla/sandbox/gemma-4-E2B-it-UD-IQ3_XXS.gguf`,
the Wikitext-2 test text, and `-c 512 --chunks 8 -t 4 -b 512 -ub 512
--fit off`. DNA runs used `LLAMA_DNA_MAX_BATCH=512`,
`LLAMA_DNA_T=0.5`, `LLAMA_DNA_CALIB=512`, `LLAMA_DNA_MIN_ACTIVE=0.02`,
`LLAMA_DNA_ZMODE=0`, and `LLAMA_GRAPH_REUSE_DISABLE=1`. All predictors used
the flat, unit-weight imatrix. Each run used `llama-perplexity`; dense and
DNA were run sequentially with two-minute cooldowns.

Prediction is enabled for the comparison subset, chunks 5–8. Its PPL is
recovered from the cumulative estimates as
`exp((8 ln PPL[8] - 4 ln PPL[4]) / 4)`. The fresh dense run gives
**147.80** for chunks 5–8. All predictor runs use this same dense reference:

| predictor | storage (bpw) | mean corr(g, g~) | mean active | PPL[4] | PPL[8] ± evaluator | chunks 5–8 PPL | Δ vs dense |
|---|---:|---:|---:|---:|---:|---:|---:|
| dense reference | — | — | — | 141.2573 | 144.4914 ± 15.21532 | 147.80 | — |
| iq4_xs | 4.25 | 0.997 | 44.15% | 163.1431 | 176.1648 ± 16.49874 | 190.23 | +28.71% |
| iq3_xxs | 3.0625 | 1.000 | 44.13% | 161.8566 | 177.5620 ± 16.67840 | 194.79 | +31.79% |
| iq2_xs | 2.3125 | 0.963 | 44.61% | 168.4904 | 176.4118 ± 16.68311 | 184.71 | +24.97% |
| iq1_m | 1.75 | 0.901 | 45.43% | 160.6955 | 173.0204 ± 16.16980 | 186.29 | +26.04% |
| iq1_s | 1.5625 | 0.887 | 45.19% | 157.7721 | 171.4597 ± 16.02865 | 186.33 | +26.07% |

Per-chunk equal-sized PPL estimates, recovered from cumulative estimates with
`PPL_chunk[k] = exp(k ln PPL_cumulative[k] - (k-1) ln PPL_cumulative[k-1])`
(for chunk 1, use `PPL_cumulative[1]`):

| run | chunk 1 | chunk 2 | chunk 3 | chunk 4 | chunk 5 | chunk 6 | chunk 7 | chunk 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dense | 52.3260 | 235.5361 | 126.5751 | 255.2232 | 92.3954 | 205.4824 | 172.8485 | 145.4124 |
| iq4_xs | 52.7934 | 237.0250 | 200.1676 | 282.8182 | 109.9648 | 252.3768 | 243.7602 | 193.5585 |
| iq3_xxs | 52.7934 | 237.0250 | 202.5666 | 270.7573 | 114.4603 | 268.8418 | 233.2078 | 200.6244 |
| iq2_xs | 52.7934 | 237.0250 | 183.8847 | 350.2527 | 107.5262 | 272.4346 | 211.3944 | 187.9534 |
| iq1_m | 52.7934 | 237.0250 | 192.9471 | 276.1869 | 103.8168 | 253.5732 | 213.2806 | 214.5069 |
| iq1_s | 52.7934 | 237.0250 | 199.5823 | 248.0991 | 102.5334 | 261.1640 | 234.2049 | 192.2210 |

These are point estimates derived from cumulative PPL, not independent
per-chunk evaluations. The chunks 5–8 uncertainty cannot be recovered from
the cumulative estimates alone. In this fresh matched sweep, all five
predictors have higher chunks 5–8 PPL than dense (+24.97% to +31.79%).
This is a quality comparison, not a speedup measurement; setup-inclusive
wall times are not steady-state throughput measurements. The fresh dense
PPL[8] (144.4914) differs from the earlier 8-chunk dense result above
(131.3753), so results from those runs should not be combined.


Takeaway: at `n_calib` that fits inside the corpus (256 ⇒ 512 calibration tokens,
predicting on chunks 2–4), DNA **does lose** perplexity vs dense on Gemma
(+30% at T=0.5, within noise at T=0.1). The loss is the bias-fill approximation
(`energy(bias) ≈ 1–25%` of `h` at T=0.5), not DNA activation. The default MoE bias computation (`mu`, `c0`, per-expert IQ3_CXS2 down blocks,
weighted `op_expert_down`) matches
`DNA.md` principles 1–4: `c0 = W_down·mu + down_b`,
`y = c0 + Σ_active (down_s·W_down[:,i])·(h[i] - mu[i])`, with GeGLU/SiLU/GELU_ERF/RELU
activations honored via `act`.
The bug that was fixed for this is the global phase barrier:
`llama_dna::update()` previously required *every* layer to reach `n_calib` in
the same phase; the 1-token-ubatch layer (34) never does, so no layer ever
left phase STATS/BIAS. Layers now finalize independently (average out in the
`print_stats` — layers 0–33 can reach phase 1 at their own pace).

## Enable / disable

DNA is controlled by `--dna` (general setting, `common/arg.cpp`, env `LLAMA_ARG_DNA`) and the booleans flow `common_params.dna` → `mparams` (`common_model_params_to_llama`) and `cparams.dna` (`common_context_params_to_llama`). The runtime enablement now checks `cparams.dna` (`src/llama-context.cpp`), not an env var. Per-layer checks remain in `llama_dna::get_layer()` (`src/llama-dna.cpp:525`) and `llama_dna_row_is_readable()` (`src/llama-dna.cpp:278).

When `--dna` is set, the CLI forces the load defaults DNA needs and will error if they were overridden explicitly:

- `--load-mode=mmap` (or `mmap+mlock`); if a device demotes mmap→none, that's now a hard error (`src/llama-model.cpp:1700`), matching `llama-model-loader.cpp:917` for unsupported platforms
- `--no-repack` (i.e. `use_extra_bufts=false`)

| switch | default | effect |
|---|---|---|
| `--dna` / `LLAMA_ARG_DNA` | off | enable DNA for dense SwiGLU FFNs whose weights are in plain host memory (no biases, no LoRA, no repacked buffers) |
| `--no-dna` | — | explicitly disable DNA |
| `--nodown` | off | with DNA, use the regular full down-projection matrix and skip sparse down preparation; ignored when DNA is off |

With `--nodown`, calibration still learns the silent-neuron mean `mu`; the
prediction router writes `mu` for silent neurons and the computed activation
for active neurons. Dense FFNs then use the normal down matmul, and supported
MoE FFNs use the normal indexed down matmul followed by regular router-weighted
aggregation. This mode avoids building `c0` and the transposed/sparse down
weights, but performs the full down projection for every neuron.

| tuning variable | default | meaning |
|---|---|---|
| `LLAMA_DNA_T` | 0.5 | dead zone half-width T |
| `LLAMA_DNA_ZMODE` | 0 | 0: band = T * mean(abs(g~)) per layer, 1: band = T * std(g~) per neuron |
| `LLAMA_DNA_BLOCK` | 32 | estimator block size B (8, 16, 32, 64) |
| `LLAMA_DNA_CALIB` | 256 | tokens per calibration phase (two phases: gate statistics, then silent bias mu) |
| `LLAMA_DNA_MIN_ACTIVE` | 0.02 | floor on the active fraction, the band is shrunk at the end of calibration if needed |
| `LLAMA_DNA_MAX_BATCH` | 32 | ubatches larger than this use the dense FFN after calibration (set to 512 to evaluate perplexity with DNA) |
| `LLAMA_DNA_VERBOSE` | 0 | print per-layer active fraction and kernel times when the context is freed |
| `LLAMA_DNA_PRED` | `xor` | predictor override ("xor" or ggml type name, e.g. `iq4_xs`); CLI `--dnapred` wins |

## Usage / How to run

```bash
# Enable DNA; per-turn stats print server-side at the end of each slot completion.
# NOTE: the common CLI sets log verbosity to ERROR by default, so you must raise it
# with -lv 3 (INFO) or -lv 2 (WARN) to see DNA startup and per-turn stats.
./llama-cli --dna -m model-f32.gguf -p "hello world" -lv 3

# Keep DNA gate/up routing but use the regular full down projection
./llama-cli --dna --nodown -m model-f32.gguf -p "hello world" -lv 3

# DNA disabled (default)
./llama-cli -m model-f32.gguf -p "hello world"
```

The common CLI (`tools/cli/`) sets `params.verbosity = LOG_LEVEL_ERROR` by default
(`tools/cli/cli.cpp:36`). The common log callback maps llama `INFO` to verbosity
`TRACE` (4), which is above the `ERROR` threshold (1), so `LLAMA_LOG_INFO` lines —
including the "DNA enabled" startup and calibration messages — are suppressed
unless `-lv 3` (INFO) is given. To keep DNA visible without `-lv 3`, the startup,
packed-gate, stats, bias, and per-layer prediction lines are emitted at
`LLAMA_LOG_ERROR`, following the `print_turn_stats` precedent.

Per-turn stats (server-side, after each completed turn), printed from
`server_slot::print_timings()` in `tools/server/server-context.cpp`:

```
DNA on (30/30 layers) — calibration 6/8192 (stats 30, bias 0)
DNA on (30/30 layers) — prediction: 33 tokens, active min 63.7% avg 68.9% max 72.5%
```

- calibration shows slowest-layer progress over the two phases (`2 * LLAMA_DNA_CALIB` tokens total),
  with per-phase layer counts
- prediction shows cumulative predicted tokens and per-layer active-fraction min/avg/max

Per-layer stats are also printed at context destruction (only when `LLAMA_DNA_VERBOSE=1`):

```
DNA: layer  3: 12345 tokens predicted, active = 12.5%, per token: observe 0.001 ms, route 0.004 ms, down 0.003 ms
```

- `active = 12.5%` is the fraction of FFN neurons actually computed — lower means more compute saved.
- Calibration messages are logged at error level so they survive the default ERROR verbosity (see above).
- With `LLAMA_DNA_T=0` every neuron is active and the output equals the dense FFN (checked: identical perplexity on F16 and Q4_0 test models).

DNA only takes effect on layers that pass all of these checks (enforced in `llm_graph_context::build_ffn` and `llama_dna_layer::get_layer`):

- Dense FFN with a linear gate activation (`type_gate == LLM_FFN_PAR` and `type_op` ∈ {SILU, GELU, GELU_ERF, RELU}); routed MoE supports SILU/GELU/RELU on the standard top-k path — see "Non-SwiGLU and MoE" above.
- Weights in plain host memory (buffer name `"CPU"` or `"CPU_Mapped"`; repacked extra buffers rejected)
- Weight type F32 or convertible via `ggml_get_type_traits(type)->to_float`
- Affine terms **supported** (Restrictions 3, 4 lifted): `up_b`/`gate_b`/`down_b` and `up_s`/`gate_s`/`down_s` are copied into the layer at `get_layer` time and reproduced in dense order — `(W·x + b)·s` for gate/up in `op_route`, `(W_down·h + down_b)·down_s` for the down projection (folded into `c0` and the IQ3_CXS2 down blocks). Each must be a readable host tensor with the right shape (`gate_b`/`up_b` `{n_ff}`, `down_b` `{n_embd}`, `*_s` `{1}`); otherwise the layer is rejected.
- No LoRA on gate/up/down
- Activations: any type via graph-level cast (Restriction 7 lifted) — non-F32 `cur` is `ggml_cast` to F32 before the DNA ops (`dna_x_f32`); the kernels always see F32. 2D tensor required (`cur->ne[2] == 1 && cur->ne[3] == 1`).
- Batch size ≤ `LLAMA_DNA_MAX_BATCH` (default 32); larger batches fall back to dense FFN

Note: quantized GGUF models (e.g. Q4_0, IQ4_XS, Q6_K) work with DNA — repack is prevented in DNA mode (`DNA mode: preventing repack for quant weights …` logged at INFO in `common_param` post-parse; explicit `--repack` + `--dna` is a hard error, matching the `--load-mode` override handling). Per-tensor scales alone do not reject a layer. The quant gate/up weights run through the native CPU `vec_dot` kernels (no F32 dequant in the per-token path); `W_down` is dequantized once to a transposed F16 copy during calibration. Repacked extra buffers are still rejected per-layer (`llama_dna_row_is_readable`) as a safety net, but with `--no-repack` forced they never occur in DNA mode.

### Running perplexity sweeps (WSL / `setsid` shell)

Perplexity runs under `setsid bash run_*.sh` survive the tool-call timeout and are
re-parented to PID 1's relay (`Relay(27448)`, root). Two traps burned an afternoon:

1. **`pkill -f run_sweep_tmp` matches the *bash*, not the binary.** The child is
   `llama-perplexity -m … --dnapred iq4_xs` — the pattern `run_sweep` does not
   appear in its cmdline. Kill by PID (`kill -9 <pid>`), and confirm which
   process is which first: `cat /proc/<pid>/cmdline | tr '\0' ' '` shows the
   full argv (model, `--chunks`, `-t`), so you can tell the T=0.0 firewall run
   from the T=0.1/0.2 points. `pkill -f llama-perplexity` also matches — use it,
   not `run_*`.
2. **Over-heating.** `-t 8` + two overlapping runs (orphan + new) pinned the CPU
   at >500% and the box overheated. Keep `-t 4` (≈ 200–250% CPU) and insert a
   **2-minute `sleep 120`** between successive `llama-perplexity` invocations so
   the CPU can cool. One process at a time.

Unset-graph-reuse is also required on the Gemma runs: `LLAMA_GRAPH_REUSE_DISABLE=1`
(the DNA graph topology changes at phase boundaries; perplexity over 512-token
chunks reuses graphs across ubatches otherwise).


### The `no_alloc` / `--fit` footgun (root cause)

`llama_model_params.no_alloc` (`common/common.h:784`, default `false`) is **not** set by any
CLI flag. It flows unchanged through `common_model_params_to_llama()` (`common/common.cpp:1719`)
→ `common_model_load()` → `llama_model_load_from_file()`.

The trap: **`--fit` is on by default** (`common/common.h:497: bool fit_params = true;`).
Before the real model is loaded, `common_init_result` calls `common_fit_apply()`
(`common/common.cpp:1281`), which runs `common_fit_params()` → `common_params_fit_impl()`
(`common/fit.cpp:980`), which measures memory via

```cpp
// common/fit.cpp:70-72 (also :178-180 in common_fit_measure)
llama_model_params mparams_copy = *mparams;
mparams_copy.no_alloc  = true;
mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;
```

This is a *probe-only metadata pass* to estimate device memory. **But** the real inference
model is then loaded with the *original* `mparams` — and, crucially, the probe itself creates
a `llama_context` (`llama_init_from_model`, `fit.cpp:79`) whose constructor
(`llama_context()`, `src/llama-context.cpp:618-624`) evaluates

```cpp
if (const char * env = getenv("LLAMA_DNA"); env && atoi(env) != 0) {
    if (model.no_alloc()) {
        LLAMA_LOG_ERROR("%s: DNA requested via LLAMA_DNA but model is in no_alloc mode, DNA disabled\n", __func__);
    } else {
        dna = std::make_unique<llama_dna>(...);
    }
}
```

For the **probe** model this fires with `no_alloc == true`, so DNA is disabled **for every
probe context**, and the error is printed — even though the real model (loaded next with
`no_alloc == false`) would have worked. That is exactly the symptom:

```
Loading model... |0.00.382.135 E llama_context: DNA requested via LLAMA_DNA but model is in
no_alloc mode, DNA disabled
```

**Why `model.no_alloc()` is the wrong gate.** The `no_alloc` flag is a global, coarse
"metadata-only" marker plumbed through `LlamaFastSearch` — it is not a per-weight property.
DNA's real requirements are *per-tensor*: plain host memory, exact buffer name `"CPU"` /
`"CPU_Mapped"`, valid `w->data` pointer. Those are already enforced per layer by
`llama_dna_row_is_readable()` (`src/llama-dna.cpp:278-288`), which checks
`w->data`, `w->buffer`, `ggml_backend_buffer_is_host()` and the buffer name.

**Fix.** The whole-model `model.no_alloc()` gate was removed from `src/llama-context.cpp:618-624`:
DNA is now always created when `LLAMA_DNA != 0`; per-layer readability checks in
`llama_dna::get_layer()` (`src/llama-dna.cpp:525`) reject genuinely metadata-only loads
(same `LLAMA_LOG_ERROR` path, per layer). No other code depends on the model-level `no_alloc`
gate for DNA.

**Workarounds (without the fix):**

```bash
# 1) Disable the fit probe entirely (cleanest workaround)
LLAMA_DNA=1 LLAMA_DNA_VERBOSE=1 ./llama-cli -m model-f32.gguf -p "hello" -lv 3 --fit off

# 2) Same, via env (see arg.cpp:2873: -fit/--fit, env LLAMA_ARG_FIT)
LLAMA_DNA=1 LLAMA_ARG_FIT=0 ./llama-cli -m model-f32.gguf -p "hello"
```

> **--fit off is orthogonal to DNA enablement.** `--fit` uses `no_alloc=true` for the
> probe only; DNA's checks no longer gate on it. Use `--dna` (not `LLAMA_DNA=1`) — the
> env var is removed. DNA keeps tuning knobs via env (`LLAMA_DNA_T`, etc. in
> `src/llama-dna.cpp:453-463`).

## compile:

```
# inside /mnt/c/Users/tobia/Desktop/tobifun/sandbox/forks/llama.cpp
cmake -B build -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF
cmake --build build --config Release -j4 --target llama-cli
```

## Known restrictions

The following restrictions are currently enforced. Each has a corresponding TODO to lift it.

| # | Restriction | TODO |
|---|-------------|------|
| 0 ✅ | **Silent DNA skip** — DNA previously skipped layers without any visible message when requirements weren't met (log level was WARN/INFO, suppressed by the CLI's default ERROR verbosity). | ✅ Fixed: skip reasons now logged at `LLAMA_LOG_ERROR` level in `llama-dna.cpp`, `llama-graph.cpp`, and `llama-context.cpp`, so they appear even at default CLI verbosity. |
| 1 ✅ | **CPU backend only** — DNA ops (`op_route`, `op_down`) have no GPU/HIP/SYCL backend implementations. | This is fine and accepted |
| 2 ✅ | ~~**Dense SwiGLU FFNs only** — MoE / shared-expert / other activation variants are skipped~~ | ✅ Fixed: dense FFNs accept SILU/GELU/GELU_ERF/RELU; routed MoE supports SILU/GELU/RELU with independent expert state and routed-token calibration. Shared-expert FFNs use the dense hook. MoE still rejects expert biases/scales, `weight_before_ffn`, MoE-cache, `post_exp_norm`, LoRA/rotated experts, amax scaling, `swiglu_clamp`, and graph activations not implemented in the MoE path (including GELU_ERF). |
| 3 ✅ | ~~**No biases** — `up_b`, `gate_b`, `down_b` must all be null.~~ | ✅ Fixed: biases are copied at `get_layer` time (`llama_dna_read_dense`, shape-checked `n_ff`/`n_embd`) and applied in dense order in `op_route` (`(W·x + b)·s`) and in `llama_dna_finalize_bias` (`c0 = down_s·(W_down@mu + down_b)`, down weights are pre-scaled by `down_s` before IQ3_CXS2 quantization). |
| 4 ✅ | ~~**No per-tensor scales** — `up_s`, `gate_s`, `down_s` must all be null; scaled low-precision types (NVFP4/F8_E4M3) rejected.~~ | ✅ Fixed: scalar scales `{1}` are read by `llama_dna_read_scale` and applied in the same spots as the biases (see row 3). NVFP4/F8_E4M3 weights already have `to_float` + CPU `vec_dot`, so they pass once the post-matmul multiply is reproduced. |
| 5 ✅ | **No LoRA** — `has_lora(up/gate/down)` must be false. | This is fine and accepted |
| 6 ✅ | **Weights in plain host memory only** — default is mmap and no repack | currently also needs --fit off |
| 7 ✅ | ~~**F32 activations only** — `cur->type == GGML_TYPE_F32` required.~~ | ✅ Fixed: non-F32 inputs are `ggml_cast` to F32 in `build_ffn` before the DNA ops (both calibration-observe and predict paths), reusing ggml's cast kernels for all GGUF quant types; the kernels keep the F32 assumption. |
| 8 ✅ | **Batch size limit** — ubatches larger than `LLAMA_DNA_MAX_BATCH` (default 32) fall back to dense FFN. | This is fine and accepted. Large prefill should use dense matmul. Short batch validation needs a fast DNA path, though. To be measured and improved in performance test. |
| 9 ✅ | ~~**Not compatible with `no_alloc` mode**~~ — Previously DNA was disabled when `model.no_alloc()` was true, but that flag is misleading: `--fit` (default on) does an internal `no_alloc=true` probe load, and the real inference model always has `no_alloc=false`. The guard has been removed; per-layer weight readability (`llama_dna_row_is_readable`) already rejects genuinely metadata-only loads. | ✅ Fixed: whole-model `no_alloc` gate removed from `llama-context.cpp` (see "The `no_alloc` / `--fit` footgun (root cause)" above). |
| 10 ✅ | **Stats print only at context destruction** — previous: `LLAMA_DNA_VERBOSE=1` only printed at destruction, no per-turn stats. | ✅ Fixed: server-side per-turn `LLAMA_LOG_INFO` in `server_slot::print_timings()` (`tools/server/server-context.cpp`) via `llama_dna::get_stats()` (`src/llama-dna.cpp`) and `llama_get_dna()` (`include/llama.h`, `src/llama.cpp`, `src/llama-context.cpp`). Shows on/off per layer, calibration `done/total` with phase breakdown, and prediction min/avg/max active fraction. Visible with `-lv 3` (INFO). |
| 11 ✅ | ~~**`--no-repack` referenced in the env table does not exist**~~ — The flag now exists (`common/arg.cpp:2395` `-nr`/`--no-repack`); it gates the CPU repack extra-buffer (`use_extra_bufts`, default on). DNA forces `--no-repack` on (`common/arg.cpp:917` post-parse: `params.no_extra_bufts = true`, so `use_extra_bufts=false` down to `make_cpu_buft_list`, `src/llama-model.cpp:1262`), and throws if the user supplied an incompatible explicit override. | ✅ Fixed: `--dna` defaults `--load-mode=mmap` and `--no-repack` via parse-time mutation in `common/arg.cpp` (before `common_model_params_to_llama`, which also asserts the invariants). DNA no longer depends on the user remembering `--no-repack`. `--fit` still correctly forces `no_alloc=true` for probe measurement only; the `no_alloc` workaround (`--fit off`) is orthogonal. |
| 12 ✅ | **mmap mode** | Works today via `CPU_Mapped` buffer (`ggml/src/ggml-backend.cpp:2958`), which DNA whitelists (`src/llama-dna.cpp:284`), so `w->data` reads valid bytes via the mapping. Remaining gap is sparse/lazy I/O: `lazy_mode` (`TENSOR_READ_LAZY`, `common/arg.cpp:2681`, `src/llama-model-loader.cpp:1183`, requires mmap) and per-neuron unmapping (`unmap_weight`, `src/llama-model-loader.cpp:1620`) are not implemented for DNA, so silent rows still cost a page fault per touch and a cold neuron's 4K page is only skipped if never touched. | TODO: per-neuron read path / `madvise(DONTNEED)` for silent rows; today DNA reads `w->data` rows directly and will fault any touched page. |
| 13 ✅ | **Weight-processing and MoE observation** | `--measure` reports per-response MLP up/gate/down and attention processed-weight counts, and accumulates per-layer/per-expert MoE selections and router contributions. | Implemented in the CLI, server, benchmark tool, and public context API. DNA active-neuron counts are included. Ook smoke-tested with both dense inference and DNA prediction; current server limitation: `--parallel 1`, speculative decoding disabled. See the measurement specification and test results below. |

### Weight-processing observation specification

For usage, API details, limitations, and Ook validation results, see
[measure.md](./measure.md).

Add a `--measure` CLI flag for observing the actual weights processed while
matrix-multiply operations execute for a response. `--measure` is independent
of `--dna`; when DNA is disabled it reports dense weight processing, and when
DNA is enabled it reports skipped and executed MLP work according to the
active-neuron decisions.

The measurement window starts before prompt evaluation and ends after the
complete response has been generated. Counts are reported once when a response
finishes and reset for the next response. Warmup/graph-probe execution must not
be included. Parallel or speculative decoding paths must account for all
weight-processing work actually evaluated for the response, including rejected
draft work.

The current server implementation requires `--parallel 1` and speculative
decoding disabled while `--measure` is enabled. It rejects configurations that
cannot yet attribute work to a single response.

Counts are number of weight elements processed across the response, not logical
matmul operation counts:

- **MLP up**: sum of up-projection weight elements used for every evaluated MLP
  input. For each executed dense row, this is `n_embd` processed weights;
  summed across rows and response tokens.
- **MLP gate**: sum of gate-projection weight elements used for every evaluated
  MLP input. For each executed dense row, this is `n_embd` processed weights;
  summed across rows and response tokens.
- **MLP down**: sum of down-projection weight elements used for every evaluated
  MLP input. For each executed dense column, this is `n_embd` processed weights;
  summed across columns and response tokens.
- **Attention**: sum of weight elements used by the attention projection
  matrices. For a standard transformer this includes Q, K, V, and output (`O`)
  projections. Architecture variants report the concrete projection weights
  actually executed, but not attention score or softmax work.

Dense mode counts all weight elements in each executed MLP or attention
projection tensor. If a weight matrix has dimensions `[n_out, n_in]` and is
evaluated for `n_tokens`, its contribution is
`n_tokens * n_out * n_in` processed weights.

For DNA-predict mode, MLP up and gate counts include only the weight elements
of active-neuron rows actually executed. For each layer/token, the count is
`n_active_up_gate[i] * n_embd` per up or gate projection. MLP down includes only
the weight elements of active-neuron columns actually executed:
`n_active_down[i] * n_embd` per token. Calibration and dense-batch fallback use
the dense formula for the affected layers and tokens. Predictor/route weight
processing is not included in MLP up/gate/down counts; a separate active-fraction
statistic may report it.

The human-readable result format reports processed-weight counts with a G or T
suffix for readability:

```text
processed weights:
  MLP up:     <count>
  MLP gate:   <count>
  MLP down:   <count>
  Attention:  <count>
```

example:
```text
processed weights:
  MLP up:     1.12T
  MLP gate:   1.12T
  MLP down:   0.79T
  Attention:  3.82T
```

The server API must expose the same processed-weight counters in the final
response metadata as:

```json
{
  "processed_weights": {
    "mlp_up": 123,
    "mlp_gate": 123,
    "mlp_down": 123,
    "attention": 456
  }
}
```

CLI-only tools should print the human-readable block after each completed
response. Server responses must print or attach the counters only for the
completed response and must not mutate or reuse prior response counters. The
feature must have zero effect on graph construction and numerical output when
disabled.

When `--measure` is used with a MoE model, also collect expert-routing
statistics for the complete run. This report is separate from the per-response
processed-weight counters: the weight counters reset after each response, while
expert usage accumulates from prompt evaluation and all generated responses
until the complete CLI/server run ends. Warmup and graph-probe routing must not
be included.

For every MoE layer and expert, report:

- **Selections**: number of times that expert was selected for an evaluated
  token slot.
- **Usage**: `selections / total_selections_in_that_layer`, where
  `total_selections_in_that_layer` is the number of expert-selection slots
  across all evaluated tokens (`n_tokens * top_k`).
- **Average contribution**: mean normalized router weight assigned to that
  expert when selected. This is
  `sum(router_weight) / selections`, using the expert weights produced by the
  model's routing/normalization process. A total contribution
  `sum(router_weight)` may also be printed for verification.

If an expert is never selected, its selections are `0`, usage is `0`, and
average contribution is `0`.

The human-readable result format is printed once after the complete run:

```text
MoE expert usage:
  layer  0 expert  0: selections=1234 usage=12.34% avg_contribution=0.321
  layer  0 expert  1: selections= 987 usage= 9.87% avg_contribution=0.287
  ...
```

The server API should expose the complete-run statistics at run completion
without changing per-response result objects:

```json
{
  "moe_expert_usage": [
    {
      "layer": 0,
      "expert": 0,
      "selections": 1234,
      "usage": 0.1234,
      "avg_contribution": 0.321,
      "total_contribution": 396.114
    }
  ]
}
```

Counts and weights must cover the routing decisions actually used for prompt,
generation, and speculative draft verification. Rejected draft tokens that are
not used by the main response do not contribute expert usage.

Per layer the runtime state holds the packed gate (1 + 16/B bpw), the transposed f16 copy of W_down (2 bpw) and the per-neuron `med`, `band`, `mu` plus `c0`. Calibration messages are logged at info level (`--verbose` in the tools).

### Ook smoke test (Gemma-4 E2B, 2026-12-25)

Ran `llama-cli` on Ook with `gemma-4-E2B-it-UD-IQ3_XXS.gguf`, prompt `OK`,
`-n 4 --single-turn --threads 8 -c 512 -b 128 -ub 128`, and `--measure`.
The DNA run additionally used `--dna` and `LLAMA_DNA_CALIB=1`; the dense
baseline omitted both. Both runs exited successfully.

| Mode | MLP up | MLP gate | MLP down | Attention |
|---|---:|---:|---:|---:|
| Dense | 5.66G | 5.66G | 5.66G | 3.96G |
| DNA + measure | 4.11G | 4.11G | 4.10G | 3.96G |

The DNA log reported prediction on all 35 layers, with 20 predicted tokens and
an average active fraction of 65.0% (minimum 39.2%, maximum 75.7%). The lower
MLP counts, with unchanged attention counts, are consistent with DNA skipping
inactive MLP neurons. This is a short instrumentation smoke test, not a
performance benchmark or an accuracy evaluation.

### MoE routed-expert smoke test (Granite 3.1 1B-A400M)

On Ook, ran `granite-3.1-1b-a400m-instruct-IQ4_XS.gguf` with prompt `OK`,
`-n 128 --ignore-eos --seed 1 --single-turn -t 8 -c 512 -b 128 -ub 32
--fit off --load-mode mmap --dna`, and `LLAMA_DNA_CALIB=1`. The model file was
copied to Ook's local ext4 filesystem because the removable drive does not
support mmap. The run exited successfully; at the end, 752 of 768 expert
states had reached prediction, 5 were still collecting stats, and 11 were in
the bias phase. Layers with any uncalibrated expert continued using the dense
MoE path. This confirms the generic routed-MoE path executes; one calibration
token per phase is only a fast wiring smoke test, not a quality or performance
evaluation. `--measure` was also exercised with the same setup; its results
are recorded in [measure.md](./measure.md).
