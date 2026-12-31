# DNP Stage 1: Proof Implementation Spec

This document specifies Stage 1 (`Proof`) of Dynamic Neuron Precision (DNP) from [DNP.md](DNP.md). It is a self-contained implementation guide for adding `n_tokens == 1` dual-precision `gate` and `up` routing using two existing GGUF files (HQ + LQ).

## Scope and Constraints

- **Generation only (`n_tokens == 1`):** Whenever `cur->ne[1] > 1` (prefill or multi-token batch), fall back to the standard dense HQ FFN / dense HQ MoE path.
- **Dense and MoE `gate` and `up` only:**
  - `down` projection uses the regular full HQ `down` matrix (`build_lora_mm(down, cur)` + `down_b` for dense FFNs, and `build_lora_mm_id(down_exps, delta, selected_experts, ...)` for MoE), identical to `--dna --nodown`.
  - MoE support covers the same standard top-k MoE path already supported by DNA in `build_moe_ffn` (plus shared experts via `get_shared_layer` -> `get_layer`).
- **Existing quant types only:** No new `ggml` quant types or LUT kernels. Test with HQ = `Q4_K` / `Q5_K` (or `Q4_K_M` / `Q5_K_M`) and LQ = `Q2_K` (transcoded offline as preparation, not at inference startup).
- **CPU host memory only:** Both HQ and LQ `gate`/`up` tensors must be readable host buffers (`CPU` or `CPU_Mapped`, no repacked extra buffers).
- **Memory-bounded operation (measured on Ook):** the MoE/expert cache cannot replace mmap for DNP (it requires a GPU backend and still reads host weights). Bounded residency instead comes from zero-copy `CPU_Mapped` weights + disabled whole-file prefetch + `POSIX_MADV_RANDOM` on `*exps.weight` ranges when `llama_model_params.dna` is set (DNP-only included), plus explicit caps on the anonymous consumers (KV context, prompt cache): `--cache-ram 0 -c 512 -ub 32 -b 32` runs a 1.46 GiB HQ+LQ pair under a 900 MiB–1.1 GiB cgroup cap with RAM left over. See `DNP.md` §Memory.

## Modes: DNA-only, DNP-only, DNA+DNP

DNA and DNP are **separate mechanisms** that share the `llama_dna` plumbing
but differ in *when* a neuron decision is trusted:

- **DNA-only** (`--dna`, no `--dnp-lq`): DNA calibrates with the quant
  predictor (`STATS` -> `BIAS`), then in `PREDICT` skips inactive neurons
  entirely (silent contribution = calibrated `mu[i]`, via `op_route` /
  `op_expert_route` without LQ). Nothing is routed until calibration
  finishes; before that the dense HQ path runs with observers.
- **DNP-only** (`--dnp-lq`, **no** `--dna`): there is **no calibration
  phase**. Prediction **always starts with HQ**: every neuron starts
  HQ-active (`active_prev = 1`, inactive-run counter 0) and only flips to
  LQ state after its LQ estimate has been inactive
  (`|g~ - med_est| < band`) for `LLAMA_DNP_WAIT` **consecutive** tokens
  (env `LLAMA_DNP_WAIT`, default 1). While a neuron is still in its
  HQ-first window it stays HQ for both `gate` (this token) and `up`, and
  its Welford sums keep accumulating. Only once it has latched inactive
  does it use LQ `gate`/`up`; a single active token resets the run counter
  and returns it to HQ immediately. Before the first online refinement
  (`med_est = 0`, `band = 0`) nothing can latch, so the run starts
  bit-identical to dense HQ. A per-neuron Welford accumulator over the LQ
  gate estimate `g~` is maintained on every routed token, and `update()`
  refines `med_est`/`band` at milestone routed-token counts
  (8, 32, 128, 512, 2048) using the **safe threshold `LLAMA_DNP_T`**
  (default 2.0, to be fixed from perplexity sweeps):
  - `zmode 0`: `band[i] = LLAMA_DNP_T * mean|g|`
  - `zmode 1`: `band[i] = LLAMA_DNP_T * sd_est[i]` (floored)
  Inactive neurons use the LQ `gate`/`up` rows; there is no `mu` (no BIAS
  phase), so `LLAMA_DNP_SKIP_UP_LQ` has no effect and `mu` is never read.
  **Per-expert thresholds (implemented, not needed in practice):** a
  **single global `T` is sufficient** — on the imatrix Q5/IQ3 pair the
  global-T curve (0.2–1.0) and the per-expert preserved-deviation-energy
  solve (`R_e(T_e) = Σ_active dev² / Σ_all dev² >= R_target`,
  `dev = g~ - med_est`; see [DNP.md](DNP.md) *Per-expert thresholds*) are
  both flat, and the remaining ~+10% PPL is bulk LQ error, not threshold
  misallocation. `LLAMA_DNP_T` defaults to **0.3** (best measured,
  middle of the flat region). `LLAMA_DNP_R` (default **0.95**, `0` = off)
  enables the per-expert solve: DNP-only refines `T_e` online at
  milestones from the Welford sums via a Gaussian tail-energy model
  (`E[dev²] ≈ sd_est[i]²`, tail fraction `2·(a·φ(a) + Q(a))`); combined
  mode solves `T_e` at calibration finalize against the empirical
  `res_est` reservoir. Per-expert `T_e`/`R_e` are logged in `print_stats`
  and aggregated in the `DNP per-expert T:` line.
- **DNA+DNP (combined)** (`--dna --dnp-lq <PATH>`): DNP is used from the
  first token, so it begins as in DNP-only mode. DNA calibrates first
  before it influences the decisions (dense HQ + observers, exactly like 
  DNA-only). Once a layer is in `PREDICT`, DNA's decision selects 
  **precision instead of skipping**, with one hard rule: 
  **inactive neurons never touch HQ weights**. The `gate`
  is *always* the LQ estimate (the calibrated predictor *is* `gate_lq`);
  HQ is used only for the `up` projection of currently-active neurons.
  Inactive neurons use the LQ `up` row (or `mu[i]` when `skip_up_lq` is
  enabled). A neuron that was active at `t-1` but is inactive at `t` must
  not fault in HQ `gate` pages just because of its previous state. `down`
  always uses the full HQ projection (`nodown` forced).

`--dnp-lq` no longer implies `--dna`. Internally `llama_context_params.dna`
still turns the DNA engine on for DNP-only (the routing ops live there),
but `llama_dna_params` now carries the mode explicitly:
`dna_only` / `dnp_only` / `has_dnp_lq`, plus `dnp_safe_T`.
`llama_dna::layer_can_route()` / `moe_can_route()` are the single graph
gates: DNP-only routes from token 0, DNA/combined only in `PREDICT`.

## Implemented Interface

- `--dnp-lq <PATH>` loads the LQ GGUF with mmap and no repacking. **Without** `--dna` this is DNP-only mode; **with** `--dna` it is combined DNA+DNP (calibrate first, then route). See [Modes](#modes-dna-only-dnp-only-dnadnp).
- DNP (both modes) automatically uses the full HQ down projection and limits routing to single-token batches. In combined mode calibration still observes the normal dense HQ path; in DNP-only mode there is no calibration — layers route from token 0 with the safe threshold and refine it online.
- `LLAMA_DNP_T` (default `0.3`) is the DNP-only seed threshold; it is refined online from observed LQ gate estimates (see Modes).
- `LLAMA_DNP_R` (default `0.95`, `0` = off) is the per-expert preserved-deviation-energy target; when set, each expert's `T_e` is solved to hit it (Gaussian model online in DNP-only, empirical reservoir in combined mode).
- `LLAMA_DNP_CALIB_SAVE=<file>` / `LLAMA_DNP_CALIB_LOAD=<file>`: persist/restore the refined per-layer calibration state (phase, `med_est`, `band`, `mu`, Welford sums, refine counters, `active_prev`, latch counters, `thresh_e`/`preserved_e`, affine gate correction) at exit / layer creation, keyed by `(il, expert)` with shape checks. Avoids warmup refinement on every run with the same model pair; never-touched experts are skipped. Sparse-down state is not persisted (DNP forces `nodown`).
- `LLAMA_DNP_ABLATE=<0..7>` (diagnostics, DNP-only): 1=oracle_route (HQ gate decides), 2=hq_gate_active, 3=hq_up_inactive, 4=hq_gate_inactive, 5=borderline_hq_recompute (HQ gate dot only when `|dev|` ∈ [`LLAMA_DNP_BORDER_LO`, `LLAMA_DNP_BORDER_HI`]×band, default [0.5, 1.5], counted separately in `pred_border`), 6=mq_oracle_route (MQ gate from `LLAMA_DNP_MQ=<gguf>` decides routing, LQ magnitudes below band, HQ above; every gate costs an MQ dot, counted in `pred_mq` and printed as `DNP MQ dots =`), 7=posterior_hq_recompute (HQ gate dot iff `|band−|dev|| ≤ LLAMA_DNP_POST_Z · LLAMA_DNP_POST_W · σᵢ`, per-neuron σᵢ from `finalize_stats`, counted in `pred_border`; dominated by mode 5 on Qwen4 — see `DNP.md` Step-2). Combined-mode STATS additionally logs per-expert `corr(g,g̃)`, OLS slope `a_ols`, affine residual `sqrt(1−corr²)` and dead-zone disagreement, plus per-neuron `σᵢ = sd_g·√(1−corrᵢ²)` distribution/reliability (persisted flag bit 32). See `DNP.md` §Ablation diagnostics for measured tables incl. effective bpw. Per-neuron affine gate correction `ĝ = a·g̃ + b` (fitted in combined `finalize_stats`, persisted flag bit 16) is applied to LQ gate estimates in both DNP route paths.
- `LLAMA_DNP_UP_LADDER=1` + `LLAMA_DNP_UP_TOL=<f>` (Step-3 up ladder, DNP route paths): inactive neurons pick mu-skip / LQ up / HQ up as the cheapest tier whose prior expected `|Δh|` RMS ≤ tol (`err_lq = |silu(ĝ)|·σ_u,i`, `err_mu = mu_sd,i`; σ_u from paired up sums persisted flag 64, `up_rms_inact` flag 128, `mu_sd` flag 256). Dominated on Qwen4 (mu-branch prior underestimates true skip cost; global `LLAMA_DNP_SKIP_UP_LQ=1` segfaults) — see `DNP.md` Step-3.
- `LLAMA_DNP_DOWN_LADDER=1` + `LLAMA_DNP_DOWN_TOL2=<f>` (Step-4 down ladder): pairs the LQ down tensor, packs both downs in the sparse δ-form (`y = c0 + Σ δᵢ·W↓colᵢ`, `δ = h − mu`), and per active neuron picks HQ down iff `|δᵢ|·σ_down,i > tol2` (`σ_down,i = ||col_HQ − col_LQ||`, static at pack time; tier counts in `pred_down_hq/lq`, printed as `downHQ/downLQ` in per-layer stats and `DNP down tiers:`). Tier formats via `LLAMA_DNP_DOWN_HQ_FMT=q5_k|iq3_cxs2` (default `q5_k`) and `LLAMA_DNP_DOWN_LQ_FMT=iq1_s|iq3_cxs2` (default `iq1_s`, packed with a flat unit imatrix; Q5_K via the ggml ref quantizer); accum is a C-only generic path dequantizing per 256-block via ggml `to_float`. Lazy pack-on-first-route is serialized per layer (`down_pack_mutex`) but parallel internally (`LLAMA_DNP_PACK_THREADS`, default = hardware concurrency). `LLAMA_DNP_DOWN_BY_ACTIVE=1` (Step-4c) partitions by route state instead of score: route records `down_tier[i]` (1 = routed active → HQ tier, 0 = routed inactive but computed → LQ tier); overrides `DOWN_TOL2`. Dominated on Qwen4 — see `DNP.md` Step-4/4b/4c: equal-bpw CXS2 tiers move quality at constant cost; true-width tiers lose on both ends (Q5_K sparse 4.7314 @ 3.73 eff. bpw vs dense HQ down 4.3421 @ 3.44; IQ1_S sparse catastrophic at 8.5384); by-active partition is correct with an MQ-grade inactive tier (4.4388 @ 2.97, ≈ dense; Q5_K active tier worse: 4.6925 @ 3.20 — Q5_K ref path optimizes a matmul-row affine fit, not standalone-column MSE like CXS2's per-subblock coordinate descent, and double-quantizes the Q4_K_XL source; see `DNP.md` Step-4c) but selects the worst neurons for IQ1_S (6.62–6.66).
- `LLAMA_DNP_WAIT` (default `1`) is the DNP-only HQ-first latch: consecutive inactive tokens a neuron must show before flipping HQ → LQ. `1` = latch on the first inactive token (this token still uses HQ `gate`, LQ `up`); larger values keep borderline neurons in HQ longer.
- `LLAMA_DNP_SKIP_UP_LQ=1` (combined mode only) substitutes the calibrated `mu[i]` for inactive LQ up projections; the default (`0`) computes LQ up for every inactive neuron. Ignored in DNP-only mode (no `mu` exists).
- LQ layer tensors are paired by layer and shape. Unsupported or non-host tensors are logged and use the ordinary dense FFN fallback.

---

## Architecture: Extending `llama_dna`

Reuse the existing DNA infrastructure in `src/llama-dna.h`, `src/llama-dna.cpp`, `src/llama-graph.cpp`, and `src/llama-context.cpp` instead of building a parallel graph hook.

Why: `llama_dna` already implements dense FFN eligibility checks, affine bias/scale handling (`gate_b`/`up_b`/`down_b`, `gate_s`/`up_s`/`down_s`), F32 input casting, two-phase calibration (`STATS` -> `BIAS` -> `PREDICT`), reservoir median/std estimation, `zmode`, `min_active`, and per-layer/per-turn logging.

### High-level data flow per token (`n_tokens == 1`)

1. Quantize input `x` once per unique `vec_dot_type` needed by `gate_hq`, `gate_lq`, `up_hq`, `up_lq`. (When HQ is `Q4_K`/`Q5_K` and LQ is `Q2_K`, all four use `GGML_TYPE_Q8_K`, so `x` is quantized **once**.)
2. For each neuron `i` in `[0, n_ff)`:
   - **Gate:** DNP-only: if `active_prev[i] == 1`, compute `g = dot(gate_hq[i], x)`; else compute `g = dot(gate_lq[i], x)`. Combined DNA+DNP: **always** `g = dot(gate_lq[i], x)` — HQ gate rows are never touched (inactive ⇒ skip LQ too, never HQ). Apply `gate_b[i]` and `gate_s`.
   - **Route:** Combined: `is_active = fabsf(g - med_est[i]) >= band[i]`. DNP-only (HQ-first latch): compute the LQ estimate `ge` (from `g` if gate was LQ, else one extra LQ gate dot), bump the consecutive-inactive counter on `|ge - med_est[i]| < band[i]` (reset on active), and `is_active = !(latched-inactive)`, where latched means `!was_active || run >= LLAMA_DNP_WAIT`. Store `active_prev[i] = is_active ? 1 : 0`.
   - **Up:** If `is_active`, compute `u = dot(up_hq[i], x)`; else compute `u = dot(up_lq[i], x)` (or skip `up_lq` and output `mu[i]` when `skip_up_lq` is enabled, combined mode only). Apply `up_b[i]` and `up_s`.
   - **Output:** `out[i] = llama_dna_act(act, g) * u` (or `mu[i]` when `!is_active && skip_up_lq`).
3. Feed `out` into the regular HQ `down` projection in `build_ffn`.

---

## Step-by-Step Changes

### 1. CLI, Common Params, and CAPI Plumbing

Follow the existing `--dna` / `--nodown` pattern:

- **`include/llama.h`** (`struct llama_context_params`):
  - Add `const char * dnp_lq;` (default `nullptr`).
- **`src/llama-cparams.h`** (`struct llama_cparams`):
  - Add `const char * dnp_lq = nullptr;`.
- **`common/common.h`** (`struct common_params`):
  - Add `std::string dnp_lq;` (default empty).
- **`common/arg.cpp`**:
  - Add `--dnp-lq <PATH>` setting `params.dnp_lq = value;`.
  - In post-parse validation (alongside the `params.dna` checks): when `!params.dnp_lq.empty()`, force `--load-mode=mmap` and `--no-repack` (`params.no_extra_bufts = true`), throwing if the user explicitly passed an incompatible `--repack` or `--load-mode` override.
- **`common/common.cpp`** (`common_context_params_to_llama`):
  - Set `cparams.dnp_lq = params.dnp_lq.empty() ? nullptr : params.dnp_lq.c_str();`.
- **`src/llama-context.cpp`**:
  - Copy `cparams.dnp_lq` in `llama_context_params` initialization and set `/*.dnp_lq =*/ nullptr` in `llama_context_default_params()`.

### 2. Loading the LQ GGUF in `llama_context`

In `src/llama-context.cpp` (where `dna` is constructed around line 677):

- Important: `--fit` (enabled by default) creates a probe context with `model.no_alloc() == true`. **Do not load the LQ GGUF during a `no_alloc` probe.** Only load `dnp_lq` when `cparams.dnp_lq && *cparams.dnp_lq && !model.no_alloc()`.
- Load the LQ GGUF into a `llama_model *` owned by `llama_context` (or `llama_dna`, freed via `llama_model_free` in the destructor):
  ```cpp
  llama_model_params lq_mparams = llama_model_default_params();
  lq_mparams.n_gpu_layers    = 0;
  lq_mparams.use_mmap        = true;
  lq_mparams.use_extra_bufts = false; // no repack, keep plain CPU/CPU_Mapped tensors
  lq_mparams.no_alloc        = false;
  ```
- Because `use_mmap = true` and `n_gpu_layers = 0`, unused tensors in the LQ GGUF (embeddings, attention, `down`, norm) are never paged in.
- Pass `model_lq` into `llama_dna` (via `llama_dna_params` or constructor argument) and enable DNP mode when `model_lq != nullptr`.
- Set `dna_params.nodown = true` and `dna_params.max_batch = 1` automatically when DNP mode is active (since Stage 1 is `n_tokens == 1` with full HQ `down`).

### 3. `llama_dna` State and Calibration (`src/llama-dna.h`, `src/llama-dna.cpp`)

Add DNP fields to `llama_dna_params` and `llama_dna_layer`:

- In `llama_dna_params`:
  - `const llama_model * model_lq = nullptr;`
  - `bool dnp_skip_up_lq = false;` (env `LLAMA_DNP_SKIP_UP_LQ`, default `0`: `0` computes `up_lq` for inactive neurons, `1` outputs `mu[i]` for inactive neurons).
- In `llama_dna_layer`:
  - `bool is_dnp = false;`
  - `const ggml_tensor * gate_lq = nullptr;` (for MoE: `ffn_gate_up_exps` or `ffn_gate_exps` from `model_lq`)
  - `const ggml_tensor * up_lq   = nullptr;` (for MoE: `ffn_gate_up_exps` or `ffn_up_exps` from `model_lq`)
  - `bool gate_up_exps_lq = false;` (true when LQ MoE uses merged `ffn_gate_up_exps`)
  - `ggml_vec_dot_t    vec_dot_gate_lq    = nullptr;`
  - `ggml_vec_dot_t    vec_dot_up_lq      = nullptr;`
  - `ggml_from_float_t from_float_gate_lq = nullptr;`
  - `ggml_from_float_t from_float_up_lq   = nullptr;`
  - `enum ggml_type    vdt_gate_lq        = GGML_TYPE_F32;`
  - `enum ggml_type    vdt_up_lq          = GGML_TYPE_F32;`
  - `std::vector<uint8_t> active_prev;` (size `n_ff`, initialized to `1` so the first predicted token evaluates all neurons in HQ).

In `llama_dna::get_layer(...)` (dense and shared experts) and `llama_dna::get_moe_expert(...)` (routed MoE experts):

- When `params.model_lq != nullptr`:
  - Look up `il` in `params.model_lq->layers`:
    - Verify `(size_t) il < params.model_lq->layers.size()`.
    - For dense/shared FFNs: fetch `gate_lq = params.model_lq->layers[il].ffn_gate` and `up_lq = params.model_lq->layers[il].ffn_up` (note: for shared experts, check `ffn_gate_shexp` / `ffn_up_shexp` if the model uses shared-expert fields rather than `ffn_gate` / `ffn_up`).
    - For MoE experts: fetch `params.model_lq->layers[il].ffn_gate_up_exps` (or `ffn_gate_exps` and `ffn_up_exps`). Verify `gate_up_exps_lq` layout and shapes (`[n_embd, 2*n_ff, n_expert]` or `[n_embd, n_ff, n_expert]`) match HQ.
    - Reject the layer/expert if any LQ tensor is `nullptr`, fails `llama_dna_row_is_readable(...)`, or has mismatched shape.
    - Look up `tr_gate_lq = get_traits(gate_lq->type)` and `tr_up_lq = get_traits(up_lq->type)` and verify `vec_dot` and `from_float` for their `vec_dot_type`s.
  - **Skip `llama_dna_pack_gate(L)`** (and the MoE `pred_q` packing loop in `get_moe_expert`) when `is_dnp` is true (no `pred_q` allocation or packing needed).
  - Instead, set `L.pred_vec_dot = tr_gate_lq->vec_dot`, `L.pred_vdt = tr_gate_lq->vec_dot_type`, `L.pred_from_float = ff_gate_lq`.

Calibration (`op_observe`, `op_expert_observe`, `llama_dna_finalize_stats`, `llama_dna_finalize_bias`):

- Because `L.pred_*` points to `gate_lq`'s traits, add a helper `llama_dna_estimate(L, i, xq_pred)`:
  - When `L.is_dnp`: compute `row = (const char *) L.gate_lq->data + (L.is_moe ? (size_t) L.expert * L.gate_lq->nb[2] : 0) + (size_t) i * L.gate_lq->nb[1]` and call `L.vec_dot_gate_lq((int) L.n_embd, &ge, 0, row, 0, xq_pred, 0, 1);` (applying `L.gate_b` / `L.gate_s` if present).
  - Otherwise: keep `llama_dna_estimate_quant(L, i, xq_pred)`.
- `STATS` and `BIAS` phases then work without structural changes: `med_est` and `band` are calibrated on `gate_lq`, `corr(g, ge)` logs the real `corr(g_HQ, g_LQ)`, and `mu` is calibrated in `BIAS` (used only if `dnp_skip_up_lq` is enabled).
- When transitioning to `LLAMA_DNA_PHASE_PREDICT`, resize `L.active_prev.assign(L.n_ff, 1)`.

### 4. `op_route` and `op_expert_route` DNP Path (`src/llama-dna.cpp`)

At the top of `op_route` (and in `op_expert_route` when `L->is_dnp` is true):

- Assert or guard `n_tokens == 1` (since `build_ffn` and `build_moe_ffn` only route `n_tokens == 1` to `op_route`/`op_expert_route` in DNP mode).
- Quantize `xr` into `xq_gate_hq`, and reuse the same buffer whenever `vec_dot_type` matches:
  - `xq_gate_lq`: reuse `xq_gate_hq` if `L.vdt_gate_lq == L.vdt_gate`, else quantize `xr` with `L.from_float_gate_lq`.
  - `xq_up_hq`: reuse `xq_gate_hq` if `L.vdt_up == L.vdt_gate` (or `xq_gate_lq` if matching), else quantize `xr` with `L.from_float_up`.
  - `xq_up_lq`: reuse matching buffer if `vdt_up_lq` matches any of the above, else quantize `xr` with `L.from_float_up_lq`.
- Thread safety for `active_prev`:
  - In `op_route`, threads partition `i` across `[i0, i1)`, so each thread accesses disjoint `active_prev[i]`.
  - In `op_expert_route`, threads partition expert slots `s` across `[s0, s1)`. For `n_tokens == 1`, top-k routing selects distinct experts `e` per slot, so each selected expert's `L->active_prev` is accessed by at most one thread.
- Row pointers:
  - Dense (`op_route`): `grow_hq = (const char *) L.gate->data + i*L.gate->nb[1]`, `grow_lq = (const char *) L.gate_lq->data + i*L.gate_lq->nb[1]`, and similarly for `up`/`up_lq`.
  - MoE (`op_expert_route`): include `e * nb[2]` for expert `e`, and add `n_ff` to the `up` row index when `gate_up_exps` (or `gate_up_exps_lq`) is merged.
- Loop `for (int64_t i = i0; i < i1; ++i)` (or `0 .. n_ff` per slot in `op_expert_route`):
  1. `const bool was_active = L.active_prev[i] != 0;`
  2. Compute `g` (`const bool gate_hq = was_active && L.params->dnp_only;`):
     - If `gate_hq` (DNP-only): `L.vec_dot_gate((int) L.n_embd, &g, 0, grow_hq, 0, xq_gate_hq, 0, 1);`
     - Else: `L.vec_dot_gate_lq((int) L.n_embd, &g, 0, grow_lq, 0, xq_gate_lq, 0, 1);` — in combined mode this is *always* taken: HQ gate rows are never touched, inactive neurons skip LQ but never HQ.
     - Apply `L.gate_b` and `L.gate_s`.
  3. Compute `is_active`:
     - Combined: `const bool is_active = fabsf(g - L.med_est[i]) >= L.band[i];`
     - DNP-only (HQ-first latch): compute the LQ estimate `ge` (reuse `g` if the gate was LQ, else one extra `gate_lq` dot — this `ge` also feeds the Welford sums), update the consecutive-inactive counter (`llama_dna_inactive_run_touch`), and `is_active = !( !was_active || run >= L.params->dnp_wait )`. Until latched, the neuron stays HQ for `gate` (this token) and `up` (below).
  4. `L.active_prev[i] = is_active ? 1 : 0;`
  5. If `!is_active && L.params->dnp_skip_up_lq`:
     - `out[i] = L.mu[i];`
     - `continue;`
  6. Compute `u`:
     - If `is_active`: `L.vec_dot_up((int) L.n_embd, &u, 0, urow_hq, 0, xq_up_hq, 0, 1);`
     - Else: `L.vec_dot_up_lq((int) L.n_embd, &u, 0, urow_lq, 0, xq_up_lq, 0, 1);`
     - Apply `L.up_b` and `L.up_s`.
  7. `out[i] = llama_dna_act(L.act, g) * u;`
  8. If `is_active`: `n_act++;`
- Update `L.pred_act += n_act;`, `L.pred_tok += 1;` (for `ith == 0` in `op_route`, or per slot in `op_expert_route`), and `--measure` counters (`meas_mlp_gate` / `meas_mlp_up` if enabled).

### 5. Graph Construction (`src/llama-graph.cpp`)

In `llm_graph_context::build_ffn`:

- `dna_layer` lookup remains the same, except when `dna->params.model_lq != nullptr`:
  - During `STATS` / `BIAS` calibration: run dense HQ FFN + `op_observe` (same as DNA, works for any `n_tokens` so calibration can finish quickly on the prompt!).
  - During `PREDICT`: `if (cur->ne[1] > dna->params.max_batch)` (`max_batch == 1` for DNP Stage 1) sets `dna_layer = nullptr`, falling back to dense HQ FFN for prompt prefill (`n_tokens > 1`).
  - When `cur->ne[1] == 1`: run `op_route` -> `cur`, then `build_lora_mm(down, cur)` + `down_b` (the existing `dna->params.nodown` branch).

In `llm_graph_context::build_moe_ffn`:

- When `dna && dna->params.model_lq != nullptr`:
  - During `STATS` / `BIAS` calibration: run the existing dense HQ MoE + `op_expert_observe`.
  - During `PREDICT`: gate `dna_moe_predict` on `n_tokens <= dna->params.max_batch` (`n_tokens == 1` for Stage 1) so multi-token batches fall back to dense HQ MoE.
  - When `dna_moe_predict` is true (`n_tokens == 1`): the existing `dna->params.nodown` branch already runs `op_expert_route` -> `build_lora_mm_id(down_exps, delta, selected_experts, nullptr, true, il)` -> router weight multiply.

---

## Verification and Tuning Plan (on Ook)

The regression tests `test-dnp-proof` and `test-dnp-skip-up-lq` exercise dense and MoE prediction, host GGUF pairing, full down projection counts, and both inactive-up behaviors. They use short calibration and synthetic F32 HQ/LQ GGUFs. The tests run in **combined** mode (`dna=true`, `dnp_lq` set) with `LLAMA_DNA_T=1000`, so virtually every neuron is inactive: they assert the combined precision rule — gate always LQ, HQ evals only for active `up` rows (`pred_hq <= pred_lq`), and the `mu` branch taken when `skip_up_lq=1`:

```sh
ctest --test-dir build -R '^test-dnp-(proof|skip-up-lq)$' --output-on-failure
```

1. **Prepare LQ GGUF:**
   Quantize a `Q4_K_M` or `Q5_K_M` model's source F16/BF16 GGUF (or requantize) to `Q2_K` using `llama-quantize` once offline:

   ```sh
   # requantize an existing (already quantized) Q4_K_M/Q5_K_M GGUF to Q2_K
   llama-quantize --allow-requantize model-q4_k_m.gguf model-q2_k.gguf Q2_K
   # or quantize a 16-bit source GGUF directly (no --allow-requantize needed)
   llama-quantize model-f16.gguf model-q2_k.gguf Q2_K
   ```

2. **Correctness firewall (combined mode, `T = 0.0`):**
   Run with `LLAMA_DNA_T=0.0 LLAMA_DNA_CALIB=32` and `--dna --dnp-lq <model_q2_k.gguf>`. Verify 100% active neurons and identical tokens/logits to dense HQ.
3. **DNP-only safe-threshold tuning (`--ub 1` for perplexity, `-n 256` for generation):**
   - Note: `llama-perplexity` defaults to `-ub 512`, which triggers the `n_tokens > 1` dense fallback in Stage 1. Use `-ub 1` when measuring Stage 1 perplexity, or evaluate decode-token KL/PPL.
   - Sweep `LLAMA_DNP_T` in `{0.5, 1.0, 2.0, 4.0}` and `LLAMA_DNA_ZMODE` in `{0, 1}` in **DNP-only** mode (`--dnp-lq` without `--dna`), and pick the smallest safe threshold whose PPL stays within tolerance of dense. Run the same sweep in **combined** mode (`--dna --dnp-lq`, sweeping `LLAMA_DNA_T`) and compare quality/LQ-fraction; compare `LLAMA_DNP_SKIP_UP_LQ=0` vs `1` in combined mode only.
   - **LQ quant quality first:** produce the LQ GGUF with an imatrix from the 16-bit source (never double-quantize an already-quantized GGUF); sweeps without imatrix understate DNP (plain-Q2_K knee on granite-3.1-1b-a400m: 2.4% HQ rescues most of T=4→2, but 56% HQ still costs +11.9% PPL).
   - Record `corr(g_HQ, g_LQ)` from combined-mode calibration logs, active %, the `DNP use:` HQ/LQ/mu split, perplexity, and generation `tokens/s` vs dense HQ (`-t 4` and `-t 10` on Ook).
   - **Global T is sufficient (measured):** on the imatrix Q5/IQ3 pair, global-T (0.2–1.0) and per-expert preserved-deviation-energy (`R_target` 0.80–0.99) sweeps are both flat; default **`LLAMA_DNP_T = 0.3`**. Only revisit per-expert `T_e` if a future pair shows a non-flat global curve. Measured results (WikiText-2, 4×512, `-b 512 -t 4 --fit off -ub 1`, DNP-only; dense HQ `Q5_K_M` PPL 8.6366, dense LQ `IQ3_XXS` PPL 11.2181):
     - global T: 0.2→9.4984 (3.1% HQ), **0.3→9.4356 (2.6%)**, 0.4→9.5102 (2.3%), 0.5→9.5226 (2.2%), 0.6→9.5607 (2.1%), 0.8→9.5368 (1.9%), 1.0→9.4933 (1.9%)
     - per-expert R: 0.80→9.4928 (1.8% HQ, med `T_e` 0.944), 0.85→9.4891 (1.9%, 0.834), 0.90→9.5299 (2.0%, 0.711), 0.95→9.5060 (2.1%, 0.549), 0.97→9.5398 (2.2%, 0.456), 0.99→9.4700 (2.6%, 0.311); R=0 control (global T=0.3) → 9.4356 (2.6%)
4. **Mode regression checks:** DNA-only (`--dna`) must behave exactly as before (calibration, then `mu` skip, no LQ); DNP-only (`--dnp-lq` alone) must route from token 0 (safe default = all-HQ, then online refinement) with `DNP use:` counters moving; combined (`--dna --dnp-lq`) must stay dense during calibration and only start LQ routing in `PREDICT`.
