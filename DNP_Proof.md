# DNP Stage 1: Proof Implementation Spec

This document specifies Stage 1 (`Proof`) of Dynamic Neuron Precision (DNP) from [DNP.md](DNP.md). It is a self-contained implementation guide for adding `n_tokens == 1` dual-precision `gate` and `up` routing using two existing GGUF files (HQ + LQ).

## Scope and Constraints

- **Generation only (`n_tokens == 1`):** Whenever `cur->ne[1] > 1` (prefill or multi-token batch), fall back to the standard dense HQ FFN / dense HQ MoE path.
- **Dense and MoE `gate` and `up` only:**
  - `down` projection uses the regular full HQ `down` matrix (`build_lora_mm(down, cur)` + `down_b` for dense FFNs, and `build_lora_mm_id(down_exps, delta, selected_experts, ...)` for MoE), identical to `--dna --nodown`.
  - MoE support covers the same standard top-k MoE path already supported by DNA in `build_moe_ffn` (plus shared experts via `get_shared_layer` -> `get_layer`).
- **Existing quant types only:** No new `ggml` quant types or LUT kernels. Test with HQ = `Q4_K` / `Q5_K` (or `Q4_K_M` / `Q5_K_M`) and LQ = `Q2_K` (transcoded offline as preparation, not at inference startup).
- **CPU host memory only:** Both HQ and LQ `gate`/`up` tensors must be readable host buffers (`CPU` or `CPU_Mapped`, no repacked extra buffers).

## Implemented Interface

- `--dnp-lq <PATH>` loads the LQ GGUF with mmap and no repacking, and enables DNA automatically.
- DNP automatically uses the full HQ down projection and limits prediction to single-token batches. Calibration still observes the normal dense HQ path.
- `LLAMA_DNP_SKIP_UP_LQ=1` substitutes the calibrated `mu[i]` for inactive LQ up projections; the default (`0`) computes LQ up for every inactive neuron.
- LQ layer tensors are paired by layer and shape. Unsupported or non-host tensors are logged and use the ordinary dense FFN fallback.

---

## Architecture: Extending `llama_dna`

Reuse the existing DNA infrastructure in `src/llama-dna.h`, `src/llama-dna.cpp`, `src/llama-graph.cpp`, and `src/llama-context.cpp` instead of building a parallel graph hook.

Why: `llama_dna` already implements dense FFN eligibility checks, affine bias/scale handling (`gate_b`/`up_b`/`down_b`, `gate_s`/`up_s`/`down_s`), F32 input casting, two-phase calibration (`STATS` -> `BIAS` -> `PREDICT`), reservoir median/std estimation, `zmode`, `min_active`, and per-layer/per-turn logging.

### High-level data flow per token (`n_tokens == 1`)

1. Quantize input `x` once per unique `vec_dot_type` needed by `gate_hq`, `gate_lq`, `up_hq`, `up_lq`. (When HQ is `Q4_K`/`Q5_K` and LQ is `Q2_K`, all four use `GGML_TYPE_Q8_K`, so `x` is quantized **once**.)
2. For each neuron `i` in `[0, n_ff)`:
   - **Gate:** If `active_prev[i] == 1`, compute `g = dot(gate_hq[i], x)`; else compute `g = dot(gate_lq[i], x)`. Apply `gate_b[i]` and `gate_s`.
   - **Route:** `is_active = fabsf(g - med_est[i]) >= band[i]`. Store `active_prev[i] = is_active ? 1 : 0`.
   - **Up:** If `is_active`, compute `u = dot(up_hq[i], x)`; else compute `u = dot(up_lq[i], x)` (or skip `up_lq` and output `mu[i]` when `skip_up_lq` is enabled). Apply `up_b[i]` and `up_s`.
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
  2. Compute `g`:
     - If `was_active`: `L.vec_dot_gate((int) L.n_embd, &g, 0, grow_hq, 0, xq_gate_hq, 0, 1);`
     - Else: `L.vec_dot_gate_lq((int) L.n_embd, &g, 0, grow_lq, 0, xq_gate_lq, 0, 1);`
     - Apply `L.gate_b` and `L.gate_s`.
  3. Compute `const bool is_active = fabsf(g - L.med_est[i]) >= L.band[i];`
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

The regression tests `test-dnp-proof` and `test-dnp-skip-up-lq` exercise dense and MoE prediction, host GGUF pairing, full down projection counts, and both inactive-up behaviors. They use short calibration and synthetic F32 HQ/LQ GGUFs:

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

2. **Correctness firewall (`T = 0.0`):**
   Run with `LLAMA_DNA_T=0.0 LLAMA_DNA_CALIB=32` and `--dnp-lq <model_q2_k.gguf>`. Verify 100% active neurons and identical tokens/logits to dense HQ.
3. **Threshold & quality tuning (`--ub 1` for perplexity, `-n 256` for generation):**
   - Note: `llama-perplexity` defaults to `-ub 512`, which triggers the `n_tokens > 1` dense fallback in Stage 1. Use `-ub 1` when measuring Stage 1 perplexity, or evaluate decode-token KL/PPL.
   - Sweep `LLAMA_DNA_T` in `{0.25, 0.5, 0.75, 1.0, 1.5}` and `LLAMA_DNA_ZMODE` in `{0, 1}`, and compare `LLAMA_DNP_SKIP_UP_LQ=0` vs `1`.
   - Record `corr(g_HQ, g_LQ)` from calibration logs, active %, perplexity, and generation `tokens/s` vs dense HQ (`-t 4` and `-t 10` on Ook).
