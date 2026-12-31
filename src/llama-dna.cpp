#include "llama-dna.h"

#include "ggml-iq3-cxs2.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define LLAMA_DNA_X86 1
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#endif

static constexpr int LLAMA_DNA_RESERVOIR = 256;

struct llama_dna_layer {
    const llama_dna_params * params = nullptr;

    int il = -1;

    int64_t n_embd = 0;
    int64_t n_ff   = 0;

    enum llama_dna_act act = LLAMA_DNA_ACT_SILU;

    // MoE expert fields (when is_moe): expert index and the two slices of the
    // concatenated gate_up_exps tensor. For dense layers gate/up/down point at the
    // layer's ffn_gate/ffn_up/ffn_down tensors.
    bool is_moe = false;
    int expert = -1;
    const ggml_tensor * gate_up_exps = nullptr; // [n_embd, 2*n_ff, n_expert] PAR
    int64_t n_ff_expert_rows = 0; // n_ff for gate_up_exps row layout

    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * down = nullptr;
    bool is_dnp = false;
    const ggml_tensor * gate_lq = nullptr;
    const ggml_tensor * up_lq = nullptr;
    bool gate_up_exps_lq = false;
    // optional middle tier (ablate=6 mq_oracle_route): decision from MQ gate
    const ggml_tensor * gate_mq = nullptr;
    const ggml_tensor * up_mq = nullptr;
    bool gate_up_exps_mq = false;

    // affine terms (Restrictions 3, 4), copied out at get_layer time; empty = absent
    std::vector<float> gate_b; // [n_ff]
    std::vector<float> up_b;   // [n_ff]
    std::vector<float> down_b; // [n_embd]
    float gate_s = 1.0f; // per-tensor scalar, applied after gate_b
    float up_s   = 1.0f; // per-tensor scalar, applied after up_b
    float down_s = 1.0f; // per-tensor scalar, applied to the down projection result

    ggml_vec_dot_t   vec_dot_gate    = nullptr;
    ggml_vec_dot_t   vec_dot_up      = nullptr;
    ggml_vec_dot_t   vec_dot_gate_lq = nullptr;
    ggml_vec_dot_t   vec_dot_up_lq   = nullptr;
    ggml_vec_dot_t   vec_dot_gate_mq = nullptr;
    ggml_vec_dot_t   vec_dot_up_mq   = nullptr;
    ggml_from_float_t from_float_gate = nullptr;
    ggml_from_float_t from_float_up   = nullptr;
    ggml_from_float_t from_float_gate_lq = nullptr;
    ggml_from_float_t from_float_up_lq   = nullptr;
    ggml_from_float_t from_float_gate_mq = nullptr;
    ggml_from_float_t from_float_up_mq   = nullptr;
    enum ggml_type   vdt_gate = GGML_TYPE_F32;
    enum ggml_type   vdt_up   = GGML_TYPE_F32;
    enum ggml_type   vdt_gate_lq = GGML_TYPE_F32;
    enum ggml_type   vdt_up_lq   = GGML_TYPE_F32;
    enum ggml_type   vdt_gate_mq = GGML_TYPE_F32;
    enum ggml_type   vdt_up_mq   = GGML_TYPE_F32;

    bool mr4_enabled = false;
    ggml_from_float_t mr4_from_float = nullptr;
    size_t mr4_blocks_per_neuron = 0;
    std::vector<dna_iq3_cxs2_block> mr4_gate_blocks, mr4_up_blocks;
    std::vector<uint8_t> mr4_gate_scales, mr4_up_scales;

    llama_dna_phase phase = LLAMA_DNA_PHASE_STATS;

    uint32_t n_tok      = 0; // tokens seen in the current phase, synced by llama_dna::update()
    std::atomic<uint32_t> n_tok_next{0}; // routed-token total written by observers, applied by llama_dna::update()
    uint32_t n_slot     = 0; // tokens already consumed by op_* (reservoir indices)
    uint32_t n_read     = 0; // last synced n_tok (for n_slot)
    std::mutex observe_mutex;

    // packed gate estimator (quant predictor, --dnapred <type>): re-quantized gate rows
    // in pred_type layout, plus the native CPU vec_dot / from_float for pred_type
    std::vector<uint8_t>     pred_q; // [n_ff][pred_row_size]
    ggml_vec_dot_t           pred_vec_dot     = nullptr;
    ggml_from_float_t        pred_from_float  = nullptr; // quantizes the F32 input x (pred vec_dot_type)
    enum ggml_type           pred_vdt = GGML_TYPE_F32;
    size_t                   pred_row_size = 0;
    std::vector<uint8_t> active_prev;

    // calibration accumulators, one entry per neuron
    std::vector<float>    res;     // [n_ff][R] reservoir of g (stats phase), then of dev/band (bias phase)
    std::vector<float>    res_est; // [n_ff][R] reservoir of g~
    std::vector<double>   sum_g, sum_g2, sum_ge, sum_ge2, sum_gge, sum_abs_ge;
    std::vector<double>   sum_u, sum_u2, sum_ue, sum_ue2, sum_uue; // paired up (u HQ, ue LQ) STATS sums
    std::vector<double>   mu_sum, mu_sum2, sum_h2, sum_h2_act, sum_u2_inact;
    std::vector<uint32_t> mu_cnt, n_act;

    // DNP-only online refinement: per-neuron Welford accumulators over the
    // LQ gate estimate g~. Recomputed into med_est/band at milestone token
    // counts by llama_dna_refine_dnp_layer() (called from update()).
    bool    dnp_refined = false; // med_est/band hold online estimates (not the safe default)
    uint32_t dnp_refine_n = 0;   // routed tokens accounted for in the Welford sums
    uint32_t n_tok_at_refine = 0; // last milestone token count at which we refined
    std::vector<double> w_sum, w_sum2;
    // per-expert threshold solve (preserved deviation energy)
    float  thresh_e   = 0.0f; // solved T_e (band = thresh_e * unit); 0 = use global
    double preserved_e = 1.0; // achieved R_e at thresh_e
    // per-neuron affine gate correction g ≈ a*g~ + b (fitted in combined
    // finalize_stats from paired sums; empty = identity). Applied to LQ gate
    // estimates in the DNP route paths before decision + silu magnitude.
    std::vector<float> gate_corr_a, gate_corr_b;
    // per-neuron affine-residual std sigma_i = sd_g(i) * sqrt(1 - corr_i^2),
    // shrunk toward the expert mean in finalize_stats (empty = unknown).
    // Posterior routing signal: P(flip | margin) = Phi((band-|dev|)/sigma_i).
    std::vector<float> gate_sigma;
    // Step-3 up ladder (see DNP.md): per-neuron up-residual std sigma_u =
    // sd_u * sqrt(1 - corr_u^2) (STATS paired sums, affine residual of the
    // LQ up against HQ up), RMS of HQ up over inactive tokens, and std of
    // h around mu over inactive tokens (BIAS phase). Shrunk like gate_sigma.
    std::vector<float> up_sigma, up_rms_inact, mu_sd;
    // DNP-only HQ-first latch: consecutive tokens with |ge - med| < band
    // before a neuron flips HQ -> LQ (0 = already latched/inactive,
    // >= dnp_wait = latched). Reset to 0 on the first active token.
    std::vector<uint16_t> dnp_inactive_run;

    // calibrated
    std::vector<float>       med_est; // [n_ff] per-neuron bias proxy in estimator units
    std::vector<float>       band;    // [n_ff] dead zone half-width
    std::vector<float>       mu;      // [n_ff] mean h when silent
    std::vector<float>       c0;      // [n_embd] down projection of mu
    std::vector<dna_iq3_cxs2_block> down_blocks; // [n_ff][down_blocks_per_neuron]
    std::vector<uint8_t> down_scales;            // [n_ff][8] E5M3 scale table
    // Step-4 down ladder: LQ down tensor (paired like gate_lq; nullptr =
    // no LQ tier), its dual-packed IQ3_CXS2 blocks, and per-neuron
    // sigma_down = ||col_HQ - col_LQ|| (scaled units, static at pack time).
    const ggml_tensor * down_lq = nullptr;
    float down_s_lq = 1.0f; // LQ down per-tensor scalar (1.0 = absent tensor)
    std::vector<dna_iq3_cxs2_block> down_blocks_lq;
    std::vector<uint8_t> down_scales_lq;
    std::vector<float> down_sigma; // [n_ff]
    size_t down_blocks_per_neuron = 0;
    // Step-4b tier formats (LLAMA_DNP_DOWN_HQ_FMT/LQ_FMT): Q5_K HQ tier and
    // IQ1_S LQ tier (flat unit imatrix at pack), each [n_ff][row_size] with
    // 256-weight blocks over the (padded) output dim. down_packed marks a
    // completed pack in any format (lazy-pack guard).
    std::vector<uint8_t> down_q5k;   // GGML_TYPE_Q5_K blocks (HQ tier)
    std::vector<uint8_t> down_iq1s;  // GGML_TYPE_IQ1_S blocks (LQ tier)
    size_t down_q5k_row_size = 0;
    size_t down_iq1s_row_size = 0;
    bool down_packed = false;
    // LLAMA_DNP_DOWN_BY_ACTIVE: per-neuron tier from the last route pass
    // (1 = route-active -> HQ tier, 0 = route-inactive computed -> LQ tier).
    // Written by route threads (disjoint neurons), read by op_down.
    std::vector<uint8_t> down_tier;

    float m_est = 0.0f; // mean |g~|

    std::atomic<uint64_t> pred_tok{0};
    std::atomic<uint64_t> pred_act{0};
    std::atomic<uint64_t> pred_lq{0};  // DNP: neurons evaluated with the LQ gate/up rows
    std::atomic<uint64_t> pred_hq{0};  // DNP: neurons evaluated with the HQ gate/up rows
    std::atomic<uint64_t> pred_mu{0};  // DNP: inactive neurons skipped via mu (skip_up_lq)
    std::atomic<uint64_t> pred_border{0}; // extra HQ gate dots (borderline recompute, ablate=5)
    std::atomic<uint64_t> pred_mq{0};     // MQ gate dots (ablate=6 routing estimator)
    std::atomic<uint64_t> pred_down_hq{0}; // Step-4 down tier (active neurons)
    std::atomic<uint64_t> pred_down_lq{0}; // Step-4 down tier (active neurons)
    std::mutex down_pack_mutex;           // serializes lazy sparse-down pack (Step-4)
    std::atomic<uint64_t> meas_mlp_up{0};
    std::atomic<uint64_t> meas_mlp_gate{0};
    std::atomic<uint64_t> meas_mlp_down{0};

    // wall time of thread 0 in each op, for the verbose stats
    int64_t t_observe_us = 0;
    int64_t t_route_us   = 0;
    int64_t t_down_us    = 0;
};

//
// helpers
//

static std::vector<float> g_f16_table; // fp16 -> fp32, filled once

#if defined(LLAMA_DNA_X86)
static bool g_x86_fast = false; // avx2 + fma + f16c + popcnt
#endif

static inline float llama_dna_silu(float x) {
    return x / (1.0f + expf(-x));
}

// GeGLU uses the tanh approximation, exactly as ggml_vec_gelu_f32 in ggml-cpu/vec.h:
// gelu(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * x * (1 + 0.044715 * x^2)))
static inline float llama_dna_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * x * (1.0f + 0.044715f * x * x)));
}

static inline float llama_dna_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static inline float llama_dna_act(enum llama_dna_act act, float x) {
    switch (act) {
        case LLAMA_DNA_ACT_SILU:     return llama_dna_silu(x);
        case LLAMA_DNA_ACT_GELU:     return llama_dna_gelu(x);
        case LLAMA_DNA_ACT_GELU_ERF: return llama_dna_gelu_erf(x);
        case LLAMA_DNA_ACT_RELU:     return x > 0.0f ? x : 0.0f;
    }
    return x;
}

static void llama_dna_f16_to_f32_generic(const ggml_fp16_t * x, float * y, int n) {
    for (int i = 0; i < n; ++i) {
        y[i] = g_f16_table[x[i]];
    }
}

#if defined(LLAMA_DNA_X86)
__attribute__((target("avx2,fma,f16c")))
static void llama_dna_f16_to_f32_x86(const ggml_fp16_t * x, float * y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(x + i))));
    }
    llama_dna_f16_to_f32_generic(x + i, y + i, n - i);
}
#endif

static inline void llama_dna_f16_to_f32(const ggml_fp16_t * x, float * y, int n) {
#if defined(LLAMA_DNA_X86)
    if (g_x86_fast) {
        llama_dna_f16_to_f32_x86(x, y, n);
        return;
    }
#endif
    llama_dna_f16_to_f32_generic(x, y, n);
}

// quant predictor: native CPU vec_dot of the re-quantized gate row against the
// already quantized input row xq (pred_vdt layout); mirrors llama_dna_estimate
static inline float llama_dna_estimate_quant(const llama_dna_layer & L, int64_t i, const void * xq) {
    float ge = 0.0f;
    L.pred_vec_dot((int) L.n_embd, &ge, 0,
            (const char *) L.pred_q.data() + i*L.pred_row_size, 0,
            (const char *) xq, 0, 1);
    return ge;
}

static inline const char * llama_dna_mq_row(const llama_dna_layer & L, bool gate, int64_t i) {
    const ggml_tensor * weights = gate ? L.gate_mq : L.up_mq;
    const int64_t row = gate || !L.gate_up_exps_mq ? i : i + L.n_ff;
    const size_t expert_offset = L.is_moe ? (size_t) L.expert * weights->nb[2] : 0;
    return (const char *) weights->data + expert_offset + (size_t) row * weights->nb[1];
}

static inline const char * llama_dna_lq_row(const llama_dna_layer & L, bool gate, int64_t i) {
    const ggml_tensor * weights = gate ? L.gate_lq : L.up_lq;
    const int64_t row = gate || !L.gate_up_exps_lq ? i : i + L.n_ff;
    const size_t expert_offset = L.is_moe ? (size_t) L.expert * weights->nb[2] : 0;
    return (const char *) weights->data + expert_offset + (size_t) row * weights->nb[1];
}

static inline float llama_dna_estimate(const llama_dna_layer & L, int64_t i, const void * xq) {
    if (!L.is_dnp) {
        return llama_dna_estimate_quant(L, i, xq);
    }
    float ge = 0.0f;
    L.vec_dot_gate_lq((int) L.n_embd, &ge, 0, llama_dna_lq_row(L, true, i), 0, (const char *) xq, 0, 1);
    if (!L.gate_b.empty()) {
        ge += L.gate_b[(size_t) i];
    }
    return ge * L.gate_s;
}

// LQ up estimate ue for neuron i (DNP layers only; xq in up_lq vdt layout).
// Paired with the HQ up value ur[i] in the calibration observers.
static inline float llama_dna_estimate_up_lq(const llama_dna_layer & L, int64_t i, const void * xq) {
    float ue = 0.0f;
    L.vec_dot_up_lq((int) L.n_embd, &ue, 0, llama_dna_lq_row(L, false, i), 0, (const char *) xq, 0, 1);
    if (!L.up_b.empty()) {
        ue += L.up_b[(size_t) i];
    }
    return ue * L.up_s;
}

struct llama_dna_xq_cache {
    std::array<enum ggml_type, 6> types{};
    std::array<const void *, 6> values{};
    std::array<std::vector<uint8_t>, 6> storage;
    size_t size = 0;

    const void * get(enum ggml_type type, ggml_from_float_t from_float, const float * x, int64_t n) {
        for (size_t i = 0; i < size; ++i) {
            if (types[i] == type) {
                return values[i];
            }
        }
        GGML_ASSERT(size < storage.size());
        const size_t i = size++;
        types[i] = type;
        storage[i].resize(ggml_row_size(type, n));
        from_float(x, storage[i].data(), n);
        values[i] = storage[i].data();
        return values[i];
    }
};

static bool llama_dna_uses_flat_imatrix(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S:
            return true;
        default:
            return false;
    }
}

// reservoir sampling, k is the sample index, all neurons see the same k
static inline void llama_dna_reservoir_push(float * res, uint32_t salt, uint32_t k, float v) {
    if (k < LLAMA_DNA_RESERVOIR) {
        res[k] = v;
        return;
    }
    uint32_t h = salt * 2654435761u ^ (k * 2246822519u);
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    const uint32_t r = h % (k + 1);
    if (r < LLAMA_DNA_RESERVOIR) {
        res[r] = v;
    }
}

static float llama_dna_median(float * v, int n) {
    if (n <= 0) {
        return 0.0f;
    }
    std::nth_element(v, v + n/2, v + n);
    return v[n/2];
}

static void llama_dna_row_to_float(const ggml_tensor * w, int64_t row, float * dst) {
    const void * src = (const char *) w->data + row*w->nb[1];
    if (w->type == GGML_TYPE_F32) {
        memcpy(dst, src, w->ne[0]*sizeof(float));
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(w->type);
    GGML_ASSERT(tr->to_float);
    tr->to_float(src, dst, w->ne[0]);
}

static void llama_dna_down_row_to_float(
    const llama_dna_layer & L,
    int64_t                 row,
    float                 * dst)
{
    const size_t expert_offset = L.is_moe ? (size_t) L.expert * L.down->nb[2] : 0;
    const char * src =
        (const char *) L.down->data + expert_offset + (size_t) row * L.down->nb[1];
    if (L.down->type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t) L.down->ne[0] * sizeof(float));
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(L.down->type);
    GGML_ASSERT(tr->to_float);
    tr->to_float(src, dst, L.down->ne[0]);
}

// LQ counterpart of llama_dna_down_row_to_float (down output row j).
static void llama_dna_down_lq_row_to_float(
    const llama_dna_layer & L,
    int64_t                 row,
    float                 * dst)
{
    const ggml_tensor * dw = L.down_lq;
    const size_t expert_offset = L.is_moe ? (size_t) L.expert * dw->nb[2] : 0;
    const char * src =
        (const char *) dw->data + expert_offset + (size_t) row * dw->nb[1];
    if (dw->type == GGML_TYPE_F32) {
        memcpy(dst, src, (size_t) dw->ne[0] * sizeof(float));
        return;
    }
    const ggml_type_traits * tr = ggml_get_type_traits(dw->type);
    GGML_ASSERT(tr->to_float);
    tr->to_float(src, dst, dw->ne[0]);
}

// read a 1-D dense tensor (bias {n} or scale {1}) into an f32 vector; rejects non-host / unreadable tensors
// forward-declared: llama_dna_row_is_readable is defined below
static bool llama_dna_row_is_readable(const ggml_tensor * w);

static bool llama_dna_read_dense(const ggml_tensor * w, int64_t n_expect, std::vector<float> & dst) {
    if (!w) {
        dst.clear();
        return true;
    }
    if (w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] != n_expect) {
        return false;
    }
    if (!llama_dna_row_is_readable(w)) {
        return false;
    }
    dst.resize((size_t) n_expect);
    llama_dna_row_to_float(w, 0, dst.data());
    return true;
}

// read a scalar scale tensor {1}; absent -> 1.0f
static bool llama_dna_read_scale(const ggml_tensor * w, float & s) {
    s = 1.0f;
    if (!w) {
        return true;
    }
    std::vector<float> v;
    if (!llama_dna_read_dense(w, 1, v)) {
        return false;
    }
    s = v[0];
    return true;
}

static bool llama_dna_row_is_readable(const ggml_tensor * w) {
    if (!w || !w->data || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
        return false;
    }
    // repacked extra buffer types have a different data layout
    const std::string name = ggml_backend_buffer_name(w->buffer);
    if (name != "CPU" && name != "CPU_Mapped") {
        return false;
    }
    return w->type == GGML_TYPE_F32 || ggml_get_type_traits(w->type)->to_float != nullptr;
}

static void llama_dna_pack_gate(llama_dna_layer & L) {
    std::vector<float> wf(L.n_embd);

    // IQ types without a reference row quantizer need an imatrix; use unit
    // weights so DNA can pack gate rows without model-specific calibration data.
    const ggml_type_traits * tr = ggml_get_type_traits(L.params->pred_type);
    const bool use_flat_imatrix = llama_dna_uses_flat_imatrix(L.params->pred_type);
    GGML_ASSERT(use_flat_imatrix || tr->from_float_ref);
    std::vector<float> flat_imatrix;
    if (use_flat_imatrix) {
        flat_imatrix.assign((size_t) L.n_embd, 1.0f);
    }
    L.pred_q.assign((size_t) L.n_ff*L.pred_row_size, 0);
    for (int64_t i = 0; i < L.n_ff; ++i) {
        llama_dna_row_to_float(L.gate, i, wf.data());
        void * dst = L.pred_q.data() + i*L.pred_row_size;
        if (use_flat_imatrix) {
            ggml_quantize_chunk(L.params->pred_type, wf.data(), dst, 0, 1, L.n_embd, flat_imatrix.data());
        } else {
            tr->from_float_ref(wf.data(), dst, L.n_embd);
        }
    }
}

static void llama_dna_pack_mr4_rows(
        const ggml_tensor * weights,
        int64_t n_rows,
        size_t blocks_per_row,
        std::vector<dna_iq3_cxs2_block> & blocks,
        std::vector<uint8_t> & scales) {
    if (weights->type == GGML_TYPE_IQ3_CXS2) {
        return;
    }

    const size_t padded_n = blocks_per_row * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    std::vector<float> row(padded_n, 0.0f);
    std::vector<float> unpacked((size_t) weights->ne[0]);
    blocks.resize((size_t) n_rows * blocks_per_row);
    scales.resize((size_t) n_rows * 8);
    for (int64_t i = 0; i < n_rows; ++i) {
        llama_dna_row_to_float(weights, i, unpacked.data());
        std::copy(unpacked.begin(), unpacked.end(), row.begin());
        std::fill(row.begin() + weights->ne[0], row.end(), 0.0f);
        dna_iq3_cxs2_quantize_row(
            row.data(), padded_n,
            blocks.data() + (size_t) i * blocks_per_row,
            scales.data() + (size_t) i * 8);
    }
}

static void llama_dna_pack_mr4_gate_up(llama_dna_layer & L) {
    L.mr4_blocks_per_neuron =
        ((size_t) L.n_embd + DNA_IQ3_CXS2_WEIGHTS_PER_LINE - 1) /
        DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    llama_dna_pack_mr4_rows(
        L.gate, L.n_ff, L.mr4_blocks_per_neuron,
        L.mr4_gate_blocks, L.mr4_gate_scales);
    llama_dna_pack_mr4_rows(
        L.up, L.n_ff, L.mr4_blocks_per_neuron,
        L.mr4_up_blocks, L.mr4_up_scales);
}

static dna_iq3_cxs2_sparse_row llama_dna_mr4_row(
        const llama_dna_layer & L, bool gate, int64_t row, size_t output_row) {
    const ggml_tensor * weights = gate ? L.gate : L.up;
    const auto & packed_blocks = gate ? L.mr4_gate_blocks : L.mr4_up_blocks;
    const auto & packed_scales = gate ? L.mr4_gate_scales : L.mr4_up_scales;

    dna_iq3_cxs2_sparse_row result;
    result.output_row = output_row;
    if (!packed_blocks.empty()) {
        result.blocks = packed_blocks.data() + (size_t) row * L.mr4_blocks_per_neuron;
        result.scales_e5m3 = packed_scales.data() + (size_t) row * 8;
    } else {
        const uint8_t * data = (const uint8_t *) weights->data + row * weights->nb[1];
        result.blocks = (const dna_iq3_cxs2_block *) data;
        result.scales_e5m3 = data + L.mr4_blocks_per_neuron * sizeof(dna_iq3_cxs2_block);
    }
    return result;
}

// predictor memory size in bytes for the pack log line
static size_t llama_dna_pred_bytes(const llama_dna_layer & L) {
    return L.pred_q.size();
}

// DNP-only HQ-first latch helper: the LQ gate estimate ge for neuron i
// (affine terms applied). Threads own disjoint neuron ranges.
static inline void llama_dna_inactive_run_touch(llama_dna_layer & L, int64_t i, float ge, float corr_a = 1.0f, float corr_b = 0.0f) {
    if (L.dnp_inactive_run.empty()) {
        return;
    }
    // test in corrected units: med/band are raw g~ units, transform them
    const float med_c  = corr_a * L.med_est[(size_t) i] + corr_b;
    const float band_c = fabsf(corr_a) * L.band[(size_t) i];
    const bool inactive = fabsf(corr_a * ge + corr_b - med_c) < band_c;
    uint16_t & run = L.dnp_inactive_run[(size_t) i];
    if (inactive) {
        run = run < 0xFFFF ? (uint16_t) (run + 1) : run;
    } else {
        run = 0;
    }
}

// Preserved-deviation-energy helpers. For a standard normal, the fraction
// of E[x^2] lying outside |x| >= a is 2*(a*phi(a) + Q(a)) (two-sided),
// phi the pdf and Q the upper tail. At a=0 this is 1. Used to solve a
// per-expert threshold T_e for a target R.
static double llama_dna_gauss_tail_energy(double a) {
    const double phi = exp(-0.5 * a * a) * 0.3989422804014327; // 1/sqrt(2pi)
    const double q   = 0.5 * erfc(a * 0.7071067811865476);
    return 2.0 * (a * phi + q);
}

// Largest a >= 0 with tail_energy(a) >= r (r in (0,1]); monotone decreasing.
static double llama_dna_solve_gauss_a(double r) {
    if (r <= 0.0) {
        return 1e6;
    }
    if (r >= 1.0) {
        return 0.0;
    }
    double lo = 0.0, hi = 1.0;
    while (llama_dna_gauss_tail_energy(hi) > r && hi < 1e4) {
        hi *= 2.0;
    }
    for (int it = 0; it < 60; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (llama_dna_gauss_tail_energy(mid) >= r) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// DNP-only: recompute med_est/band from the Welford sums collected so far.
// med = running mean of g~. Without an R target: band = dnp_safe_T * unit
// (unit = mean|g| in zmode 0, per-neuron sd_est in zmode 1). With an R
// target (dnp_r_target > 0): solve a per-expert threshold T_e from the
// Gaussian tail-energy model so preserved deviation energy R_e >= target.
static void llama_dna_refine_dnp_layer(llama_dna_layer & L) {
    const uint32_t n = L.dnp_refine_n;
    if (n == 0 || L.n_ff <= 0 || L.w_sum.empty()) {
        return;
    }
    double sum_abs = 0.0;
    for (int64_t i = 0; i < L.n_ff; ++i) {
        sum_abs += fabs(L.w_sum[(size_t) i]);
    }
    L.m_est = (float) (sum_abs / ((double) n * (double) L.n_ff));
    const double floor_band = 1e-3 * (double) L.m_est;
    std::vector<double> sd(L.n_ff);
    for (int64_t i = 0; i < L.n_ff; ++i) {
        const double mean = L.w_sum[(size_t) i] / (double) n;
        L.med_est[(size_t) i] = (float) mean;
        double var = L.w_sum2[(size_t) i] / (double) n - mean * mean;
        var = var > 0.0 ? var : 0.0;
        sd[(size_t) i] = sqrt(var);
    }
    const double r_target = (double) L.params->dnp_r_target;
    if (r_target > 0.0 && r_target < 1.0) {
        // E[dev^2] per neuron (dev measured from med_est == mean here)
        double tot_e = 0.0;
        for (int64_t i = 0; i < L.n_ff; ++i) {
            tot_e += sd[(size_t) i] * sd[(size_t) i];
        }
        if (!(tot_e > 0.0)) {
            L.thresh_e = 0.0f; L.preserved_e = 1.0; L.dnp_refined = true; return;
        }
        auto preserved_at = [&](double T) {
            double num = 0.0;
            for (int64_t i = 0; i < L.n_ff; ++i) {
                const double s = sd[(size_t) i];
                const double e_i = s * s;
                if (e_i <= 0.0) {
                    continue;
                }
                const double unit = L.params->zmode ? s : (double) L.m_est;
                const double a = (T * unit) / s;
                num += e_i * llama_dna_gauss_tail_energy(a);
            }
            return num / tot_e;
        };
        double lo = 0.0, hi = 1.0;
        while (preserved_at(hi) > r_target && hi < 1e4) {
            hi *= 2.0;
        }
        for (int it = 0; it < 50; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (preserved_at(mid) >= r_target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const double T_e = lo;
        L.thresh_e = (float) T_e;
        L.preserved_e = preserved_at(T_e);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            const double unit = L.params->zmode ? std::max(sd[(size_t) i], floor_band)
                                                : (double) L.m_est;
            L.band[(size_t) i] = (float) (T_e * unit);
        }
    } else {
        L.thresh_e = 0.0f;
        L.preserved_e = 1.0;
        for (int64_t i = 0; i < L.n_ff; ++i) {
            if (L.params->zmode) {
                L.band[(size_t) i] = L.params->dnp_safe_T *
                                     (float) std::max(sd[(size_t) i], floor_band);
            } else {
                L.band[(size_t) i] = L.params->dnp_safe_T * L.m_est;
            }
        }
    }
    L.dnp_refined = true;
}

static void llama_dna_finalize_stats(llama_dna_layer & L) {
    const int R = LLAMA_DNA_RESERVOIR;
    const int n = (int) std::min<uint32_t>(L.n_tok, R);
    const double nt = L.n_tok;

    L.med_est.resize(L.n_ff);
    L.band.resize(L.n_ff);

    double acc_abs_ge = 0.0;
    for (int64_t i = 0; i < L.n_ff; ++i) {
        acc_abs_ge += L.sum_abs_ge[i];
    }
    L.m_est = (float) (acc_abs_ge / (nt * L.n_ff));

    double sum_bias = 0.0, sum_sd = 0.0, sum_sd_est = 0.0, sum_corr = 0.0;
    double sum_a_ols = 0.0, sum_resid = 0.0, sum_disagree = 0.0;
    int n_corr = 0;
    // Step-1 posterior diagnostics (see DNP.md): raw per-neuron sigma,
    // and a flip-probability reliability table binned by margin/sigma.
    std::vector<double> sigma_raw;
    std::vector<double> up_sigma_raw;
    if (nt > 0.0) { sigma_raw.assign((size_t) L.n_ff, -1.0); up_sigma_raw.assign((size_t) L.n_ff, -1.0); }
    // bins over z = (band - |dev|)/sigma: [-inf,-2),[-2,-1),[-1,0),[0,1),[1,2),[2,inf)
    double rel_pred[6] = {}; double rel_real[6] = {}; long rel_cnt[6] = {};
    for (int64_t i = 0; i < L.n_ff; ++i) {
        const float  med    = llama_dna_median(L.res.data() + i*R, n);
        const double mean_g = L.sum_g[i] / nt;
        const double var_g  = std::max(0.0, L.sum_g2[i] / nt - mean_g*mean_g);
        const double sd     = sqrt(var_g);

        const double mean_ge = L.sum_ge[i] / nt;
        const double var_ge  = std::max(0.0, L.sum_ge2[i] / nt - mean_ge*mean_ge);
        const double sd_est  = sqrt(var_ge);

        if (sd > 0.0 && sd_est > 0.0) {
            const double cov = L.sum_gge[i] / nt - mean_g*mean_ge;
            const double corr = cov / (sd*sd_est);
            sum_corr += corr;
            n_corr++;
            sum_bias += fabs(med) / sd;
            // per-neuron affine fit g ≈ a*g~ + b: residual ratio sqrt(1-corr^2)
            // (1-corr^2 = fraction of g variance NOT explained by any affine
            // rescaling of the LQ estimate; corr itself captures direction)
            const double a_ols = cov / std::max(var_ge, 1e-30);
            sum_a_ols += a_ols;
            sum_resid += sqrt(std::max(0.0, 1.0 - corr*corr));
            // routing disagreement: both reservoirs use the same salt sequence
            // (2i / 2i+1 with the same k), so slot t holds paired (g, g~)
            // samples. Count dead-zone disagreement with per-signal bands:
            // band_g = thresh*sd (or *m_est), band_e = thresh*sd_est (or *m_est).
            if (n > 0) {
                const float * rg  = L.res.data()     + i*R;
                const float * rge = L.res_est.data() + i*R;
                const double med_e = llama_dna_median(L.res_est.data() + i*R, n);
                const double band_g = L.params->zmode ? L.params->thresh * sd
                                                      : L.params->thresh * L.m_est;
                const double band_e = L.params->zmode ? L.params->thresh * sd_est
                                                      : L.params->thresh * L.m_est;
                long disagree = 0;
                // Reliability check (Step 1): affine-correct the estimate,
                // sigma from the paired sums, predicted flip prob
                // 1-Phi(|margin|/sigma) vs realized flip, margin measured
                // against the corrected dead zone in corrected units.
                const double a_ols_i = cov / std::max(var_ge, 1e-30);
                const double b_i     = mean_g - a_ols_i * mean_ge;
                const double sig_i   = sd * sqrt(std::max(0.0, 1.0 - corr*corr));
                if (!sigma_raw.empty()) { sigma_raw[(size_t) i] = sig_i; }
                const double med_c  = a_ols_i * med_e + b_i;
                const double band_c = fabs(a_ols_i) * band_e;
                for (int t = 0; t < n; ++t) {
                    const bool ag = fabs((double) rg[t]  - (double) med)  >= band_g;
                    const bool ae = fabs((double) rge[t] - med_e)         >= band_e;
                    disagree += (ag != ae);
                    if (sig_i > 0.0) {
                        const double gc = a_ols_i * (double) rge[t] + b_i;
                        const double marg = band_c - fabs(gc - med_c);
                        const double z = marg / sig_i;
                        const double pflip = 0.5 * erfc(fabs(z) * 0.7071067811865476);
                        const bool flipped = (fabs(gc - med_c) >= band_c) != ag;
                        const int bin = z < -2.0 ? 0 : z < -1.0 ? 1 : z < 0.0 ? 2 :
                                        z <  1.0 ? 3 : z <  2.0 ? 4 : 5;
                        rel_pred[bin] += pflip;
                        rel_real[bin] += flipped ? 1.0 : 0.0;
                        rel_cnt[bin]++;
                    }
                }
                sum_disagree += (double) disagree / (double) n;
            }
        }
        // Step-3 up ladder: paired up sums -> sigma_u (affine-residual std
        // of HQ up given LQ up), same form as gate sigma above.
        if (L.is_dnp && nt > 0.0 && !L.sum_u.empty()) {
            const double mean_u  = L.sum_u[(size_t) i] / nt;
            const double var_u   = std::max(0.0, L.sum_u2[(size_t) i] / nt - mean_u*mean_u);
            const double mean_ue = L.sum_ue[(size_t) i] / nt;
            const double var_ue  = std::max(0.0, L.sum_ue2[(size_t) i] / nt - mean_ue*mean_ue);
            const double sd_u = sqrt(var_u), sd_ue = sqrt(var_ue);
            if (sd_u > 0.0 && sd_ue > 0.0) {
                const double cov_u = L.sum_uue[(size_t) i] / nt - mean_u*mean_ue;
                const double corr_u = cov_u / (sd_u*sd_ue);
                up_sigma_raw[(size_t) i] = sd_u * sqrt(std::max(0.0, 1.0 - corr_u*corr_u));
            }
        }
        sum_sd     += sd;
        sum_sd_est += sd_est;

        L.med_est[i] = llama_dna_median(L.res_est.data() + i*R, n);
        if (L.params->zmode) {
            L.band[i] = L.params->thresh * (float) std::max(sd_est, 1e-3*L.m_est);
        } else {
            L.band[i] = L.params->thresh * L.m_est;
        }
        // per-neuron affine gate correction from the paired sums:
        // g ≈ a*g~ + b with a = cov/var(g~), b = mean_g - a*mean_ge.
        // Shrunk toward identity for noisy neurons (small var_ge / few tokens).
        if (L.is_dnp) {
            if (L.gate_corr_a.empty()) {
                L.gate_corr_a.assign((size_t) L.n_ff, 1.0f);
                L.gate_corr_b.assign((size_t) L.n_ff, 0.0f);
            }
            const double cov = L.sum_gge[i] / nt - mean_g*mean_ge;
            double a = var_ge > 1e-12 ? cov / var_ge : 1.0;
            double b = mean_g - a * mean_ge;
            // shrink: weight w = nt/(nt+16) toward identity (a=1, b=0)
            const double w = nt / (nt + 16.0);
            a = 1.0 + w * (a - 1.0);
            b = w * b;
            // clamp to sane ranges (ablation found a≈0.88 typical)
            a = std::min(4.0, std::max(0.25, a));
            L.gate_corr_a[(size_t) i] = (float) a;
            L.gate_corr_b[(size_t) i] = (float) b;
        }
    }

    // Step-1 diagnostics: shrink sigma_i toward the expert mean (same
    // w = nt/(nt+16) as the affine fit), persist it, and log the
    // distribution + flip-probability reliability table. Homogeneity
    // check: p10/p90 of sigma_i/sd_i vs the "sigma ~ const*sd" model.
    double sig_p10 = 0.0, sig_p50 = 0.0, sig_p90 = 0.0, sig_rel_p10 = 0.0, sig_rel_p90 = 0.0;
    if (L.is_dnp && !sigma_raw.empty() && nt > 0.0) {
        double mean_sig = 0.0; long n_sig = 0;
        for (double s : sigma_raw) { if (s >= 0.0) { mean_sig += s; n_sig++; } }
        if (n_sig > 0) { mean_sig /= (double) n_sig; }
        const double w = nt / (nt + 16.0);
        L.gate_sigma.assign((size_t) L.n_ff, (float) mean_sig);
        std::vector<double> rel_sig; rel_sig.reserve((size_t) n_sig);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            if (sigma_raw[(size_t) i] < 0.0) { continue; }
            L.gate_sigma[(size_t) i] = (float) (w * sigma_raw[(size_t) i] + (1.0 - w) * mean_sig);
            const double mean_gi = L.sum_g[(size_t) i] / nt;
            const double sd_i = sqrt(std::max(0.0, L.sum_g2[(size_t) i] / nt - mean_gi*mean_gi));
            if (sd_i > 0.0) { rel_sig.push_back(sigma_raw[(size_t) i] / sd_i); }
        }
        auto pct = [](std::vector<double> & v, double q) {
            if (v.empty()) { return 0.0; }
            std::sort(v.begin(), v.end());
            return v[(size_t) std::min<double>((double) v.size() - 1.0, q * (double) v.size())];
        };
        std::vector<double> sig_all;
        for (double s : sigma_raw) { if (s >= 0.0) { sig_all.push_back(s); } }
        sig_p10 = pct(sig_all, 0.10); sig_p50 = pct(sig_all, 0.50); sig_p90 = pct(sig_all, 0.90);
        sig_rel_p10 = pct(rel_sig, 0.10); sig_rel_p90 = pct(rel_sig, 0.90);
    }
    // Step-3: shrink up_sigma toward the expert mean (same w as gate sigma).
    if (L.is_dnp && !up_sigma_raw.empty() && nt > 0.0) {
        double mean_us = 0.0; long n_us = 0;
        for (double s : up_sigma_raw) { if (s >= 0.0) { mean_us += s; n_us++; } }
        if (n_us > 0) { mean_us /= (double) n_us; }
        const double w = nt / (nt + 16.0);
        L.up_sigma.assign((size_t) L.n_ff, (float) mean_us);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            if (up_sigma_raw[(size_t) i] >= 0.0) {
                L.up_sigma[(size_t) i] = (float) (w * up_sigma_raw[(size_t) i] + (1.0 - w) * mean_us);
            }
        }
        if (L.is_moe) {
            LLAMA_LOG_ERROR("%s: layer %3d expert %d: up sigma mean %.3f (n %ld)\n",
                    __func__, L.il, L.expert, mean_us, n_us);
        } else {
            LLAMA_LOG_ERROR("%s: layer %3d: up sigma mean %.3f (n %ld)\n",
                    __func__, L.il, mean_us, n_us);
        }
    }
    {
        std::string rel;
        for (int b = 0; b < 6; ++b) {
            if (rel_cnt[b] == 0) { continue; }
            char buf[96];
            snprintf(buf, sizeof(buf), " bin%d: pred %.3f real %.3f (n %ld)",
                    b, rel_pred[b] / (double) rel_cnt[b], rel_real[b] / (double) rel_cnt[b], rel_cnt[b]);
            rel += buf;
        }
        if (L.is_moe) {
            LLAMA_LOG_ERROR("%s: layer %3d expert %d: sigma_i p10/med/p90 = %.3f/%.3f/%.3f, sigma/sd p10/p90 = %.3f/%.3f, flip reliability:%s\n",
                    __func__, L.il, L.expert, sig_p10, sig_p50, sig_p90, sig_rel_p10, sig_rel_p90, rel.c_str());
        } else {
            LLAMA_LOG_ERROR("%s: layer %3d: sigma_i p10/med/p90 = %.3f/%.3f/%.3f, sigma/sd p10/p90 = %.3f/%.3f, flip reliability:%s\n",
                    __func__, L.il, sig_p10, sig_p50, sig_p90, sig_rel_p10, sig_rel_p90, rel.c_str());
        }
    }

    if (L.is_moe) {
        LLAMA_LOG_ERROR("%s: layer %3d expert %d: stats over %u tokens: |med|/sd = %.2f, sd = %.3f, sd_est = %.3f, mean |g~| = %.3f, corr(g, g~) = %.3f, a_ols = %.3f, resid = %.3f, disagree = %.3f\n",
                __func__, L.il, L.expert, L.n_tok, sum_bias / std::max(1, n_corr),
                sum_sd / L.n_ff, sum_sd_est / L.n_ff, L.m_est, sum_corr / std::max(1, n_corr),
                sum_a_ols / std::max(1, n_corr), sum_resid / std::max(1, n_corr),
                sum_disagree / std::max(1, n_corr));
    } else {
        LLAMA_LOG_ERROR("%s: layer %3d: stats over %u tokens: |med|/sd = %.2f, sd = %.3f, sd_est = %.3f, mean |g~| = %.3f, corr(g, g~) = %.3f, a_ols = %.3f, resid = %.3f, disagree = %.3f\n",
                __func__, L.il, L.n_tok, sum_bias / std::max(1, n_corr), sum_sd / L.n_ff,
                sum_sd_est / L.n_ff, L.m_est, sum_corr / std::max(1, n_corr),
                sum_a_ols / std::max(1, n_corr), sum_resid / std::max(1, n_corr),
                sum_disagree / std::max(1, n_corr));
    }

    // Combined DNA+DNP with an R target: solve a per-expert band scale so
    // the *empirical* preserved deviation energy on the res_est reservoir
    // hits the target. Largest scale (most LQ) with R_e >= target.
    L.thresh_e = 0.0f; L.preserved_e = 1.0;
    const double r_target = (double) L.params->dnp_r_target;
    if (L.is_dnp && r_target > 0.0 && r_target < 1.0 && n > 0 && L.n_ff > 0) {
        double tot_e = 0.0;
        for (int64_t i = 0; i < L.n_ff; ++i) {
            const float * row = L.res_est.data() + i * R;
            const double med = (double) L.med_est[(size_t) i];
            for (int t = 0; t < n; ++t) {
                const double dev = (double) row[t] - med;
                tot_e += dev * dev;
            }
        }
        if (tot_e > 0.0) {
            auto preserved_at = [&](double scale) {
                double num = 0.0;
                for (int64_t i = 0; i < L.n_ff; ++i) {
                    const float * row = L.res_est.data() + i * R;
                    const double med = (double) L.med_est[(size_t) i];
                    const double b = scale * (double) L.band[(size_t) i];
                    for (int t = 0; t < n; ++t) {
                        const double dev = fabs((double) row[t] - med);
                        if (dev >= b) {
                            num += dev * dev;
                        }
                    }
                }
                return num / tot_e;
            };
            double lo = 0.0, hi = 1.0;
            while (preserved_at(hi) > r_target && hi < 1e4) {
                hi *= 2.0;
            }
            for (int it = 0; it < 50; ++it) {
                const double mid = 0.5 * (lo + hi);
                if (preserved_at(mid) >= r_target) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            L.thresh_e = (float) (lo * (double) L.params->thresh);
            L.preserved_e = preserved_at(lo);
            for (int64_t i = 0; i < L.n_ff; ++i) {
                L.band[(size_t) i] = (float) (lo * (double) L.band[(size_t) i]);
            }
        }
    }

    std::vector<float>().swap(L.res_est);
    std::vector<double>().swap(L.sum_g);
    std::vector<double>().swap(L.sum_g2);
    std::vector<double>().swap(L.sum_ge);
    std::vector<double>().swap(L.sum_ge2);
    std::vector<double>().swap(L.sum_gge);
    std::vector<double>().swap(L.sum_abs_ge);
    std::vector<double>().swap(L.sum_u);
    std::vector<double>().swap(L.sum_u2);
    std::vector<double>().swap(L.sum_ue);
    std::vector<double>().swap(L.sum_ue2);
    std::vector<double>().swap(L.sum_uue);

    std::fill(L.res.begin(), L.res.end(), 0.0f);
    L.mu_sum    .assign(L.n_ff, 0.0);
    L.mu_sum2   .assign(L.n_ff, 0.0);
    L.sum_u2_inact.assign(L.n_ff, 0.0);
    L.sum_h2    .assign(L.n_ff, 0.0);
    L.sum_h2_act.assign(L.n_ff, 0.0);
    L.mu_cnt    .assign(L.n_ff, 0);
    L.n_act     .assign(L.n_ff, 0);
}

// Pack the sparse IQ3_CXS2 down projection (and the LQ tier + sigma_down
// when the down ladder is on) from the layer's down tensors. Requires
// L.mu/down_b/down/down_lq populated; called from finalize_bias and,
// lazily, at layer creation for calib-loaded predict layers (whose
// derived sparse-down state is not persisted).
static void llama_dna_pack_down(llama_dna_layer & L) {
    if (!L.down || L.down_blocks_per_neuron == 0) {
        return;
    }
    // c0 = down_s * (Wdown @ mu + down_b). The sparse delta projection stores
    // down_s * Wdown in IQ3_CXS2 blocks, so op_down needs no extra multiply.
    L.c0.assign(L.n_embd, 0.0f);
    const size_t padded_n_weights =
        L.down_blocks_per_neuron * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    const bool hq_cxs2 = L.params->down_hq_type == GGML_TYPE_IQ3_CXS2;
    if (hq_cxs2) {
        L.down_blocks.resize((size_t) L.n_ff * L.down_blocks_per_neuron);
        L.down_scales.resize((size_t) L.n_ff * 8);
    }
    const bool pack_lq = L.params->down_ladder && L.down_lq != nullptr;
    const bool lq_cxs2 = pack_lq && L.params->down_lq_type == GGML_TYPE_IQ3_CXS2;
    if (pack_lq) {
        if (lq_cxs2) {
            L.down_blocks_lq.resize((size_t) L.n_ff * L.down_blocks_per_neuron);
            L.down_scales_lq.resize((size_t) L.n_ff * 8);
        }
        L.down_sigma.assign((size_t) L.n_ff, 0.0f);
    }

    // Parallelism: phase 1 partitions output rows j (disjoint columns of
    // the staged transposes, private row buffers, per-worker sigma
    // partials); phase 2 partitions neurons i (disjoint block ranges,
    // private quant rows). The lazy trigger holds down_pack_mutex, but
    // the graph threads would otherwise idle at the barrier for the
    // whole single-threaded pack (measured ~2.5 cores in use).
    static int pack_threads = []() {
        const char * v = getenv("LLAMA_DNP_PACK_THREADS");
        int n = v ? atoi(v) : 0;
        if (n <= 0) {
            n = (int) std::thread::hardware_concurrency();
            if (n <= 0) n = 4;
        }
        return n;
    }();
    const int nth = std::max(1, std::min(pack_threads, (int) std::max<int64_t>(L.n_embd, 1)));
    auto run_parallel = [&](auto && fn, int64_t total) {
        if (nth <= 1 || total <= 1) {
            fn(0, total);
            return;
        }
        std::vector<std::thread> th;
        th.reserve(nth - 1);
        for (int t = 1; t < nth; ++t) {
            const int64_t a = total * t / nth;
            const int64_t b = total * (t + 1) / nth;
            if (a < b) {
                th.emplace_back([&, a, b]() { fn(a, b); });
            }
        }
        fn(0, total / nth);
        for (auto & x : th) { x.join(); }
    };

    std::vector<ggml_fp16_t> down_scaled_t((size_t) L.n_ff * L.n_embd);
    std::vector<ggml_fp16_t> down_scaled_t_lq;
    if (pack_lq) { down_scaled_t_lq.resize((size_t) L.n_ff * L.n_embd); }
    std::vector<std::vector<float>> sigma_partial;
    if (pack_lq) {
        sigma_partial.assign(nth, std::vector<float>((size_t) L.n_ff, 0.0f));
    }
    run_parallel([&](int64_t j0, int64_t j1) {
        // worker index from range start (0 for the calling thread)
        const int wi = nth > 1 && j1 > j0 ? (int) (j0 * nth / std::max<int64_t>(L.n_embd, 1)) : 0;
        std::vector<float> rowf((size_t) L.n_ff);
        std::vector<float> rowf_lq((size_t) L.n_ff);
        std::vector<float> rowscaled((size_t) L.n_ff);
        std::vector<ggml_fp16_t> rowh((size_t) L.n_ff);
        std::vector<ggml_fp16_t> rowh_lq((size_t) L.n_ff);
        float * sig = pack_lq ? sigma_partial[(size_t) wi].data() : nullptr;
        for (int64_t j = j0; j < j1; ++j) {
            llama_dna_down_row_to_float(L, j, rowf.data());
            for (int64_t i = 0; i < L.n_ff; ++i) {
                rowscaled[i] = rowf[i] * L.down_s;
            }
            ggml_fp32_to_fp16_row(rowscaled.data(), rowh.data(), L.n_ff);
            double c = 0.0;
            const double bj = L.down_b.empty() ? 0.0 : (double) L.down_b[(size_t) j];
            for (int64_t i = 0; i < L.n_ff; ++i) {
                down_scaled_t[(size_t) i * L.n_embd + j] = rowh[i];
                c += (double) rowf[i] * L.mu[i];
            }
            L.c0[(size_t) j] = (float) ((c + bj) * (double) L.down_s);
            if (pack_lq) {
                llama_dna_down_lq_row_to_float(L, j, rowf_lq.data());
                for (int64_t i = 0; i < L.n_ff; ++i) {
                    rowscaled[i] = rowf_lq[i] * L.down_s_lq;
                }
                ggml_fp32_to_fp16_row(rowscaled.data(), rowh_lq.data(), L.n_ff);
                for (int64_t i = 0; i < L.n_ff; ++i) {
                    down_scaled_t_lq[(size_t) i * L.n_embd + j] = rowh_lq[i];
                    const double d = (double) rowf[i] * (double) L.down_s
                                   - (double) rowf_lq[i] * (double) L.down_s_lq;
                    sig[i] += (float) (d * d);
                }
            }
        }
    }, L.n_embd);
    if (pack_lq) {
        for (int64_t i = 0; i < L.n_ff; ++i) {
            double s = 0.0;
            for (const auto & part : sigma_partial) {
                s += (double) part[(size_t) i];
            }
            L.down_sigma[(size_t) i] = sqrtf((float) s);
        }
    }

    GGML_ASSERT(L.n_embd <= 0x7fffffff);
    auto pack_tier = [&](const std::vector<ggml_fp16_t> & t,
                         std::vector<dna_iq3_cxs2_block> & blocks,
                         std::vector<uint8_t> & scales) {
        run_parallel([&](int64_t i0, int64_t i1) {
            std::vector<float> quant_row(padded_n_weights, 0.0f);
            for (int64_t i = i0; i < i1; ++i) {
                float * row = quant_row.data();
                llama_dna_f16_to_f32(
                    t.data() + (size_t) i * L.n_embd,
                    row,
                    (int) L.n_embd);
                std::fill(row + L.n_embd, row + padded_n_weights, 0.0f);
                dna_iq3_cxs2_quantize_row(
                    row,
                    padded_n_weights,
                    blocks.data() + (size_t) i * L.down_blocks_per_neuron,
                    scales.data() + (size_t) i * 8);
            }
        }, L.n_ff);
    };
    if (hq_cxs2) {
        pack_tier(down_scaled_t, L.down_blocks, L.down_scales);
    }
    if (lq_cxs2) {
        pack_tier(down_scaled_t_lq, L.down_blocks_lq, L.down_scales_lq);
    }
    // Step-4b block tiers: Q5_K HQ (ref quantizer, no imatrix) and IQ1_S LQ
    // (flat unit imatrix), 256-weight blocks over the output dim padded to
    // a multiple of 256. Skipped silently when the padded length is not
    // block-aligned (op_* falls back to the CXS2 path).
    const size_t down_padded_n = ((size_t) L.n_embd + 255) / 256 * 256;
    auto pack_block_tier = [&](enum ggml_type type,
                               const std::vector<ggml_fp16_t> & t,
                               std::vector<uint8_t> & dst,
                               size_t & row_size) {
        if (down_padded_n == 0) { return; }
        row_size = ggml_row_size(type, down_padded_n);
        dst.assign((size_t) L.n_ff * row_size, 0);
        std::vector<float> flat_imatrix;
        if (llama_dna_uses_flat_imatrix(type)) {
            flat_imatrix.assign(down_padded_n, 1.0f);
        }
        run_parallel([&](int64_t i0, int64_t i1) {
            std::vector<float> quant_row(down_padded_n, 0.0f);
            for (int64_t i = i0; i < i1; ++i) {
                llama_dna_f16_to_f32(t.data() + (size_t) i * L.n_embd,
                                     quant_row.data(), (int) L.n_embd);
                std::fill(quant_row.begin() + L.n_embd, quant_row.end(), 0.0f);
                ggml_quantize_chunk(type, quant_row.data(),
                                    dst.data() + (size_t) i * row_size,
                                    0, 1, (int64_t) down_padded_n,
                                    flat_imatrix.empty() ? nullptr : flat_imatrix.data());
            }
        }, L.n_ff);
    };
    if (L.params->down_hq_type == GGML_TYPE_Q5_K && down_padded_n % 256 == 0) {
        pack_block_tier(GGML_TYPE_Q5_K, down_scaled_t, L.down_q5k, L.down_q5k_row_size);
    }
    if (pack_lq && L.params->down_lq_type == GGML_TYPE_IQ1_S && down_padded_n % 256 == 0) {
        pack_block_tier(GGML_TYPE_IQ1_S, down_scaled_t_lq, L.down_iq1s, L.down_iq1s_row_size);
    }
    if (L.params->down_by_active) {
        L.down_tier.assign((size_t) L.n_ff, 1);
    }
    L.down_packed = true;
}

// Lazy pack trigger for calib-loaded predict layers (see init note).
// Pack-once on first route use, serialized per layer by down_pack_mutex
// (concurrent threads on the same layer must not resize concurrently).
// Eager packing in update() packed all routed experts single-threaded:
// minutes of stall + transient anon-RAM blowup.
static inline void llama_dna_ensure_down_packed(llama_dna_layer & L) {
    if (!L.params) { return; }
    if (L.params->down_ladder && L.down && !L.down_packed &&
        L.down_blocks_per_neuron > 0 && !L.mu.empty()) {
        std::lock_guard<std::mutex> lock(L.down_pack_mutex);
        if (!L.down_packed) {
            llama_dna_pack_down(L);
        }
    }
}

static void llama_dna_finalize_bias(llama_dna_layer & L) {
    const int R = LLAMA_DNA_RESERVOIR;
    const int n = (int) std::min<uint32_t>(L.n_tok, R);

    L.mu.resize(L.n_ff);

    double sum_h2 = 0.0, sum_h2_act = 0.0, sum_h2_mu = 0.0;
    uint64_t n_act = 0;
    // Step-3 up ladder stats from the BIAS accumulators (inactive tokens):
    // mu_sd = std of h around mu; up_rms_inact = RMS of HQ up when inactive.
    L.up_rms_inact.resize((size_t) L.n_ff);
    L.mu_sd.resize((size_t) L.n_ff);
    for (int64_t i = 0; i < L.n_ff; ++i) {
        L.mu[i] = L.mu_cnt[i] > 0 ? (float) (L.mu_sum[i] / L.mu_cnt[i]) : 0.0f;
        sum_h2     += L.sum_h2[i];
        sum_h2_act += L.sum_h2_act[i];
        sum_h2_mu  += (double) L.mu_cnt[i] * L.mu[i] * L.mu[i];
        n_act      += L.n_act[i];
        if (L.mu_cnt[i] > 0) {
            const double var_h = std::max(0.0, L.mu_sum2[(size_t) i] / (double) L.mu_cnt[i]
                                                - (double) L.mu[i] * (double) L.mu[i]);
            L.mu_sd[(size_t) i] = (float) sqrt(var_h);
            L.up_rms_inact[(size_t) i] = (float) sqrt(L.sum_u2_inact[(size_t) i] / (double) L.mu_cnt[i]);
        } else {
            L.mu_sd[(size_t) i] = 0.0f;
            L.up_rms_inact[(size_t) i] = 0.0f;
        }
    }

    const double act_frac = (double) n_act / ((double) L.n_tok * L.n_ff);

    // the dead zone band is shrunk when fewer than min_active neurons are active
    float band_scale = 1.0f;
    if (act_frac < L.params->min_active && n > 0) {
        std::vector<float> dev;
        dev.reserve((size_t) L.n_ff * n);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            dev.insert(dev.end(), L.res.begin() + i*R, L.res.begin() + i*R + n);
        }
        const size_t pos = (size_t) ((1.0 - L.params->min_active) * (dev.size() - 1));
        std::nth_element(dev.begin(), dev.begin() + pos, dev.end());
        band_scale = std::min(1.0f, dev[pos]);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            L.band[i] *= band_scale;
        }
    }

    if ((L.params->nodown && !L.params->down_ladder) && !L.params->down_ladder) {
        if (L.is_moe) {
            LLAMA_LOG_ERROR("%s: layer %3d expert %d: bias over %u tokens: active = %.1f%%, full down projection (sparse down preparation skipped)\n",
                    __func__, L.il, L.expert, L.n_tok, 100.0*act_frac);
        } else {
            LLAMA_LOG_ERROR("%s: layer %3d: bias over %u tokens: active = %.1f%%, full down projection (sparse down preparation skipped)\n",
                    __func__, L.il, L.n_tok, 100.0*act_frac);
        }

        std::vector<float>().swap(L.res);
        std::vector<double>().swap(L.mu_sum);
        std::vector<double>().swap(L.mu_sum2);
        std::vector<double>().swap(L.sum_u2_inact);
        std::vector<double>().swap(L.sum_h2);
        std::vector<double>().swap(L.sum_h2_act);
        std::vector<uint32_t>().swap(L.mu_cnt);
        std::vector<uint32_t>().swap(L.n_act);
        return;
    }

    L.down_blocks_per_neuron =
        ((size_t) L.n_embd + DNA_IQ3_CXS2_WEIGHTS_PER_LINE - 1) /
        DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    llama_dna_pack_down(L);

    const size_t down_bytes =
        L.down_blocks.size() * sizeof(dna_iq3_cxs2_block) + L.down_scales.size()
        + L.down_blocks_lq.size() * sizeof(dna_iq3_cxs2_block) + L.down_scales_lq.size()
        + L.down_q5k.size() + L.down_iq1s.size();
    const char * down_fmt = L.params->down_hq_type == GGML_TYPE_Q5_K ? "Q5_K"
                          : L.params->down_lq_type == GGML_TYPE_IQ1_S ? "IQ1_S"
                          : "IQ3_CXS2";
    if (L.is_moe) {
        LLAMA_LOG_ERROR("%s: layer %3d expert %d: bias over %u tokens: active = %.1f%%, energy(active) = %.1f%%, energy(bias) = %.1f%%, band scale = %.3f, down %s = %.1f MiB (%.3f bpw)\n",
                __func__, L.il, L.expert, L.n_tok, 100.0*act_frac,
                100.0*sum_h2_act / std::max(sum_h2, 1e-30), 100.0*sum_h2_mu / std::max(sum_h2, 1e-30),
                band_scale, down_fmt, down_bytes / (1024.0*1024.0), 8.0 * down_bytes / ((double) L.n_ff * L.n_embd));
    } else {
        LLAMA_LOG_ERROR("%s: layer %3d: bias over %u tokens: active = %.1f%%, energy(active) = %.1f%%, energy(bias) = %.1f%%, band scale = %.3f, down %s = %.1f MiB (%.3f bpw)\n",
                __func__, L.il, L.n_tok, 100.0*act_frac,
                100.0*sum_h2_act / std::max(sum_h2, 1e-30), 100.0*sum_h2_mu / std::max(sum_h2, 1e-30),
                band_scale, down_fmt, down_bytes / (1024.0*1024.0), 8.0 * down_bytes / ((double) L.n_ff * L.n_embd));
    }

    std::vector<float>().swap(L.res);
    std::vector<double>().swap(L.mu_sum);
    std::vector<double>().swap(L.mu_sum2);
    std::vector<double>().swap(L.sum_u2_inact);
    std::vector<double>().swap(L.sum_h2);
    std::vector<double>().swap(L.sum_h2_act);
    std::vector<uint32_t>().swap(L.mu_cnt);
    std::vector<uint32_t>().swap(L.n_act);
}

static void llama_dna_release_calibration_state(llama_dna_layer & L) {
    // The source down tensor and bias are only needed while building c0 and
    // the sparse down weights. Prediction keeps the derived values instead.
    L.down = nullptr;
    std::vector<float>().swap(L.down_b);
}

//
// llama_dna_params
//

// locale independent, tools may call setlocale() which changes the decimal separator for atof()
static float llama_dna_env_float(const char * name, float def) {
    const char * v = getenv(name);
    float res = def;
    if (v && std::from_chars(v, v + strlen(v), res).ec != std::errc()) {
        throw std::runtime_error(std::string("DNA: invalid value for ") + name);
    }
    return res;
}

static int llama_dna_env_int(const char * name, int def) {
    const char * v = getenv(name);
    int res = def;
    if (v && std::from_chars(v, v + strlen(v), res).ec != std::errc()) {
        throw std::runtime_error(std::string("DNA: invalid value for ") + name);
    }
    return res;
}

bool llama_dna_pred_from_name(const char * name, enum llama_dna_pred_kind & kind, enum ggml_type & type) {
    if (!name || !*name) {
        kind = LLAMA_DNA_PRED_QUANT;
        type = GGML_TYPE_IQ4_XS; // IQ4_XS is the default predictor
        return true;
    }
    std::string s(name);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (s == ggml_type_name((enum ggml_type) t)) {
            kind = LLAMA_DNA_PRED_QUANT;
            type = (enum ggml_type) t;
            return true;
        }
    }
    return false;
}

void llama_dna_params::set_pred_from_name(const char * name) {
    enum llama_dna_pred_kind kind;
    enum ggml_type type = GGML_TYPE_IQ4_XS;
    if (!llama_dna_pred_from_name(name, kind, type)) {
        throw std::runtime_error(std::string("DNA: unknown predictor \"") + (name ? name : "") +
                "\", expected a ggml type name (e.g. iq4_xs, q8_0, f16)");
    }
    pred_kind = kind;
    pred_type = type;
}

llama_dna_params llama_dna_params::from_env() {
    llama_dna_params p;
    // legacy env path (kept for compatibility). Primary entry is:
    //   --dna (LLAMA_ARG_DNA) -> common_params.dna -> llama_context_params.dna
    // DNA tuning knobs remain env-overridable here.
    p.thresh     = llama_dna_env_float("LLAMA_DNA_T",          p.thresh);
    p.n_calib    = llama_dna_env_int  ("LLAMA_DNA_CALIB",      p.n_calib);
    p.min_active = llama_dna_env_float("LLAMA_DNA_MIN_ACTIVE", p.min_active);
    p.zmode      = llama_dna_env_int  ("LLAMA_DNA_ZMODE",      p.zmode);
    p.max_batch  = llama_dna_env_int  ("LLAMA_DNA_MAX_BATCH",  p.max_batch);
    p.verbose    = llama_dna_env_int  ("LLAMA_DNA_VERBOSE",    p.verbose);
    p.dnp_skip_up_lq = llama_dna_env_int("LLAMA_DNP_SKIP_UP_LQ", p.dnp_skip_up_lq ? 1 : 0) != 0;
    p.dnp_safe_T   = llama_dna_env_float("LLAMA_DNP_T",          p.dnp_safe_T);
    p.dnp_r_target = llama_dna_env_float("LLAMA_DNP_R",          p.dnp_r_target);
    { const int w = llama_dna_env_int("LLAMA_DNP_WAIT", (int) p.dnp_wait); p.dnp_wait = w > 0 ? (uint32_t) w : 1; }
    if (const char * v = getenv("LLAMA_DNP_CALIB_SAVE")) { p.calib_save = v; }
    if (const char * v = getenv("LLAMA_DNP_CALIB_LOAD")) { p.calib_load = v; }
    p.ablate = llama_dna_env_int("LLAMA_DNP_ABLATE", p.ablate);
    if (const char * v = getenv("LLAMA_DNP_MQ")) { p.mq_path = v; }
    p.border_lo = llama_dna_env_float("LLAMA_DNP_BORDER_LO", p.border_lo);
    p.border_hi = llama_dna_env_float("LLAMA_DNP_BORDER_HI", p.border_hi);
    p.post_z    = llama_dna_env_float("LLAMA_DNP_POST_Z", p.post_z);
    p.post_w    = llama_dna_env_float("LLAMA_DNP_POST_W", p.post_w);
    p.up_ladder = llama_dna_env_int("LLAMA_DNP_UP_LADDER", p.up_ladder ? 1 : 0) != 0;
    p.up_tol    = llama_dna_env_float("LLAMA_DNP_UP_TOL", p.up_tol);
    p.down_ladder = llama_dna_env_int("LLAMA_DNP_DOWN_LADDER", p.down_ladder ? 1 : 0) != 0;
    p.down_tol2   = llama_dna_env_float("LLAMA_DNP_DOWN_TOL2", p.down_tol2);
    if (const char * v = getenv("LLAMA_DNP_DOWN_HQ_FMT"); v && *v) {
        if (std::strcmp(v, "q5_k") == 0)       { p.down_hq_type = GGML_TYPE_Q5_K; }
        else if (std::strcmp(v, "iq3_cxs2") == 0) { p.down_hq_type = GGML_TYPE_IQ3_CXS2; }
        else { throw std::runtime_error("DNP: LLAMA_DNP_DOWN_HQ_FMT must be q5_k or iq3_cxs2"); }
    }
    if (const char * v = getenv("LLAMA_DNP_DOWN_LQ_FMT"); v && *v) {
        if (std::strcmp(v, "iq1_s") == 0)      { p.down_lq_type = GGML_TYPE_IQ1_S; }
        else if (std::strcmp(v, "iq3_cxs2") == 0) { p.down_lq_type = GGML_TYPE_IQ3_CXS2; }
        else { throw std::runtime_error("DNP: LLAMA_DNP_DOWN_LQ_FMT must be iq1_s or iq3_cxs2"); }
    }
    p.down_by_active = llama_dna_env_int("LLAMA_DNP_DOWN_BY_ACTIVE", p.down_by_active ? 1 : 0) != 0;
    if (const char * v = getenv("LLAMA_DNA_PRED"); v && *v) {
        p.set_pred_from_name(v);
    }
    return p;
}

//
// llama_dna
//

llama_dna::llama_dna(const llama_model & model, ggml_backend_t backend_cpu, const llama_dna_params & params) : params(params), model(model) {
    if (params.model_lq &&
        (params.model_lq->arch != model.arch || params.model_lq->layers.size() != model.layers.size())) {
        throw std::runtime_error("DNP: LQ model architecture or layer count does not match HQ model");
    }
    if (params.dnp_only && params.dna_only) {
        throw std::runtime_error("DNP-only and DNA are mutually exclusive (drop --dna for DNP-only)");
    }
    if (!params.dnp_only) {
        const ggml_type_traits * tr = ggml_get_type_traits(params.pred_type);
        if (!tr || (!tr->from_float_ref && !llama_dna_uses_flat_imatrix(params.pred_type))) {
            throw std::runtime_error(std::string("DNA: predictor type ") + ggml_type_name(params.pred_type) +
                    " has no supported CPU quantization path");
        }
    }
    if (params.n_calib == 0 || params.thresh < 0.0f) {
        throw std::runtime_error("DNA: invalid calibration parameters");
    }
    if (params.dnp_r_target < 0.0f || params.dnp_r_target >= 1.0f) {
        throw std::runtime_error("DNP: LLAMA_DNP_R must be in [0, 1) (0 = off, use global T)");
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
    get_traits = reg ? (get_type_traits_cpu_t) ggml_backend_reg_get_proc_address(reg, "ggml_get_type_traits_cpu") : nullptr;
    if (!get_traits) {
        throw std::runtime_error("DNA: CPU backend does not expose ggml_get_type_traits_cpu");
    }

    if (g_f16_table.empty()) {
        g_f16_table.resize(1 << 16);
        for (int i = 0; i < (1 << 16); ++i) {
            g_f16_table[i] = ggml_fp16_to_fp32((ggml_fp16_t) i);
        }
    }

#if defined(LLAMA_DNA_X86)
    g_x86_fast = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("popcnt");
#endif

    bool fast = false;
#if defined(LLAMA_DNA_X86)
    fast = g_x86_fast;
#endif
    if (params.dnp_only) {
        LLAMA_LOG_ERROR("%s: DNP-only enabled: LQ model, safe T = %.2f (refined online), per-expert R = %.2f, HQ-first latch wait = %u, max_batch = %d, skip_up_lq = %d, simd = %d\n",
                __func__, params.dnp_safe_T, (double) params.dnp_r_target, params.dnp_wait,
                params.max_batch, params.dnp_skip_up_lq, fast);
    } else if (params.has_dnp_lq) {
        LLAMA_LOG_ERROR("%s: DNA+DNP enabled: calibrate first, then route inactive neurons to LQ, T = %.2f, per-expert R = %.2f, calib = %u tokens/phase, min_active = %.1f%%, zmode = %d, max_batch = %d, skip_up_lq = %d, simd = %d\n",
                __func__, params.thresh, (double) params.dnp_r_target, params.n_calib, 100.0f*params.min_active,
                params.zmode, params.max_batch, params.dnp_skip_up_lq, fast);
    } else {
        LLAMA_LOG_ERROR("%s: DNA enabled: pred = %s, T = %.2f, calib = %u tokens/phase, min_active = %.1f%%, zmode = %d, max_batch = %d, simd = %d\n",
                __func__,
                ggml_type_name(params.pred_type),
                params.thresh, params.n_calib, 100.0f*params.min_active, params.zmode, params.max_batch, fast);
    }
}

llama_dna::~llama_dna() {
    if (params.verbose) {
        print_stats();
    }
    save_calibration();
}

void llama_dna_init_layer_traits(llama_dna * self, llama_dna_layer & L) {
    const ggml_type_traits_cpu * tr_pred = self->get_traits(L.is_dnp ? L.gate_lq->type : self->params.pred_type);
    L.pred_vec_dot    = tr_pred->vec_dot;
    L.pred_vdt        = tr_pred->vec_dot_type;
    L.pred_from_float = self->get_traits(L.pred_vdt)->from_float;
    L.pred_row_size   = ggml_row_size(L.is_dnp ? L.gate_lq->type : self->params.pred_type, L.n_embd);

    const int R = LLAMA_DNA_RESERVOIR;
    L.res       .assign((size_t) L.n_ff*R, 0.0f);
    L.res_est   .assign((size_t) L.n_ff*R, 0.0f);
    L.sum_g     .assign(L.n_ff, 0.0);
    L.sum_g2    .assign(L.n_ff, 0.0);
    L.sum_ge    .assign(L.n_ff, 0.0);
    L.sum_ge2   .assign(L.n_ff, 0.0);
    L.sum_gge   .assign(L.n_ff, 0.0);
    L.sum_abs_ge.assign(L.n_ff, 0.0);
    L.sum_u  .assign(L.n_ff, 0.0);
    L.sum_u2 .assign(L.n_ff, 0.0);
    L.sum_ue .assign(L.n_ff, 0.0);
    L.sum_ue2.assign(L.n_ff, 0.0);
    L.sum_uue.assign(L.n_ff, 0.0);
    L.mu_sum2    .assign(L.n_ff, 0.0);
    L.sum_u2_inact.assign(L.n_ff, 0.0);

    if (self->params.dnp_only) {
        // DNP-only: no calibration phase. Start in PREDICT with the safe
        // default (med = 0, band = 0 => everything HQ via |g - 0| >= 0) and
        // anneal med_est/band online from the per-neuron Welford sums as
        // routed tokens accumulate. A saved calibration (LLAMA_DNP_CALIB_LOAD)
        // overrides these defaults below.
        L.phase         = LLAMA_DNA_PHASE_PREDICT;
        L.dnp_refined   = false;
        L.dnp_refine_n  = 0;
        L.n_tok_at_refine = 0;
        L.w_sum  .assign(L.n_ff, 0.0);
        L.w_sum2 .assign(L.n_ff, 0.0);
        L.med_est.assign(L.n_ff, 0.0f);
        L.band   .assign(L.n_ff, 0.0f);
        L.active_prev.assign(L.n_ff, 1);
        L.dnp_inactive_run.assign(L.n_ff, 0); // HQ-first: latch only after dnp_wait inactive tokens
    }

    // restore persisted calibration (per-layer best-effort; shapes checked)
    self->load_calibration_for(L);
    // Layers/experts missing from the calib (never routed during the
    // build run) keep empty mu/med/band. In delta form the route ops
    // dereference mu unconditionally (h - mu), so default them here:
    // mu = 0 (delta form then equals raw h through c0 = down_b only),
    // med/band already sized for DNP-only above; combined predict
    // layers get zero band (= always active = HQ, the safe default).
    if (L.mu.empty()) {
        L.mu.assign((size_t) L.n_ff, 0.0f);
    }
    if (L.med_est.empty()) {
        L.med_est.assign((size_t) L.n_ff, 0.0f);
        L.band.assign((size_t) L.n_ff, 0.0f);
    }

    // Step-4: calib-loaded (or DNP-only restored) predict layers have no
    // packed sparse down (derived state is not persisted). Set the stride
    // only; the pack itself happens lazily on first route use in
    // llama_dna_ensure_down_packed() (eager packing of all 10k experts
    // blew RAM/time at init).
    if (self->params.down_ladder && L.phase == LLAMA_DNA_PHASE_PREDICT &&
        L.down_blocks_per_neuron == 0 && L.down && !L.mu.empty()) {
        L.down_blocks_per_neuron =
            ((size_t) L.n_embd + DNA_IQ3_CXS2_WEIGHTS_PER_LINE - 1) /
            DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    }
}

bool llama_dna::layer_can_route(const llama_dna_layer * L) const {
    if (!L) {
        return false;
    }
    if (params.dnp_only) {
        return true; // routes from token 0 with the safe threshold
    }
    return L->phase == LLAMA_DNA_PHASE_PREDICT;
}

bool llama_dna::moe_can_route(const llama_dna_moe_layer * moe) const {
    if (!moe || moe->experts.empty()) {
        return false;
    }
    if (params.dnp_only) {
        for (const llama_dna_layer * L : moe->experts) {
            if (L) {
                return true;
            }
        }
        return false;
    }
    return moe_is_predict(moe);
}

llama_dna_layer * llama_dna::get_layer(int il,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_b, const ggml_tensor * up_b, const ggml_tensor * down_b,
        const ggml_tensor * gate_s, const ggml_tensor * up_s, const ggml_tensor * down_s,
        enum llama_dna_act act) {
    auto it = layers.find(gate);
    if (it != layers.end()) {
        return it->second.get();
    }

    auto & slot = layers[gate];

    auto reject = [&](const char * why) -> llama_dna_layer * {
        LLAMA_LOG_ERROR("%s: layer %d: DNA disabled: %s\n", __func__, il, why);
        return nullptr;
    };

    if (il < 0 || (size_t) il >= model.layers.size()) {
        return reject("not the dense FFN of the layer");
    }
    const auto & hq_layer = model.layers[il];
    const bool shared = hq_layer.ffn_gate_shexp == gate && hq_layer.ffn_up_shexp == up &&
                        hq_layer.ffn_down_shexp == down;
    if (!shared && (hq_layer.ffn_gate != gate || hq_layer.ffn_up != up || hq_layer.ffn_down != down)) {
        return reject("not the dense FFN of the layer");
    }
    if (!llama_dna_row_is_readable(gate) || !llama_dna_row_is_readable(up) || !llama_dna_row_is_readable(down)) {
        return reject("weights are not in plain host memory");
    }

    const int64_t n_embd = gate->ne[0];
    const int64_t n_ff   = gate->ne[1];
    if (up->ne[0] != n_embd || up->ne[1] != n_ff || down->ne[0] != n_ff || down->ne[1] != n_embd) {
        return reject("unexpected FFN shapes");
    }
    if (n_embd % 64 != 0) {
        return reject("n_embd is not a multiple of 64");
    }
    const ggml_tensor * gate_lq = nullptr;
    const ggml_tensor * up_lq = nullptr;
    if (params.model_lq) {
        const auto & lq_layer = params.model_lq->layers[il];
        gate_lq = shared ? lq_layer.ffn_gate_shexp : lq_layer.ffn_gate;
        up_lq   = shared ? lq_layer.ffn_up_shexp   : lq_layer.ffn_up;
        if (!llama_dna_row_is_readable(gate_lq) || !llama_dna_row_is_readable(up_lq)) {
            return reject("LQ gate/up weights are not in plain host memory");
        }
        if (gate_lq->ne[0] != n_embd || gate_lq->ne[1] != n_ff ||
            up_lq->ne[0] != n_embd || up_lq->ne[1] != n_ff ||
            gate_lq->ne[2] != 1 || up_lq->ne[2] != 1) {
            return reject("LQ gate/up shapes do not match HQ");
        }
    }
    const ggml_tensor * gate_mq = nullptr;
    const ggml_tensor * up_mq = nullptr;
    if (params.model_mq && params.ablate == 6) {
        const auto & mq_layer = params.model_mq->layers[il];
        gate_mq = shared ? mq_layer.ffn_gate_shexp : mq_layer.ffn_gate;
        up_mq   = shared ? mq_layer.ffn_up_shexp   : mq_layer.ffn_up;
        if (!llama_dna_row_is_readable(gate_mq) || !llama_dna_row_is_readable(up_mq)) {
            return reject("MQ gate/up weights are not in plain host memory");
        }
        if (gate_mq->ne[0] != n_embd || gate_mq->ne[1] != n_ff ||
            up_mq->ne[0] != n_embd || up_mq->ne[1] != n_ff ||
            gate_mq->ne[2] != 1 || up_mq->ne[2] != 1) {
            return reject("MQ gate/up shapes do not match HQ");
        }
    }
    // Step-4 down ladder: pair the LQ down tensor (same layer/shape rules
    // as gate/up; rejected only when the ladder is requested).
    const ggml_tensor * down_lq = nullptr;
    float down_s_lq = 1.0f;
    if (params.model_lq && params.down_ladder) {
        const auto & lq_layer = params.model_lq->layers[il];
        down_lq = shared ? lq_layer.ffn_down_shexp : lq_layer.ffn_down;
        if (!llama_dna_row_is_readable(down_lq)) {
            return reject("LQ down weights are not in plain host memory");
        }
        if (down_lq->ne[0] != n_ff || down_lq->ne[1] != n_embd ||
            down_lq->ne[2] != 1) {
            return reject("LQ down shapes do not match HQ");
        }
        // LQ down scale tensor is absent in current archs (scale 1.0).
        down_s_lq = 1.0f;
    }
    if (!params.model_lq) {
        if (n_embd % ggml_blck_size(params.pred_type) != 0) {
            return reject("n_embd is not a multiple of the predictor block size");
        }
        const ggml_type_traits_cpu * tr_pred = get_traits(params.pred_type);
        if (!tr_pred->vec_dot) {
            return reject("no CPU vec_dot for the predictor type");
        }
        const ggml_from_float_t ff_pred = get_traits(tr_pred->vec_dot_type)->from_float;
        if (!ff_pred) {
            return reject("no CPU from_float for the predictor activation type");
        }
    }
    // affine terms: bias shapes must match the neuron / output dims, scales must be scalars;
    // all must be readable host tensors (no repacked / device-resident affine tensors)
    std::vector<float> gate_b_v, up_b_v, down_b_v;
    float gate_s_v = 1.0f, up_s_v = 1.0f, down_s_v = 1.0f;
    if (!llama_dna_read_dense(gate_b, n_ff, gate_b_v)) {
        return reject("unreadable or unexpected-shape gate_b");
    }
    if (!llama_dna_read_dense(up_b, n_ff, up_b_v)) {
        return reject("unreadable or unexpected-shape up_b");
    }
    if (!llama_dna_read_dense(down_b, n_embd, down_b_v)) {
        return reject("unreadable or unexpected-shape down_b");
    }
    if (!llama_dna_read_scale(gate_s, gate_s_v)) {
        return reject("unreadable or unexpected-shape gate_s");
    }
    if (!llama_dna_read_scale(up_s, up_s_v)) {
        return reject("unreadable or unexpected-shape up_s");
    }
    if (!llama_dna_read_scale(down_s, down_s_v)) {
        return reject("unreadable or unexpected-shape down_s");
    }

    const ggml_type_traits_cpu * tr_gate = get_traits(gate->type);
    const ggml_type_traits_cpu * tr_up   = get_traits(up->type);
    if (!tr_gate->vec_dot || !tr_up->vec_dot) {
        return reject("no CPU dot product for the gate/up types");
    }
    const ggml_from_float_t ff_gate = get_traits(tr_gate->vec_dot_type)->from_float;
    const ggml_from_float_t ff_up   = get_traits(tr_up->vec_dot_type)->from_float;
    if (!ff_gate || !ff_up) {
        return reject("no CPU quantization for the gate/up activation types");
    }
    const ggml_type_traits_cpu * tr_gate_lq = nullptr;
    const ggml_type_traits_cpu * tr_up_lq = nullptr;
    if (params.model_lq) {
        tr_gate_lq = get_traits(gate_lq->type);
        tr_up_lq = get_traits(up_lq->type);
        if (!tr_gate_lq || !tr_gate_lq->vec_dot || !tr_up_lq || !tr_up_lq->vec_dot) {
            return reject("no CPU dot product for the LQ gate/up types");
        }
        const ggml_type_traits_cpu * gate_lq_vdt = get_traits(tr_gate_lq->vec_dot_type);
        const ggml_type_traits_cpu * up_lq_vdt = get_traits(tr_up_lq->vec_dot_type);
        if (n_embd % ggml_blck_size(gate_lq->type) != 0 ||
            n_embd % ggml_blck_size(up_lq->type) != 0 ||
            !gate_lq_vdt || !gate_lq_vdt->from_float ||
            !up_lq_vdt || !up_lq_vdt->from_float) {
            return reject("no compatible CPU activation quantization for the LQ gate/up types");
        }
    }
    const ggml_type_traits_cpu * tr_gate_mq = nullptr;
    const ggml_type_traits_cpu * tr_up_mq = nullptr;
    if (gate_mq) {
        tr_gate_mq = get_traits(gate_mq->type);
        tr_up_mq = get_traits(up_mq->type);
        if (!tr_gate_mq || !tr_gate_mq->vec_dot || !tr_up_mq || !tr_up_mq->vec_dot ||
            n_embd % ggml_blck_size(gate_mq->type) != 0 ||
            n_embd % ggml_blck_size(up_mq->type) != 0 ||
            !get_traits(tr_gate_mq->vec_dot_type)->from_float ||
            !get_traits(tr_up_mq->vec_dot_type)->from_float) {
            return reject("no compatible CPU dot product for the MQ gate/up types");
        }
    }

    slot = std::make_unique<llama_dna_layer>();
    llama_dna_layer & L = *slot;

    L.params   = &params;
    L.il       = il;
    L.act      = act;
    L.n_embd   = n_embd;
    L.n_ff     = n_ff;
    L.gate     = gate;
    L.up       = up;
    L.down     = down;
    L.is_dnp   = params.dnp_only || params.has_dnp_lq;
    L.gate_lq  = gate_lq;
    L.up_lq    = up_lq;
    L.gate_mq  = gate_mq;
    L.up_mq    = up_mq;
    L.down_lq  = down_lq;
    L.down_s_lq = down_s_lq;

    L.gate_b = std::move(gate_b_v);
    L.up_b   = std::move(up_b_v);
    L.down_b = std::move(down_b_v);
    L.gate_s = gate_s_v;
    L.up_s   = up_s_v;
    L.down_s = down_s_v;

    L.vec_dot_gate    = tr_gate->vec_dot;
    L.vec_dot_up      = tr_up->vec_dot;
    L.vdt_gate        = tr_gate->vec_dot_type;
    L.vdt_up          = tr_up->vec_dot_type;
    L.from_float_gate = ff_gate;
    L.from_float_up   = ff_up;

    const char * mr4_env = std::getenv("LLAMA_DNA_MR4");
    const bool mr4_requested = mr4_env && std::strcmp(mr4_env, "0") != 0;
    L.mr4_enabled = !L.is_dnp && (
        (gate->type == GGML_TYPE_IQ3_CXS2 && up->type == GGML_TYPE_IQ3_CXS2) ||
        mr4_requested);
    if (L.mr4_enabled) {
        L.mr4_from_float = get_traits(GGML_TYPE_Q8_0)->from_float;
        GGML_ASSERT(L.mr4_from_float);
    }

    llama_dna_init_layer_traits(this, L);

    if (!L.is_dnp) {
        const int64_t t0 = ggml_time_us();
        llama_dna_pack_gate(L);
        const int64_t t1 = ggml_time_us();
        LLAMA_LOG_ERROR("%s: layer %3d: packed gate %s [%" PRId64 ", %" PRId64 "] with pred %s into %.1f MiB (%.2f bpw) in %.0f ms\n",
                __func__, il, ggml_type_name(gate->type), n_embd, n_ff,
                ggml_type_name(params.pred_type),
                llama_dna_pred_bytes(L) / (1024.0*1024.0),
                8.0*llama_dna_pred_bytes(L) / ((double) n_embd*n_ff),
                (t1 - t0) / 1000.0);
    } else {
        L.vec_dot_gate_lq = tr_gate_lq->vec_dot;
        L.vec_dot_up_lq = tr_up_lq->vec_dot;
        L.from_float_gate_lq = get_traits(tr_gate_lq->vec_dot_type)->from_float;
        L.from_float_up_lq = get_traits(tr_up_lq->vec_dot_type)->from_float;
        L.vdt_gate_lq = tr_gate_lq->vec_dot_type;
        L.vdt_up_lq = tr_up_lq->vec_dot_type;
        if (gate_mq) {
            L.vec_dot_gate_mq = tr_gate_mq->vec_dot;
            L.vec_dot_up_mq = tr_up_mq->vec_dot;
            L.from_float_gate_mq = get_traits(tr_gate_mq->vec_dot_type)->from_float;
            L.from_float_up_mq = get_traits(tr_up_mq->vec_dot_type)->from_float;
            L.vdt_gate_mq = tr_gate_mq->vec_dot_type;
            L.vdt_up_mq = tr_up_mq->vec_dot_type;
        }
        LLAMA_LOG_ERROR("%s: layer %3d: DNP paired HQ %s and LQ gate/up %s/%s\n",
                __func__, il, ggml_type_name(gate->type),
                ggml_type_name(gate_lq->type), ggml_type_name(up_lq->type));
    }

    if (L.mr4_enabled) {
        const int64_t pack_start = ggml_time_us();
        llama_dna_pack_mr4_gate_up(L);
        const size_t mr4_bytes =
            L.mr4_gate_blocks.size() * sizeof(dna_iq3_cxs2_block) +
            L.mr4_up_blocks.size() * sizeof(dna_iq3_cxs2_block) +
            L.mr4_gate_scales.size() + L.mr4_up_scales.size();
        LLAMA_LOG_ERROR("%s: layer %3d: MR=4 IQ3_CXS2 gate/up ready (%s) in %.0f ms, %.1f MiB\n",
                __func__, il, mr4_requested ? "runtime-packed where needed" : "model-preencoded",
                (ggml_time_us() - pack_start) / 1000.0,
                mr4_bytes / (1024.0*1024.0));
    }

    return slot.get();
}

llama_dna_layer * llama_dna::get_shared_layer(int il,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_b, const ggml_tensor * up_b, const ggml_tensor * down_b,
        const ggml_tensor * gate_s, const ggml_tensor * up_s, const ggml_tensor * down_s,
        enum llama_dna_act act) {
    // shared expert is the same dense FFN layout; reuse get_layer (its arch check
    // verifies ffn_gate/ffn_up/ffn_down of the layer, which is the shared expert for
    // MoE layers in gemma4/deepseek-style models)
    return get_layer(il, gate, up, down, gate_b, up_b, down_b, gate_s, up_s, down_s, act);
}

// ---- DNP calibration persistence -------------------------------------
// Binary format (little-endian, host-native POD):
//   header: char magic[8] "LLDNPCL1", u32 version=1, u32 flags
//   per saved layer/expert: i32 il, i32 expert (-1 = dense), i64 n_ff,
//     i64 n_embd, u32 flags (1 med/band, 2 mu, 4 welford, 8 active/run),
//     f32 m_est, f32 thresh_e, f64 preserved_e, u32 phase, u32 n_tok,
//     u32 dnp_refine_n, u32 n_tok_at_refine, u8 dnp_refined, then the
//     flagged vectors. Never-touched layers are skipped.
namespace {
struct dna_calib_key {
    int32_t il;
    int32_t expert;
    bool operator==(const dna_calib_key & o) const { return il == o.il && expert == o.expert; }
};
struct dna_calib_key_hash {
    size_t operator()(const dna_calib_key & k) const {
        return ((size_t) (uint32_t) k.il << 32) ^ (size_t) (uint32_t) (k.expert + 1);
    }
};
struct dna_calib_rec {
    int64_t n_ff = 0, n_embd = 0;
    uint32_t flags = 0;
    float m_est = 0.0f, thresh_e = 0.0f;
    double preserved_e = 1.0;
    uint32_t phase = 0, n_tok = 0, dnp_refine_n = 0, n_tok_at_refine = 0;
    uint8_t dnp_refined = 0;
    std::vector<float> med_est, band, mu;
    std::vector<float> gate_corr_a, gate_corr_b;
    std::vector<float> gate_sigma;
    std::vector<float> up_sigma, up_rms_inact, mu_sd;
    std::vector<double> w_sum, w_sum2;
    std::vector<uint8_t> active_prev;
    std::vector<uint16_t> dnp_inactive_run;
};
std::unordered_map<dna_calib_key, dna_calib_rec, dna_calib_key_hash> g_calib_cache;
bool g_calib_cache_loaded = false;

template <typename T>
bool dna_calib_read(std::ifstream & in, T & v) {
    return (bool) in.read(reinterpret_cast<char *> (&v), sizeof(T));
}
template <typename T>
bool dna_calib_read_vec(std::ifstream & in, std::vector<T> & v, size_t n) {
    v.assign(n, T{});
    return n == 0 || (bool) in.read(reinterpret_cast<char *> (v.data()), n * sizeof(T));
}
template <typename T>
void dna_calib_write(std::ofstream & out, const T & v) {
    out.write(reinterpret_cast<const char *> (&v), sizeof(T));
}
template <typename T>
void dna_calib_write_vec(std::ofstream & out, const std::vector<T> & v) {
    if (!v.empty()) {
        out.write(reinterpret_cast<const char *> (v.data()), v.size() * sizeof(T));
    }
}

const std::unordered_map<dna_calib_key, dna_calib_rec, dna_calib_key_hash> &
llama_dna_calib_records(const std::string & path) {
    static std::string loaded_path;
    if (!g_calib_cache_loaded || loaded_path != path) {
        g_calib_cache.clear();
        g_calib_cache_loaded = true;
        loaded_path = path;
        std::ifstream in(path, std::ios::binary);
        if (!in) {
            LLAMA_LOG_ERROR("%s: cannot open DNP calibration file '%s'\n", __func__, path.c_str());
            return g_calib_cache;
        }
        char magic[8] = {};
        uint32_t version = 0, hdr_flags = 0;
        if (!in.read(magic, 8) || memcmp(magic, "LLDNPCL1", 8) != 0 ||
            !dna_calib_read(in, version) || version != 1 || !dna_calib_read(in, hdr_flags)) {
            LLAMA_LOG_ERROR("%s: bad DNP calibration file '%s' (magic/version)\n", __func__, path.c_str());
            return g_calib_cache;
        }
        while (in) {
            int32_t il = 0, expert = 0;
            int64_t n_ff = 0, n_embd = 0;
            uint32_t flags = 0;
            dna_calib_rec rec;
            if (!dna_calib_read(in, il)) break;
            bool ok = dna_calib_read(in, expert) && dna_calib_read(in, n_ff) &&
                      dna_calib_read(in, n_embd) && dna_calib_read(in, flags);
            rec.n_ff = n_ff; rec.n_embd = n_embd; rec.flags = flags;
            ok = ok && dna_calib_read(in, rec.m_est) && dna_calib_read(in, rec.thresh_e) &&
                 dna_calib_read(in, rec.preserved_e) && dna_calib_read(in, rec.phase) &&
                 dna_calib_read(in, rec.n_tok) && dna_calib_read(in, rec.dnp_refine_n) &&
                 dna_calib_read(in, rec.n_tok_at_refine) && dna_calib_read(in, rec.dnp_refined);
            if (ok && (flags & 1u)) {
                ok = dna_calib_read_vec(in, rec.med_est, (size_t) n_ff) &&
                     dna_calib_read_vec(in, rec.band, (size_t) n_ff);
            }
            if (ok && (flags & 2u)) {
                ok = dna_calib_read_vec(in, rec.mu, (size_t) n_ff);
            }
            if (ok && (flags & 4u)) {
                ok = dna_calib_read_vec(in, rec.w_sum, (size_t) n_ff) &&
                     dna_calib_read_vec(in, rec.w_sum2, (size_t) n_ff);
            }
            if (ok && (flags & 8u)) {
                ok = dna_calib_read_vec(in, rec.active_prev, (size_t) n_ff) &&
                     dna_calib_read_vec(in, rec.dnp_inactive_run, (size_t) n_ff);
            }
            if (ok && (flags & 16u)) {
                ok = dna_calib_read_vec(in, rec.gate_corr_a, (size_t) n_ff) &&
                     dna_calib_read_vec(in, rec.gate_corr_b, (size_t) n_ff);
            }
            if (ok && (flags & 32u)) {
                ok = dna_calib_read_vec(in, rec.gate_sigma, (size_t) n_ff);
            }
            if (ok && (flags & 64u)) {
                ok = dna_calib_read_vec(in, rec.up_sigma, (size_t) n_ff);
            }
            if (ok && (flags & 128u)) {
                ok = dna_calib_read_vec(in, rec.up_rms_inact, (size_t) n_ff);
            }
            if (ok && (flags & 256u)) {
                ok = dna_calib_read_vec(in, rec.mu_sd, (size_t) n_ff);
            }
            if (!ok) break;
            g_calib_cache[{ il, expert }] = std::move(rec);
        }
        LLAMA_LOG_ERROR("%s: loaded %zu DNP calibration records from '%s'\n",
                __func__, g_calib_cache.size(), path.c_str());
    }
    return g_calib_cache;
}
} // namespace

void llama_dna::save_calibration() const {
    if (params.calib_save.empty()) {
        return;
    }
    std::ofstream out(params.calib_save, std::ios::binary | std::ios::trunc);
    if (!out) {
        LLAMA_LOG_ERROR("%s: cannot open DNP calibration save path '%s'\n", __func__, params.calib_save.c_str());
        return;
    }
    out.write("LLDNPCL1", 8);
    const uint32_t version = 1, hdr_flags = 0;
    dna_calib_write(out, version);
    dna_calib_write(out, hdr_flags);

    size_t n_saved = 0;
    auto save_layer = [&](const llama_dna_layer * L) {
        if (!L) {
            return;
        }
        const bool has_mb = !L->med_est.empty() && !L->band.empty() &&
                            (int64_t) L->med_est.size() == L->n_ff &&
                            (int64_t) L->band.size() == L->n_ff;
        const bool has_mu = (int64_t) L->mu.size() == L->n_ff && !L->mu.empty();
        const bool has_w = (int64_t) L->w_sum.size() == L->n_ff && !L->w_sum.empty();
        const bool has_act = (int64_t) L->active_prev.size() == L->n_ff && !L->active_prev.empty();
        const bool has_corr = (int64_t) L->gate_corr_a.size() == L->n_ff && !L->gate_corr_a.empty() &&
                              (int64_t) L->gate_corr_b.size() == L->n_ff;
        const bool has_sigma = (int64_t) L->gate_sigma.size() == L->n_ff && !L->gate_sigma.empty();
        const bool has_up_sigma = (int64_t) L->up_sigma.size() == L->n_ff && !L->up_sigma.empty();
        const bool has_up_rms = (int64_t) L->up_rms_inact.size() == L->n_ff && !L->up_rms_inact.empty();
        const bool has_mu_sd = (int64_t) L->mu_sd.size() == L->n_ff && !L->mu_sd.empty();
        const bool refined = L->dnp_refined || L->thresh_e != 0.0f ||
                             L->phase == LLAMA_DNA_PHASE_PREDICT;
        if (!refined && !has_mb && !has_w) {
            return; // never touched: nothing worth persisting
        }
        uint32_t flags = 0;
        if (has_mb) flags |= 1u;
        if (has_mu) flags |= 2u;
        if (has_w) flags |= 4u;
        if (has_act) flags |= 8u;
        if (has_corr) flags |= 16u;
        if (has_sigma) flags |= 32u;
        if (has_up_sigma) flags |= 64u;
        if (has_up_rms) flags |= 128u;
        if (has_mu_sd) flags |= 256u;
        const int32_t il = L->il;
        const int32_t expert = L->is_moe ? L->expert : -1;
        dna_calib_write(out, il);
        dna_calib_write(out, expert);
        dna_calib_write(out, L->n_ff);
        dna_calib_write(out, L->n_embd);
        dna_calib_write(out, flags);
        dna_calib_write(out, L->m_est);
        dna_calib_write(out, L->thresh_e);
        dna_calib_write(out, L->preserved_e);
        const uint32_t phase = (uint32_t) L->phase;
        const uint32_t n_tok = L->n_tok_next.load(std::memory_order_relaxed);
        dna_calib_write(out, phase);
        dna_calib_write(out, n_tok);
        dna_calib_write(out, L->dnp_refine_n);
        dna_calib_write(out, L->n_tok_at_refine);
        const uint8_t refined_u8 = L->dnp_refined ? 1 : 0;
        dna_calib_write(out, refined_u8);
        if (flags & 1u) {
            dna_calib_write_vec(out, L->med_est);
            dna_calib_write_vec(out, L->band);
        }
        if (flags & 2u) {
            dna_calib_write_vec(out, L->mu);
        }
        if (flags & 4u) {
            dna_calib_write_vec(out, L->w_sum);
            dna_calib_write_vec(out, L->w_sum2);
        }
        if (flags & 8u) {
            dna_calib_write_vec(out, L->active_prev);
            std::vector<uint16_t> runs((size_t) L->n_ff, 0);
            if ((int64_t) L->dnp_inactive_run.size() == L->n_ff) {
                runs = L->dnp_inactive_run;
            }
            dna_calib_write_vec(out, runs);
        }
        if (flags & 16u) {
            dna_calib_write_vec(out, L->gate_corr_a);
            dna_calib_write_vec(out, L->gate_corr_b);
        }
        if (flags & 32u) {
            dna_calib_write_vec(out, L->gate_sigma);
        }
        if (flags & 64u) {
            dna_calib_write_vec(out, L->up_sigma);
        }
        if (flags & 128u) {
            dna_calib_write_vec(out, L->up_rms_inact);
        }
        if (flags & 256u) {
            dna_calib_write_vec(out, L->mu_sd);
        }
        n_saved++;
    };
    for (const auto & [gate, L] : layers) {
        save_layer(L.get());
    }
    for (const auto & [down, experts] : moe_expert_layers) {
        for (const auto & [expert, L] : experts) {
            save_layer(L.get());
        }
    }
    out.flush();
    LLAMA_LOG_ERROR("%s: saved %zu DNP calibration records to '%s'\n",
            __func__, n_saved, params.calib_save.c_str());
}

void llama_dna::load_calibration_for(llama_dna_layer & L) {
    if (params.calib_load.empty()) {
        return;
    }
    // Sparse-down derived state (c0/down_blocks) is not persisted; only
    // DNP layers (nodown forced) or nodown DNA layers may restore.
    if (!L.is_dnp && !params.nodown) {
        return;
    }
    const auto & records = llama_dna_calib_records(params.calib_load);
    const dna_calib_key key{ L.il, L.is_moe ? L.expert : -1 };
    const auto it = records.find(key);
    if (it == records.end()) {
        return;
    }
    const dna_calib_rec & rec = it->second;
    if (rec.n_ff != L.n_ff || rec.n_embd != L.n_embd) {
        LLAMA_LOG_ERROR("%s: layer %d expert %d: DNP calibration shape mismatch (n_ff %lld vs %lld), skipping\n",
                __func__, L.il, L.expert, (long long) rec.n_ff, (long long) L.n_ff);
        return;
    }
    if (rec.flags & 1u) {
        L.med_est = rec.med_est;
        L.band = rec.band;
    }
    if (rec.flags & 2u) {
        L.mu = rec.mu;
    }
    if (rec.flags & 4u) {
        L.w_sum = rec.w_sum;
        L.w_sum2 = rec.w_sum2;
    }
    if (rec.flags & 8u) {
        L.active_prev = rec.active_prev;
        L.dnp_inactive_run = rec.dnp_inactive_run;
    }
    if (rec.flags & 16u) {
        L.gate_corr_a = rec.gate_corr_a;
        L.gate_corr_b = rec.gate_corr_b;
    }
    if (rec.flags & 32u) {
        L.gate_sigma = rec.gate_sigma;
    }
    if (rec.flags & 64u) {
        L.up_sigma = rec.up_sigma;
    }
    if (rec.flags & 128u) {
        L.up_rms_inact = rec.up_rms_inact;
    }
    if (rec.flags & 256u) {
        L.mu_sd = rec.mu_sd;
    }
    L.m_est = rec.m_est;
    L.thresh_e = rec.thresh_e;
    L.preserved_e = rec.preserved_e;
    L.dnp_refined = rec.dnp_refined != 0;
    L.dnp_refine_n = rec.dnp_refine_n;
    L.n_tok_at_refine = rec.n_tok_at_refine;
    L.n_tok_next.store(rec.n_tok, std::memory_order_relaxed);
    L.n_tok = rec.n_tok;
    if (rec.phase == (uint32_t) LLAMA_DNA_PHASE_PREDICT) {
        L.phase = LLAMA_DNA_PHASE_PREDICT;
    }
}

uint32_t llama_dna::update() {
    // Epoch must change whenever any layer's phase changes: the reused graph bakes in
    // op_observe's STATS vs BIAS branch and the dense-vs-route topology.
    auto update_layer = [&](llama_dna_layer * L) {
        if (!L) {
            return;
        }
        // Layers finalize independently (option 1, 2026-11-17): each layer's
        // n_tok counts its own routed tokens, and the stats/bias phases for
        // that layer advance as soon as it reaches n_calib. A global barrier
        // (all layers must reach n_calib in the same phase) stalled perplexity
        // forever: layer 34's 1-token ubatch never accumulates 4096 tokens,
        // so no layer left phase STATS/BIAS and DNA never predicted. Per-layer
        // finalize matches the actual dependency: med_est/band/mu/c0 are
        // per-layer, and the graph reuse key (epoch) only needs to change when
        // *that* layer's topology changes.
        const uint32_t n_tok_prev = L->n_tok;
        L->n_tok = L->n_tok_next.load(std::memory_order_relaxed);
        L->n_read = L->n_tok;
        L->n_slot = L->n_slot + (L->n_tok > n_tok_prev ? L->n_tok - n_tok_prev : 0);

        // DNP-only: no calibration phases. Refine med_est/band online at
        // milestone routed-token counts (anneals from the all-HQ safe
        // default to the safe threshold fitted on observed activations).
        if (params.dnp_only) {
            const uint32_t have = L->n_tok_next.load(std::memory_order_relaxed);
            L->dnp_refine_n = have;
            static const uint32_t milestones[] = { 8, 32, 128, 512, 2048 };
            for (uint32_t m : milestones) {
                if (have >= m && (!L->dnp_refined || L->n_tok_at_refine < m)) {
                    // recompute with the accumulated Welford sums
                    L->n_tok_at_refine = m;
                    llama_dna_refine_dnp_layer(*L);
                    break;
                }
            }
            return;
        }

        // Note: perplexity clears the KV cache per chunk (llama_memory_clear),
        // but that does NOT touch DNA state. DNA's phase counters live in
        // llama_dna_layer (n_tok/n_tok_next/n_slot), not in the KV cache, so
        // they persist across chunks. The layer's graph topology for a chunk
        // is rebuilt when epoch changes; the previous chunk's graph is invalid
        // as soon as one layer flips phase. No reset is needed, and no reset
        // should be added - calibration is a property of the trained weights'
        // activation distribution, not of the current chunk's KV state.
        if (L->phase == LLAMA_DNA_PHASE_STATS && L->n_tok >= params.n_calib) {
            llama_dna_finalize_stats(*L);
            L->phase = LLAMA_DNA_PHASE_BIAS;
            L->n_tok = 0;
            L->n_tok_next.store(0, std::memory_order_relaxed);
            L->n_slot = 0;
            epoch++;
        } else if (L->phase == LLAMA_DNA_PHASE_BIAS && L->n_tok >= params.n_calib) {
            llama_dna_finalize_bias(*L);
            // Step-4: finalize_bias packed the sparse down (incl. LQ tier
            // when down_ladder); down_blocks presence selects the path.
            L->phase = LLAMA_DNA_PHASE_PREDICT;
            if (L->is_dnp) {
                L->active_prev.assign((size_t) L->n_ff, 1);
            }
            llama_dna_release_calibration_state(*L);
            L->n_tok = 0;
            L->n_tok_next.store(0, std::memory_order_relaxed);
            L->n_slot = 0;
            epoch++;
        }
    };
    for (auto & [gate, L] : layers) {
        update_layer(L.get());
    }
    for (auto & [down, experts] : moe_expert_layers) {
        for (auto & [expert, L] : experts) {
            update_layer(L.get());
        }
    }
    return epoch;
}

bool llama_dna::layer_is_predict(const llama_dna_layer * layer) {
    return layer && layer->phase == LLAMA_DNA_PHASE_PREDICT;
}



// MoE: one dna_layer per expert. gate_up_exps is [n_embd, 2*n_ff, n_expert] PAR
// (gate rows 0..n_ff-1, up rows n_ff..2*n_ff-1); when null, gate_exps/up_exps are
// the separate [n_embd, n_ff, n_expert] tensors. down_exps is [n_ff, n_embd, n_expert].
// Per-expert layers are keyed by the down_exps tensor and expert index.
llama_dna_layer * llama_dna::get_moe_expert(int il, int expert,
        const ggml_tensor * gate_up_exps, const ggml_tensor * gate_exps, const ggml_tensor * up_exps,
        const ggml_tensor * down_exps, enum llama_dna_act act) {
    auto & expert_layers = moe_expert_layers[down_exps];
    auto it = expert_layers.find(expert);
    if (it != expert_layers.end()) {
        return it->second.get();
    }
    auto & slot = expert_layers[expert];

    auto reject = [&](const char * why) -> llama_dna_layer * {
        LLAMA_LOG_ERROR("%s: layer %d expert %d: DNA disabled: %s\n", __func__, il, expert, why);
        return nullptr;
    };

    const ggml_tensor * gate_w = gate_up_exps ? gate_up_exps : gate_exps;
    const ggml_tensor * up_w   = gate_up_exps ? gate_up_exps : up_exps;
    if (!gate_w || !up_w || !down_exps) {
        return reject("missing expert weights");
    }
    if (!llama_dna_row_is_readable(gate_w) || !llama_dna_row_is_readable(up_w) || !llama_dna_row_is_readable(down_exps)) {
        return reject("weights are not in plain host memory");
    }
    const int64_t n_embd = gate_w->ne[0];
    const int64_t n_ff2  = gate_w->ne[1];
    const int64_t n_expert = gate_w->ne[2];
    if (expert < 0 || expert >= n_expert) {
        return reject("expert out of range");
    }
    if (gate_w->ne[3] != 1 || up_w->ne[3] != 1 || down_exps->ne[3] != 1) {
        return reject("unexpected expert tensor rank");
    }
    if (gate_up_exps && n_ff2 % 2 != 0) {
        return reject("merged gate/up tensor has an odd row count");
    }
    const int64_t n_ff = gate_up_exps ? n_ff2 / 2 : n_ff2;
    if (up_w->ne[0] != n_embd || up_w->ne[1] != (gate_up_exps ? n_ff2 : n_ff) ||
        up_w->ne[2] != n_expert) {
        return reject("unexpected expert up shape");
    }
    if (!gate_up_exps &&
        (gate_w->ne[2] != up_w->ne[2] || gate_w->ne[1] != up_w->ne[1])) {
        return reject("unexpected expert gate shape");
    }
    if (down_exps->ne[0] != n_ff || down_exps->ne[1] != n_embd || down_exps->ne[2] != n_expert) {
        return reject("unexpected expert down shape");
    }
    const ggml_tensor * gate_lq_w = nullptr;
    const ggml_tensor * up_lq_w = nullptr;
    bool gate_up_exps_lq = false;
    if (params.model_lq) {
        if (il < 0 || (size_t) il >= params.model_lq->layers.size()) {
            return reject("LQ layer index out of range");
        }
        const auto & lq_layer = params.model_lq->layers[il];
        gate_up_exps_lq = lq_layer.ffn_gate_up_exps != nullptr;
        gate_lq_w = gate_up_exps_lq ? lq_layer.ffn_gate_up_exps : lq_layer.ffn_gate_exps;
        up_lq_w = gate_up_exps_lq ? lq_layer.ffn_gate_up_exps : lq_layer.ffn_up_exps;
        if (!llama_dna_row_is_readable(gate_lq_w) || !llama_dna_row_is_readable(up_lq_w)) {
            return reject("LQ expert gate/up weights are not in plain host memory");
        }
        const int64_t lq_gate_rows = gate_up_exps_lq ? gate_lq_w->ne[1] / 2 : gate_lq_w->ne[1];
        const int64_t lq_up_rows = gate_up_exps_lq ? up_lq_w->ne[1] / 2 : up_lq_w->ne[1];
        if (gate_lq_w->ne[0] != n_embd || up_lq_w->ne[0] != n_embd ||
            gate_lq_w->ne[2] != n_expert || up_lq_w->ne[2] != n_expert ||
            lq_gate_rows != n_ff || lq_up_rows != n_ff ||
            (gate_up_exps_lq && (gate_lq_w->ne[1] % 2 != 0 || up_lq_w != gate_lq_w))) {
            return reject("LQ expert gate/up shapes do not match HQ");
        }
    }
    // Step-4 down ladder: pair the LQ down_exps tensor.
    const ggml_tensor * down_lq_w = nullptr;
    float down_s_lq_w = 1.0f;
    if (params.model_lq && params.down_ladder) {
        if (il < 0 || (size_t) il >= params.model_lq->layers.size()) {
            return reject("LQ layer index out of range");
        }
        down_lq_w = params.model_lq->layers[il].ffn_down_exps;
        if (!llama_dna_row_is_readable(down_lq_w)) {
            return reject("LQ down_exps weights are not in plain host memory");
        }
        if (down_lq_w->ne[0] != n_ff || down_lq_w->ne[1] != n_embd ||
            down_lq_w->ne[2] != n_expert) {
            return reject("LQ down_exps shapes do not match HQ");
        }
        down_s_lq_w = 1.0f; // no LQ down scale tensor in current archs
    }
    const ggml_tensor * gate_mq_w = nullptr;
    const ggml_tensor * up_mq_w = nullptr;
    bool gate_up_exps_mq = false;
    if (params.model_mq && params.ablate == 6) {
        if (il < 0 || (size_t) il >= params.model_mq->layers.size()) {
            return reject("MQ layer index out of range");
        }
        const auto & mq_layer = params.model_mq->layers[il];
        gate_up_exps_mq = mq_layer.ffn_gate_up_exps != nullptr;
        gate_mq_w = gate_up_exps_mq ? mq_layer.ffn_gate_up_exps : mq_layer.ffn_gate_exps;
        up_mq_w = gate_up_exps_mq ? mq_layer.ffn_gate_up_exps : mq_layer.ffn_up_exps;
        if (!llama_dna_row_is_readable(gate_mq_w) || !llama_dna_row_is_readable(up_mq_w)) {
            return reject("MQ expert gate/up weights are not in plain host memory");
        }
        const int64_t mq_gate_rows = gate_up_exps_mq ? gate_mq_w->ne[1] / 2 : gate_mq_w->ne[1];
        const int64_t mq_up_rows = gate_up_exps_mq ? up_mq_w->ne[1] / 2 : up_mq_w->ne[1];
        if (gate_mq_w->ne[0] != n_embd || up_mq_w->ne[0] != n_embd ||
            gate_mq_w->ne[2] != n_expert || up_mq_w->ne[2] != n_expert ||
            mq_gate_rows != n_ff || mq_up_rows != n_ff ||
            (gate_up_exps_mq && (gate_mq_w->ne[1] % 2 != 0 || up_mq_w != gate_mq_w))) {
            return reject("MQ expert gate/up shapes do not match HQ");
        }
    }
    if (n_embd % 64 != 0) {
        return reject("n_embd is not a multiple of 64");
    }
    if (!params.model_lq) {
        if (n_embd % ggml_blck_size(params.pred_type) != 0) {
            return reject("n_embd is not a multiple of the predictor block size");
        }
        const ggml_type_traits_cpu * tr_pred = get_traits(params.pred_type);
        if (!tr_pred || !tr_pred->vec_dot) {
            return reject("no CPU vec_dot for the predictor type");
        }
        const ggml_type_traits_cpu * tr_pred_vdt = get_traits(tr_pred->vec_dot_type);
        if (!tr_pred_vdt || !tr_pred_vdt->from_float) {
            return reject("no CPU from_float for the predictor activation type");
        }
    }
    const ggml_type_traits_cpu * tr_gate = get_traits(gate_w->type);
    const ggml_type_traits_cpu * tr_up   = get_traits(up_w->type);
    if (!tr_gate->vec_dot || !tr_up->vec_dot) {
        return reject("no CPU dot product for the expert gate/up types");
    }
    if (!get_traits(tr_gate->vec_dot_type)->from_float || !get_traits(tr_up->vec_dot_type)->from_float) {
        return reject("no CPU quantization for the expert gate/up activation types");
    }
    const ggml_type_traits_cpu * tr_gate_lq = nullptr;
    const ggml_type_traits_cpu * tr_up_lq = nullptr;
    if (params.model_lq) {
        tr_gate_lq = get_traits(gate_lq_w->type);
        tr_up_lq = get_traits(up_lq_w->type);
        if (!tr_gate_lq || !tr_gate_lq->vec_dot || !tr_up_lq || !tr_up_lq->vec_dot ||
            n_embd % ggml_blck_size(gate_lq_w->type) != 0 ||
            n_embd % ggml_blck_size(up_lq_w->type) != 0) {
            return reject("no compatible CPU dot product for the LQ expert weights");
        }
        const auto * gate_vdt = get_traits(tr_gate_lq->vec_dot_type);
        const auto * up_vdt = get_traits(tr_up_lq->vec_dot_type);
        if (!gate_vdt || !gate_vdt->from_float || !up_vdt || !up_vdt->from_float) {
            return reject("no CPU activation quantization for the LQ expert weights");
        }
    }
    const ggml_type_traits_cpu * tr_gate_mq = nullptr;
    const ggml_type_traits_cpu * tr_up_mq = nullptr;
    if (gate_mq_w) {
        tr_gate_mq = get_traits(gate_mq_w->type);
        tr_up_mq = get_traits(up_mq_w->type);
        if (!tr_gate_mq || !tr_gate_mq->vec_dot || !tr_up_mq || !tr_up_mq->vec_dot ||
            n_embd % ggml_blck_size(gate_mq_w->type) != 0 ||
            n_embd % ggml_blck_size(up_mq_w->type) != 0 ||
            !get_traits(tr_gate_mq->vec_dot_type)->from_float ||
            !get_traits(tr_up_mq->vec_dot_type)->from_float) {
            return reject("no compatible CPU dot product for the MQ expert weights");
        }
    }

    slot = std::make_unique<llama_dna_layer>();
    llama_dna_layer & L = *slot;

    L.params   = &params;
    L.il       = il;
    L.act      = act;
    L.n_embd   = n_embd;
    L.n_ff     = n_ff;
    L.is_moe   = true;
    L.expert   = expert;
    L.gate_up_exps = gate_up_exps;
    // for packing/layout; rows are expert slices (see pack_gate in this function)
    L.gate     = gate_w;
    L.up       = up_w;
    L.down     = down_exps;
    L.is_dnp   = params.dnp_only || params.has_dnp_lq;
    L.gate_lq  = gate_lq_w;
    L.up_lq    = up_lq_w;
    L.gate_up_exps_lq = gate_up_exps_lq;
    L.gate_mq  = gate_mq_w;
    L.up_mq    = up_mq_w;
    L.gate_up_exps_mq = gate_up_exps_mq;
    L.down_lq  = down_lq_w;
    L.down_s_lq = down_s_lq_w;

    L.vec_dot_gate    = tr_gate->vec_dot;
    L.vec_dot_up      = tr_up->vec_dot;
    L.vdt_gate        = tr_gate->vec_dot_type;
    L.vdt_up          = tr_up->vec_dot_type;
    L.from_float_gate = get_traits(tr_gate->vec_dot_type)->from_float;
    L.from_float_up   = get_traits(tr_up->vec_dot_type)->from_float;
    if (L.is_dnp) {
        L.vec_dot_gate_lq = tr_gate_lq->vec_dot;
        L.vec_dot_up_lq = tr_up_lq->vec_dot;
        L.vdt_gate_lq = tr_gate_lq->vec_dot_type;
        L.vdt_up_lq = tr_up_lq->vec_dot_type;
        L.from_float_gate_lq = get_traits(L.vdt_gate_lq)->from_float;
        L.from_float_up_lq = get_traits(L.vdt_up_lq)->from_float;
        if (gate_mq_w) {
            L.vec_dot_gate_mq = tr_gate_mq->vec_dot;
            L.vec_dot_up_mq = tr_up_mq->vec_dot;
            L.vdt_gate_mq = tr_gate_mq->vec_dot_type;
            L.vdt_up_mq = tr_up_mq->vec_dot_type;
            L.from_float_gate_mq = get_traits(L.vdt_gate_mq)->from_float;
            L.from_float_up_mq = get_traits(L.vdt_up_mq)->from_float;
        }
    }

    llama_dna_init_layer_traits(this, L);

    if (!L.is_dnp) {
        std::vector<float> wf(L.n_embd);
        const ggml_type_traits * tr = ggml_get_type_traits(L.params->pred_type);
        const bool use_flat_imatrix = llama_dna_uses_flat_imatrix(L.params->pred_type);
        std::vector<float> flat_imatrix;
        if (use_flat_imatrix) {
            flat_imatrix.assign((size_t) L.n_embd, 1.0f);
        }
        GGML_ASSERT(use_flat_imatrix || tr->from_float_ref);
        L.pred_q.assign((size_t) L.n_ff*L.pred_row_size, 0);
        for (int64_t i = 0; i < L.n_ff; ++i) {
            const ggml_tensor * src = gate_up_exps ? gate_up_exps : gate_exps;
            const char * row = (const char *) src->data + expert*src->nb[2] + i*src->nb[1];
            const ggml_type_traits * wtr = ggml_get_type_traits(src->type);
            wtr->to_float(row, wf.data(), L.n_embd);
            void * dst = L.pred_q.data() + i*L.pred_row_size;
            if (use_flat_imatrix) {
                ggml_quantize_chunk(L.params->pred_type, wf.data(), dst, 0, 1, L.n_embd, flat_imatrix.data());
            } else {
                tr->from_float_ref(wf.data(), dst, L.n_embd);
            }
        }
    }

    if (L.is_dnp) {
        LLAMA_LOG_ERROR("%s: layer %3d expert %d: DNP paired HQ %s and LQ gate/up %s/%s\n",
                __func__, il, expert, ggml_type_name(gate_w->type),
                ggml_type_name(gate_lq_w->type), ggml_type_name(up_lq_w->type));
    } else {
        LLAMA_LOG_ERROR("%s: layer %3d expert %d: packed gate %s [%" PRId64 ", %" PRId64 "] with pred %s into %.1f MiB (%.2f bpw)\n",
                __func__, il, expert, ggml_type_name(gate_w->type), n_embd, n_ff,
                ggml_type_name(params.pred_type),
                llama_dna_pred_bytes(L) / (1024.0*1024.0),
                8.0*llama_dna_pred_bytes(L) / ((double) n_embd*n_ff));
    }

    return slot.get();
}

llama_dna_moe_layer * llama_dna::get_moe_layer(int il,
        const ggml_tensor * gate_up_exps, const ggml_tensor * gate_exps, const ggml_tensor * up_exps,
        const ggml_tensor * down_exps, enum llama_dna_act act) {
    const ggml_tensor * key = down_exps ? down_exps : gate_up_exps;
    auto it = moe_layers.find(key);
    if (it != moe_layers.end()) {
        return it->second.get();
    }
    auto & slot = moe_layers[key];
    slot = std::make_unique<llama_dna_moe_layer>();
    llama_dna_moe_layer & M = *slot;
    M.il = il;
    const ggml_tensor * ref = gate_up_exps ? gate_up_exps : (gate_exps ? gate_exps : up_exps);
    M.n_expert = ref ? (int) ref->ne[2] : 0;
    M.experts.assign(M.n_expert, nullptr);
    for (int e = 0; e < M.n_expert; ++e) {
        M.experts[e] = get_moe_expert(il, e, gate_up_exps, gate_exps, up_exps, down_exps, act);
    }
    return slot.get();
}

void llama_dna::print_stats() const {
    auto print_layer = [](const llama_dna_layer * L) {
        if (!L) {
            return;
        }
        const uint64_t n_tok = L->pred_tok.load();
        if (n_tok == 0) {
            if (L->is_moe) {
                LLAMA_LOG_ERROR("llama_dna::print_stats: layer %3d expert %d: phase %d, %u calibration tokens\n",
                        L->il, L->expert, (int) L->phase, L->n_tok);
            } else {
                LLAMA_LOG_ERROR("llama_dna::print_stats: layer %3d: phase %d, %u calibration tokens\n",
                        L->il, (int) L->phase, L->n_tok);
            }
            return;
        }
        if (L->is_moe) {
            LLAMA_LOG_ERROR("llama_dna::print_stats: layer %3d expert %d: %" PRIu64 " routed tokens predicted, active = %.1f%%, HQ = %" PRIu64 ", LQ = %" PRIu64 ", mu = %" PRIu64 ", border = %" PRIu64 ", downHQ = %" PRIu64 ", downLQ = %" PRIu64 ", T_e = %.3f, R_e = %.3f\n",
                    L->il, L->expert, n_tok,
                    100.0 * (double) L->pred_act.load() / ((double) n_tok * L->n_ff),
                    L->pred_hq.load(), L->pred_lq.load(), L->pred_mu.load(), L->pred_border.load(),
                    L->pred_down_hq.load(), L->pred_down_lq.load(),
                    (double) L->thresh_e, L->preserved_e);
        } else {
            LLAMA_LOG_ERROR("llama_dna::print_stats: layer %3d: %" PRIu64 " tokens predicted, active = %.1f%%, per token: observe %.3f ms, route %.3f ms, down %.3f ms\n",
                    L->il, n_tok, 100.0 * (double) L->pred_act.load() / ((double) n_tok * L->n_ff),
                    L->t_observe_us / (1000.0 * 2 * L->params->n_calib), L->t_route_us / (1000.0 * n_tok), L->t_down_us / (1000.0 * n_tok));
        }
    };
    for (const auto & [gate, L] : layers) {
        print_layer(L.get());
    }
    for (const auto & [down, experts] : moe_expert_layers) {
        for (const auto & [expert, L] : experts) {
            print_layer(L.get());
        }
    }
}

llama_dna_stats llama_dna::get_stats() const {
    llama_dna_stats s;
    s.enabled = true;
    s.calib_total = params.dnp_only ? 0 : 2 * params.n_calib;

    if (layers.empty() && moe_expert_layers.empty()) {
        return s;
    }

    std::vector<const llama_dna_layer *> states;
    auto add_state = [&](const llama_dna_layer * L) {
        if (!L) {
            s.n_layers_off++;
            return;
        }
        states.push_back(L);
        s.n_layers_on++;
        s.meas_mlp_up += L->meas_mlp_up.load();
        s.meas_mlp_gate += L->meas_mlp_gate.load();
        s.meas_mlp_down += L->meas_mlp_down.load();
        s.pred_lq += L->pred_lq.load();
        s.pred_hq += L->pred_hq.load();
        s.pred_mu += L->pred_mu.load();
        s.pred_border += L->pred_border.load();
        s.pred_mq += L->pred_mq.load();
        s.pred_down_hq += L->pred_down_hq.load();
        s.pred_down_lq += L->pred_down_lq.load();
        if (L->thresh_e > 0.0f) {
            if (s.thresh_avg == 0.0 && s.thresh_max == 0.0) {
                s.r_min = s.r_max = L->preserved_e;
                s.thresh_min = s.thresh_max = (double) L->thresh_e;
            }
            s.r_min = std::min(s.r_min, L->preserved_e);
            s.r_max = std::max(s.r_max, L->preserved_e);
            s.r_avg += L->preserved_e;
            s.thresh_min = std::min(s.thresh_min, (double) L->thresh_e);
            s.thresh_max = std::max(s.thresh_max, (double) L->thresh_e);
            s.thresh_avg += (double) L->thresh_e;
            s.n_thresh_solved++;
        }
        switch (L->phase) {
            case LLAMA_DNA_PHASE_STATS:
                s.n_phase_stats++;
                break;
            case LLAMA_DNA_PHASE_BIAS:
                s.n_phase_bias++;
                break;
            case LLAMA_DNA_PHASE_PREDICT:
                s.n_phase_predict++;
                break;
        }
    };
    for (const auto & [gate, L] : layers) {
        add_state(L.get());
    }
    bool moe_state_off = false;
    for (const auto & [down, experts] : moe_expert_layers) {
        for (const auto & [expert, L] : experts) {
            moe_state_off = moe_state_off || !L;
            add_state(L.get());
        }
    }

    bool all_predict = !states.empty() && !moe_state_off;
    uint32_t calib_done = s.calib_total;
    for (const llama_dna_layer * L : states) {
        if (L->phase != LLAMA_DNA_PHASE_PREDICT) {
            all_predict = false;
            const uint32_t done = L->phase == LLAMA_DNA_PHASE_STATS ? L->n_tok : params.n_calib + L->n_tok;
            calib_done = std::min(calib_done, done);
        }
        const uint64_t n_tok = L->pred_tok.load();
        if (n_tok > 0) {
            const double act = 100.0 * (double) L->pred_act.load() / ((double) n_tok * L->n_ff);
            if (s.pred_tokens == 0) {
                s.act_min = s.act_max = act;
                s.pred_tokens = n_tok;
            } else {
                s.act_min = std::min(s.act_min, act);
                s.act_max = std::max(s.act_max, act);
                s.pred_tokens = std::max(s.pred_tokens, n_tok);
            }
        }
    }

    s.calib_done = all_predict ? s.calib_total : (moe_state_off ? 0 : calib_done);

    {
        double sum = 0.0;
        int n = 0;
        for (const llama_dna_layer * L : states) {
            if (L->pred_tok.load() == 0) continue;
            const double act = 100.0 * (double) L->pred_act.load() / ((double) L->pred_tok.load() * L->n_ff);
            sum += act;
            n++;
            s.pred_tokens = std::max(s.pred_tokens, (uint64_t) L->pred_tok.load());
        }
        s.act_avg = n > 0 ? sum / n : 0.0;
    }

    if (s.n_thresh_solved > 0) {
        s.r_avg /= (double) s.n_thresh_solved;
        s.thresh_avg /= (double) s.n_thresh_solved;
    }

    return s;
}

bool llama_dna::moe_is_predict(const llama_dna_moe_layer * moe) {
    if (!moe || moe->experts.empty()) {
        return false;
    }
    for (llama_dna_layer * L : moe->experts) {
        if (!L || L->phase != LLAMA_DNA_PHASE_PREDICT) {
            return false;
        }
    }
    return true;
}

void llama_dna::reset_measurement() {
    auto reset_layer = [](llama_dna_layer * L) {
        if (L) {
            L->meas_mlp_up.store(0);
            L->meas_mlp_gate.store(0);
            L->meas_mlp_down.store(0);
        }
    };
    for (const auto & [gate, L] : layers) {
        reset_layer(L.get());
    }
    for (const auto & [down, experts] : moe_expert_layers) {
        for (const auto & [expert, L] : experts) {
            reset_layer(L.get());
        }
    }
}

void llama_dna::print_turn_stats() const {
    llama_dna_stats s = get_stats();
    // ALWAYS visible at ERROR level so the CLI (verbosity default ERROR) actually prints it.
    // Priority: if DNA is enabled, this line must surface, even without -lv 3.
    // LLAMA_LOG_ERROR is LOG_LEVEL_ERROR (1) <= threshold (1 by default).
    if (params.dnp_only || (s.n_phase_predict > 0 && s.calib_done >= s.calib_total)) {
        LLAMA_LOG_ERROR("DNA on (%d/%d layer/expert states) — prediction: %" PRIu64 " tokens, active min %.1f%% avg %.1f%% max %.1f%%\n",
                s.n_layers_on, s.n_layers_on + s.n_layers_off, s.pred_tokens, s.act_min, s.act_avg, s.act_max);
        if (s.pred_hq + s.pred_lq + s.pred_mu > 0) {
            const double tot = (double) (s.pred_hq + s.pred_lq + s.pred_mu);
            LLAMA_LOG_ERROR("DNP use: %" PRIu64 " HQ evals (%.1f%%), %" PRIu64 " LQ evals (%.1f%%), %" PRIu64 " mu-skip (%.1f%%), borderline HQ dots = %" PRIu64 " (%.1f%% of gate evals)\n",
                    s.pred_hq, 100.0 * (double) s.pred_hq / tot,
                    s.pred_lq, 100.0 * (double) s.pred_lq / tot,
                    s.pred_mu, 100.0 * (double) s.pred_mu / tot,
                    s.pred_border, 100.0 * (double) s.pred_border / tot);
            LLAMA_LOG_ERROR("DNP MQ dots = %" PRIu64 " (%.1f%% of gate evals)\n",
                    s.pred_mq, 100.0 * (double) s.pred_mq / tot);
            if (s.pred_down_hq + s.pred_down_lq > 0) {
                const double dtot = (double) (s.pred_down_hq + s.pred_down_lq);
                LLAMA_LOG_ERROR("DNP down tiers: HQ = %" PRIu64 " (%.1f%%), LQ = %" PRIu64 " (%.1f%% of active neurons)\n",
                        s.pred_down_hq, 100.0 * (double) s.pred_down_hq / dtot,
                        s.pred_down_lq, 100.0 * (double) s.pred_down_lq / dtot);
            }
        }
        if (s.n_thresh_solved > 0) {
            LLAMA_LOG_ERROR("DNP per-expert T: R preserved min %.3f avg %.3f max %.3f, T_e min %.3f avg %.3f max %.3f (%u experts)\n",
                    s.r_min, s.r_avg, s.r_max,
                    s.thresh_min, s.thresh_avg, s.thresh_max, s.n_thresh_solved);
        }
    } else {
        LLAMA_LOG_ERROR("DNA on (%d/%d layer/expert states) — calibration %u/%u (stats %d, bias %d, predict %d)\n",
                s.n_layers_on, s.n_layers_on + s.n_layers_off, s.calib_done, s.calib_total,
                s.n_phase_stats, s.n_phase_bias, s.n_phase_predict);
    }
}

//
// custom ops
//

void llama_dna::op_observe(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_layer & L = *(llama_dna_layer *) userdata;

    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * go = dst->src[1];
    const ggml_tensor * uo = dst->src[2];

    const int64_t n_tokens = x->ne[1];
    const int64_t i0 = L.n_ff*ith/nth;
    const int64_t i1 = L.n_ff*(ith + 1)/nth;

    const int R = LLAMA_DNA_RESERVOIR;

    const int64_t t_start = ggml_time_us();

    thread_local std::vector<uint8_t> xq_pred;
    xq_pred.resize(ggml_row_size(L.pred_vdt, L.n_embd));
    thread_local std::vector<uint8_t> xq_up_lq;
    if (L.is_dnp) {
        xq_up_lq.resize(ggml_row_size(L.vdt_up_lq, L.n_embd));
    }

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xr = (const float *) ((const char *) x->data  + t*x->nb[1]);
        const float * gr = (const float *) ((const char *) go->data + t*go->nb[1]);
        const float * ur = (const float *) ((const char *) uo->data + t*uo->nb[1]);

        L.pred_from_float(xr, xq_pred.data(), L.n_embd);
        if (L.is_dnp) {
            L.from_float_up_lq(xr, xq_up_lq.data(), L.n_embd);
        }

        const uint32_t k = L.n_slot + (uint32_t) t; // global reservoir index in this phase; n_tok_next accumulates across ubatches

        for (int64_t i = i0; i < i1; ++i) {
            const float ge = llama_dna_estimate(L, i, xq_pred.data());
            const float g  = gr[i];

            if (L.phase == LLAMA_DNA_PHASE_STATS) {
                llama_dna_reservoir_push(L.res.data()     + i*R, (uint32_t) (2*i),     k, g);
                llama_dna_reservoir_push(L.res_est.data() + i*R, (uint32_t) (2*i + 1), k, ge);
                L.sum_g[i]      += g;
                L.sum_g2[i]     += (double) g*g;
                L.sum_ge[i]     += ge;
                L.sum_ge2[i]    += (double) ge*ge;
                L.sum_gge[i]    += (double) g*ge;
                L.sum_abs_ge[i] += fabsf(ge);
                if (L.is_dnp) {
                    const float u  = ur[i];
                    const float ue = llama_dna_estimate_up_lq(L, i, xq_up_lq.data());
                    L.sum_u[i]  += u;
                    L.sum_u2[i] += (double) u*u;
                    L.sum_ue[i] += ue;
                    L.sum_ue2[i] += (double) ue*ue;
                    L.sum_uue[i] += (double) u*ue;
                }
            } else {
                const float h   = llama_dna_act(L.act, g) * ur[i];
                const float dev = fabsf(ge - L.med_est[i]);
                L.sum_h2[i] += (double) h*h;
                if (dev < L.band[i]) {
                    L.mu_sum[i] += h;
                    L.mu_sum2[i] += (double) h*h;
                    L.sum_u2_inact[i] += (double) ur[i] * (double) ur[i];
                    L.mu_cnt[i]++;
                } else {
                    L.sum_h2_act[i] += (double) h*h;
                    L.n_act[i]++;
                }
                llama_dna_reservoir_push(L.res.data() + i*R, (uint32_t) (2*i), k, L.band[i] > 0.0f ? dev / L.band[i] : 0.0f);
            }
        }
    }

    if (ith == 0) {
        L.n_tok_next.fetch_add((uint32_t) n_tokens, std::memory_order_relaxed); // update() syncs between ubatches
        L.t_observe_us += ggml_time_us() - t_start;
    }
}

void llama_dna::op_route(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_layer & L = *(llama_dna_layer *) userdata;

    const ggml_tensor * x = dst->src[0];

    const int64_t n_tokens = x->ne[1];
    const int64_t i0 = L.n_ff*ith/nth;
    const int64_t i1 = L.n_ff*(ith + 1)/nth;

    const int64_t t_start = ggml_time_us();

    if (L.is_dnp) {
        GGML_ASSERT(n_tokens == 1);
        llama_dna_ensure_down_packed(L);
        const float * xr = (const float *) x->data;
        float * out = (float *) dst->data;

        thread_local llama_dna_xq_cache xq;
        xq.size = 0;
        const void * xq_gate_hq = xq.get(L.vdt_gate, L.from_float_gate, xr, L.n_embd);
        const void * xq_gate_lq = xq.get(L.vdt_gate_lq, L.from_float_gate_lq, xr, L.n_embd);
        const void * xq_up_hq = xq.get(L.vdt_up, L.from_float_up, xr, L.n_embd);
        const void * xq_up_lq = xq.get(L.vdt_up_lq, L.from_float_up_lq, xr, L.n_embd);
        const void * xq_gate_mq = (L.params->ablate == 6 && L.gate_mq) ?
            xq.get(L.vdt_gate_mq, L.from_float_gate_mq, xr, L.n_embd) : nullptr;

        uint64_t n_active = 0;
        uint64_t n_up = 0;
        uint64_t n_lq = 0;
        uint64_t n_hq = 0;
        uint64_t n_mu = 0;
        uint64_t n_border = 0;
        uint64_t n_mq = 0;
        for (int64_t i = i0; i < i1; ++i) {
            const bool was_active = L.active_prev[(size_t) i] != 0;
            // Combined DNA+DNP: gate is *always* the LQ estimate (the
            // calibrated predictor is gate_lq). HQ gate rows are never
            // touched: a neuron inactive now must not fault in HQ pages
            // just because it was active last token. HQ is used only for
            // the up projection of currently-active neurons below.
            const bool gate_hq = was_active && L.params->dnp_only;
            float g = 0.0f;
            const char * grow = gate_hq ?
                (const char *) L.gate->data + (size_t) i * L.gate->nb[1] :
                llama_dna_lq_row(L, true, i);
            n_hq += gate_hq;
            n_lq += !gate_hq;
            (gate_hq ? L.vec_dot_gate : L.vec_dot_gate_lq)(
                    (int) L.n_embd, &g, 0, grow, 0,
                    gate_hq ? (const char *) xq_gate_hq : (const char *) xq_gate_lq, 0, 1);
            if (!L.gate_b.empty()) {
                g += L.gate_b[(size_t) i];
            }
            g *= L.gate_s;

            // HQ-first latch (DNP-only): a neuron that is still HQ-active
            // but whose LQ estimate is inactive only flips to LQ state
            // after dnp_wait consecutive inactive tokens; until then it
            // stays HQ for both gate (this token) and up (below), and its
            // Welford sums keep accumulating. Combined mode is unchanged:
            // gate is always the LQ estimate, is_active from g directly.
            bool is_active;
            if (L.params->dnp_only) {
                float ge = g;
                if (gate_hq) {
                    ge = 0.0f;
                    L.vec_dot_gate_lq((int) L.n_embd, &ge, 0, llama_dna_lq_row(L, true, i), 0,
                                      (const char *) xq_gate_lq, 0, 1);
                    if (!L.gate_b.empty()) {
                        ge += L.gate_b[(size_t) i];
                    }
                    ge *= L.gate_s;
                }
                // per-neuron affine gate correction (fitted in combined
                // finalize_stats; empty = identity). The latch test below
                // transforms med/band into corrected units, so Welford sums
                // (raw g~) and the decision stay consistent.
                const float corr_a = (!gate_hq && !L.gate_corr_a.empty()) ? L.gate_corr_a[(size_t) i] : 1.0f;
                const float corr_b = (!gate_hq && !L.gate_corr_b.empty()) ? L.gate_corr_b[(size_t) i] : 0.0f;
                llama_dna_inactive_run_touch(L, i, ge, corr_a, corr_b);
                L.w_sum[(size_t) i]  += (double) ge;
                L.w_sum2[(size_t) i] += (double) ge * (double) ge;
                if (corr_a != 1.0f || corr_b != 0.0f) {
                    ge = corr_a * ge + corr_b;
                    g  = ge; // gate was LQ in this branch
                }
                const bool latched_lq = !was_active ||
                    (L.dnp_inactive_run[(size_t) i] >= L.params->dnp_wait &&
                     L.dnp_inactive_run[(size_t) i] > 0);
                is_active = !latched_lq;
                // Ablation diagnostics (LLAMA_DNP_ABLATE, DNP-only): adjust
                // only the decision/magnitude used below; Welford sums and
                // latch state above stay untouched so runs stay comparable.
                switch (L.params->ablate) {
                    case 1: { // oracle_route: HQ gate decides, LQ magnitudes where inactive
                        float ghq = g;
                        if (!gate_hq) {
                            ghq = 0.0f;
                            L.vec_dot_gate((int) L.n_embd, &ghq, 0,
                                    (const char *) L.gate->data + (size_t) i * L.gate->nb[1], 0,
                                    (const char *) xq_gate_hq, 0, 1);
                            if (!L.gate_b.empty()) { ghq += L.gate_b[(size_t) i]; }
                            ghq *= L.gate_s;
                        }
                        is_active = fabsf(ghq - L.med_est[(size_t) i]) >= L.band[(size_t) i];
                        break;
                    }
                    case 2: // hq_gate_active: HQ gate magnitude when active
                        if (is_active && !gate_hq) {
                            float ghq = 0.0f;
                            L.vec_dot_gate((int) L.n_embd, &ghq, 0,
                                    (const char *) L.gate->data + (size_t) i * L.gate->nb[1], 0,
                                    (const char *) xq_gate_hq, 0, 1);
                            if (!L.gate_b.empty()) { ghq += L.gate_b[(size_t) i]; }
                            ghq *= L.gate_s;
                            g = ghq;
                        }
                        break;
                    case 4: // hq_gate_inactive: HQ gate magnitude when inactive (LQ up)
                        if (!is_active && !gate_hq) {
                            float ghq = 0.0f;
                            L.vec_dot_gate((int) L.n_embd, &ghq, 0,
                                    (const char *) L.gate->data + (size_t) i * L.gate->nb[1], 0,
                                    (const char *) xq_gate_hq, 0, 1);
                            if (!L.gate_b.empty()) { ghq += L.gate_b[(size_t) i]; }
                            ghq *= L.gate_s;
                            g = ghq;
                        }
                        break;
                    case 5: { // borderline_hq_recompute: HQ gate dot only when
                              // |ge-med| is within [border_lo, border_hi]x band
                              // (decision uncertain); counted separately.
                        const double dev = fabs((double) ge - (double) L.med_est[(size_t) i]);
                        const double bd  = (double) L.band[(size_t) i];
                        if (bd > 0.0 && dev >= (double) L.params->border_lo * bd &&
                            dev <= (double) L.params->border_hi * bd && !gate_hq) {
                            float ghq = 0.0f;
                            L.vec_dot_gate((int) L.n_embd, &ghq, 0,
                                    (const char *) L.gate->data + (size_t) i * L.gate->nb[1], 0,
                                    (const char *) xq_gate_hq, 0, 1);
                            if (!L.gate_b.empty()) { ghq += L.gate_b[(size_t) i]; }
                            ghq *= L.gate_s;
                            g = ghq;
                            n_border++; // honest accounting for the extra HQ dot
                            // decision from the exact HQ value (no latch override)
                            is_active = fabsf(ghq - L.med_est[(size_t) i]) >= L.band[(size_t) i];
                        }
                        break;
                    }
                    case 7: { // posterior_hq_recompute: HQ gate dot iff the
                              // corrected estimate is within post_z * (post_w *
                              // sigma_i) of the dead-zone boundary (per-neuron
                              // window, Step-1 sigma; counted in pred_border).
                        if (!gate_hq && !L.gate_sigma.empty()) {
                            // corrected units (same transform as the latch):
                            // ge was affine-corrected above; med/band are raw
                            // g~ units, so transform them here.
                            const float a_c = corr_a;
                            const float b_c = corr_b;
                            const float med_c  = a_c * L.med_est[(size_t) i] + b_c;
                            const float band_c = fabsf(a_c) * L.band[(size_t) i];
                            const float sig_c  = (float) L.params->post_w * fabsf(a_c) * L.gate_sigma[(size_t) i];
                            const double margin = fabs((double) band_c - fabs((double) ge - (double) med_c));
                            if (sig_c > 0.0f && margin <= (double) L.params->post_z * (double) sig_c) {
                                float ghq = 0.0f;
                                L.vec_dot_gate((int) L.n_embd, &ghq, 0,
                                        (const char *) L.gate->data + (size_t) i * L.gate->nb[1], 0,
                                        (const char *) xq_gate_hq, 0, 1);
                                if (!L.gate_b.empty()) { ghq += L.gate_b[(size_t) i]; }
                                ghq *= L.gate_s;
                                g = ghq;
                                n_border++;
                                is_active = fabsf(ghq - L.med_est[(size_t) i]) >= L.band[(size_t) i];
                            }
                        }
                        break;
                    }
                    case 6: { // mq_oracle_route: MQ gate decides (latch overridden),
                              // LQ magnitudes below band, HQ gate/up above (honest: every gate costs an MQ dot)
                        if (L.gate_mq) {
                            float gmq = 0.0f;
                            L.vec_dot_gate_mq((int) L.n_embd, &gmq, 0,
                                    llama_dna_mq_row(L, true, i), 0,
                                    (const char *) xq_gate_mq, 0, 1);
                            if (!L.gate_b.empty()) { gmq += L.gate_b[(size_t) i]; }
                            gmq *= L.gate_s;
                            n_mq++;
                            is_active = fabsf(gmq - L.med_est[(size_t) i]) >= L.band[(size_t) i];
                            if (!is_active) {
                                g = ge; // LQ gate magnitude (below band)
                            }
                        }
                        break;
                    }
                    default:
                        break; // 0=off, 3=hq_up_inactive (handled at up selection)
                }
            } else {
                is_active = fabsf(g - L.med_est[(size_t) i]) >= L.band[(size_t) i];
            }
            L.active_prev[(size_t) i] = is_active ? 1 : 0;
            // Step-3 up ladder: tier 0 = mu-skip, 1 = LQ up, 2 = HQ up.
            // Active neurons always HQ; inactive pick cheapest tier whose
            // expected |delta h| RMS <= up_tol (prior stats; no up dot spent
            // on the decision). Falls back to LQ when stats are missing.
            int up_tier = is_active ? 2 : 1;
            if (!is_active && L.params->up_ladder && L.params->up_tol > 0.0f &&
                !L.up_sigma.empty() && !L.mu_sd.empty()) {
                const float silu_g = fabsf(llama_dna_act(L.act, g));
                const double err_lq = (double) silu_g * (double) L.up_sigma[(size_t) i];
                const double err_mu = (double) L.mu_sd[(size_t) i];
                const double tol = (double) L.params->up_tol;
                if (err_mu <= tol && err_mu <= err_lq) {
                    up_tier = 0;
                } else if (err_lq > tol) {
                    up_tier = 2;
                }
            }
            if (up_tier == 0) {
                out[i] = (L.params->nodown && !L.params->down_ladder) ? L.mu[(size_t) i] : 0.0f;
                n_mu++;
                continue;
            }
            if (!is_active && up_tier == 1 && L.params->dnp_skip_up_lq) {
                out[i] = (L.params->nodown && !L.params->down_ladder) ? L.mu[(size_t) i] : 0.0f;
                n_mu++;
                continue;
            }

            float u = 0.0f;
            const bool up_hq = is_active || up_tier == 2 || (L.params->dnp_only && L.params->ablate == 3);
            const char * urow = up_hq ?
                (const char *) L.up->data + (size_t) i * L.up->nb[1] :
                llama_dna_lq_row(L, false, i);
            n_hq += up_hq;
            n_lq += !up_hq;
            (up_hq ? L.vec_dot_up : L.vec_dot_up_lq)(
                    (int) L.n_embd, &u, 0, urow, 0,
                    up_hq ? (const char *) xq_up_hq : (const char *) xq_up_lq, 0, 1);
            if (!L.up_b.empty()) {
                u += L.up_b[(size_t) i];
            }
            u *= L.up_s;
            const float h = llama_dna_act(L.act, g) * u;
            out[i] = (L.params->nodown && !L.params->down_ladder) ? h : h - L.mu[(size_t) i];
            if (L.params->down_by_active && (int64_t) L.down_tier.size() == L.n_ff) {
                L.down_tier[(size_t) i] = is_active ? 1 : 0;
            }
            n_active += is_active;
            n_up++;
        }

        L.pred_hq.fetch_add(n_hq, std::memory_order_relaxed);
        L.pred_lq.fetch_add(n_lq, std::memory_order_relaxed);
        L.pred_mu.fetch_add(n_mu, std::memory_order_relaxed);
        L.pred_border.fetch_add(n_border, std::memory_order_relaxed);
        L.pred_mq.fetch_add(n_mq, std::memory_order_relaxed);
        L.pred_act.fetch_add(n_active, std::memory_order_relaxed);
        if (L.params->measure) {
            L.meas_mlp_gate.fetch_add((uint64_t) (i1 - i0) * (uint64_t) L.n_embd, std::memory_order_relaxed);
            L.meas_mlp_up.fetch_add(n_up * (uint64_t) L.n_embd, std::memory_order_relaxed);
        }
        if (ith == 0) {
            L.pred_tok.fetch_add(1, std::memory_order_relaxed);
            if (L.params->dnp_only) {
                L.n_tok_next.fetch_add(1, std::memory_order_relaxed);
            }
            L.t_route_us += ggml_time_us() - t_start;
        }
        return;
    }

    const size_t sz_gate = ggml_row_size(L.vdt_gate, L.n_embd);
    const size_t sz_up   = ggml_row_size(L.vdt_up,   L.n_embd);
    const size_t mr4_padded_n =
        L.mr4_blocks_per_neuron * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;

    thread_local std::vector<uint8_t> xq_gate, xq_up, xq_pred, xq_mr4;
    thread_local std::vector<float> x_mr4_padded, x_mr4_scales, g_mr4, u_mr4;
    thread_local std::vector<int8_t> x_mr4_qs;
    thread_local std::vector<int64_t> mr4_active_indices;
    thread_local std::vector<dna_iq3_cxs2_sparse_row> mr4_gate_rows, mr4_up_rows;
    if (!L.mr4_enabled) {
        xq_gate.resize(sz_gate);
        xq_up.resize(sz_up);
    }
    xq_pred.resize(ggml_row_size(L.pred_vdt, L.n_embd));

    const bool same_vdt = L.vdt_gate == L.vdt_up;

    uint64_t n_act = 0;

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * xr  = (const float *) ((const char *) x->data + t*x->nb[1]);
        float       * out = (float *) ((char *) dst->data + t*dst->nb[1]);

        L.pred_from_float(xr, xq_pred.data(), L.n_embd);
        if (!L.mr4_enabled) {
            L.from_float_gate(xr, xq_gate.data(), L.n_embd);
            if (!same_vdt) {
                L.from_float_up(xr, xq_up.data(), L.n_embd);
            }
            const void * xq_u = same_vdt ? xq_gate.data() : xq_up.data();

            for (int64_t i = i0; i < i1; ++i) {
                const float ge = llama_dna_estimate(L, i, xq_pred.data());
                if (fabsf(ge - L.med_est[i]) < L.band[i]) {
                    out[i] = (L.params->nodown && !L.params->down_ladder) ? L.mu[i] : 0.0f;
                    continue;
                }
                float g, u;
                L.vec_dot_gate((int) L.n_embd, &g, 0, (const char *) L.gate->data + i*L.gate->nb[1], 0, xq_gate.data(), 0, 1);
                L.vec_dot_up  ((int) L.n_embd, &u, 0, (const char *) L.up->data   + i*L.up->nb[1],   0, xq_u,           0, 1);
                if (!L.gate_b.empty()) {
                    g += L.gate_b[(size_t) i];
                }
                g *= L.gate_s;
                if (!L.up_b.empty()) {
                    u += L.up_b[(size_t) i];
                }
                u *= L.up_s;
                const float h = llama_dna_act(L.act, g) * u;
                out[i] = (L.params->nodown && !L.params->down_ladder) ? h : h - L.mu[i];
                n_act++;
            }
            continue;
        }

        mr4_active_indices.clear();
        mr4_gate_rows.clear();
        mr4_up_rows.clear();
        for (int64_t i = i0; i < i1; ++i) {
            const float ge = llama_dna_estimate(L, i, xq_pred.data());
            if (fabsf(ge - L.med_est[i]) < L.band[i]) {
                out[i] = (L.params->nodown && !L.params->down_ladder) ? L.mu[i] : 0.0f;
                continue;
            }
            const size_t output_row = (size_t) (i - i0);
            mr4_active_indices.push_back(i);
            mr4_gate_rows.push_back(llama_dna_mr4_row(L, true, i, output_row));
            mr4_up_rows.push_back(llama_dna_mr4_row(L, false, i, output_row));
        }
        if (mr4_active_indices.empty()) {
            continue;
        }

        x_mr4_padded.assign(mr4_padded_n, 0.0f);
        std::copy(xr, xr + L.n_embd, x_mr4_padded.begin());
        xq_mr4.resize(ggml_row_size(GGML_TYPE_Q8_0, mr4_padded_n));
        L.mr4_from_float(x_mr4_padded.data(), xq_mr4.data(), (int64_t) mr4_padded_n);

        const size_t q8_block_size = ggml_type_size(GGML_TYPE_Q8_0);
        const size_t n_q8_blocks = mr4_padded_n / 32;
        x_mr4_qs.resize(mr4_padded_n);
        x_mr4_scales.resize(n_q8_blocks);
        for (size_t block = 0; block < n_q8_blocks; ++block) {
            const uint8_t * q8_block = xq_mr4.data() + block * q8_block_size;
            ggml_fp16_t d;
            memcpy(&d, q8_block, sizeof(d));
            x_mr4_scales[block] = ggml_fp16_to_fp32(d);
            memcpy(x_mr4_qs.data() + block * 32, q8_block + sizeof(d), 32);
        }

        g_mr4.assign((size_t) (i1 - i0), 0.0f);
        u_mr4.assign((size_t) (i1 - i0), 0.0f);
#if defined(LLAMA_DNA_X86)
        if (g_x86_fast) {
            dna_iq3_cxs2_gemv_mr4_indirect_q8_0_avx2(
                x_mr4_qs.data(), x_mr4_scales.data(), mr4_padded_n,
                mr4_gate_rows.data(), mr4_gate_rows.size(), g_mr4.data());
            dna_iq3_cxs2_gemv_mr4_indirect_q8_0_avx2(
                x_mr4_qs.data(), x_mr4_scales.data(), mr4_padded_n,
                mr4_up_rows.data(), mr4_up_rows.size(), u_mr4.data());
        } else
#endif
        {
            dna_iq3_cxs2_gemv_mr4_indirect_q8_0(
                x_mr4_qs.data(), x_mr4_scales.data(), mr4_padded_n,
                mr4_gate_rows.data(), mr4_gate_rows.size(), g_mr4.data());
            dna_iq3_cxs2_gemv_mr4_indirect_q8_0(
                x_mr4_qs.data(), x_mr4_scales.data(), mr4_padded_n,
                mr4_up_rows.data(), mr4_up_rows.size(), u_mr4.data());
        }

        for (int64_t i : mr4_active_indices) {
            float g = g_mr4[(size_t) (i - i0)];
            float u = u_mr4[(size_t) (i - i0)];
            if (!L.gate_b.empty()) {
                g += L.gate_b[(size_t) i];
            }
            g *= L.gate_s;
            if (!L.up_b.empty()) {
                u += L.up_b[(size_t) i];
            }
            u *= L.up_s;
            const float h = llama_dna_act(L.act, g) * u;
            out[i] = (L.params->nodown && !L.params->down_ladder) ? h : h - L.mu[i];
            n_act++;
        }
    }

    L.pred_act += n_act;
    if (L.params->measure) {
        L.meas_mlp_up += (uint64_t) n_act * (uint64_t) L.n_embd;
        L.meas_mlp_gate += (uint64_t) n_act * (uint64_t) L.n_embd;
    }
    if (ith == 0) {
        L.pred_tok += n_tokens;
        L.t_route_us += ggml_time_us() - t_start;
    }
}

// Step-4b: any sparse-down tier packed (CXS2 or block formats)
static inline bool llama_dna_down_any_packed(const llama_dna_layer & L) {
    return !L.down_blocks.empty() || !L.down_blocks_lq.empty() ||
           !L.down_q5k.empty() || !L.down_iq1s.empty();
}

// C-only sparse-down accumulate for block tiers (Q5_K HQ / IQ1_S LQ):
// adds act * dequantized neuron column over [j_offset, j_offset+j_count)
// into tile_accum (indexed from 0). Blocks are 256 weights over the
// output dim; rows are [n_ff][row_size] ggml-layout blocks.
static void llama_dna_down_add_block_tier(
        float * tile_accum, size_t j_offset, size_t j_count,
        const dna_iq3_cxs2_active_neuron * neurons, size_t n,
        const uint8_t * data, size_t row_size, enum ggml_type type) {
    const ggml_to_float_t to_float = ggml_get_type_traits(type)->to_float;
    GGML_ASSERT(to_float);
    const size_t bsz = ggml_row_size(type, 256);
    alignas(64) float buf[256];
    const size_t b0 = j_offset / 256;
    const size_t b1 = (j_offset + j_count - 1) / 256;
    for (size_t k = 0; k < n; ++k) {
        const uint8_t * row = data + (size_t) neurons[k].index * row_size;
        const float a = neurons[k].activation;
        for (size_t b = b0; b <= b1; ++b) {
            to_float(row + b * bsz, buf, 256);
            const size_t o = b * 256;
            const size_t lo = std::max(j_offset, o);
            const size_t hi = std::min(j_offset + j_count, o + 256);
            for (size_t j = lo; j < hi; ++j) {
                tile_accum[j - j_offset] += a * buf[j - o];
            }
        }
    }
}

// Accumulate one tier (HQ list or LQ list) into a 160-wide tile, choosing
// the block-format generic path or the CXS2 tile kernel by packed buffers.
static inline void llama_dna_down_add_tier(
        float * tile_accum, size_t tile, size_t j_offset, size_t j_count,
        size_t n_subblocks,
        const dna_iq3_cxs2_active_neuron * neurons, size_t n,
        const llama_dna_layer & L, bool is_lq) {
    if (n == 0) { return; }
    if (!is_lq && !L.down_q5k.empty()) {
        llama_dna_down_add_block_tier(tile_accum, j_offset, j_count, neurons, n,
                L.down_q5k.data(), L.down_q5k_row_size, GGML_TYPE_Q5_K);
    } else if (is_lq && !L.down_iq1s.empty()) {
        llama_dna_down_add_block_tier(tile_accum, j_offset, j_count, neurons, n,
                L.down_iq1s.data(), L.down_iq1s_row_size, GGML_TYPE_IQ1_S);
    } else if (is_lq && !L.down_blocks_lq.empty()) {
        dna_iq3_cxs2_down_tile_accum(tile_accum, neurons, n, tile,
                L.down_blocks_per_neuron, L.down_blocks_lq.data(),
                L.down_scales_lq.data(), n_subblocks);
    } else if (!is_lq && !L.down_blocks.empty()) {
        dna_iq3_cxs2_down_tile_accum(tile_accum, neurons, n, tile,
                L.down_blocks_per_neuron, L.down_blocks.data(),
                L.down_scales.data(), n_subblocks);
    }
}

void llama_dna::op_down(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_layer & L = *(llama_dna_layer *) userdata;
    if (L.c0.empty() || !llama_dna_down_any_packed(L)) {
        // sparse down not packed for this layer (e.g. calib-loaded
        // predictor without the ladder pack): emit zeros rather than
        // dereferencing empty buffers.
        memset(dst->data, 0, ggml_nbytes(dst));
        return;
    }

    const ggml_tensor * delta = dst->src[0];

    const int64_t n_tokens = delta->ne[1];

    const int64_t t_start = ggml_time_us();

    const size_t n_tiles =
        ((size_t) L.n_embd + DNA_IQ3_CXS2_WEIGHTS_PER_LINE - 1) /
        DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    const size_t tiles_per_thread = (n_tiles + nth - 1) / nth;
    const size_t tile_0 = std::min((size_t) ith * tiles_per_thread, n_tiles);
    const size_t tile_1 = std::min(tile_0 + tiles_per_thread, n_tiles);
    if (tile_0 >= tile_1) {
        return;
    }

    thread_local std::vector<dna_iq3_cxs2_active_neuron> active_neurons;
    alignas(64) float tile_accum[DNA_IQ3_CXS2_WEIGHTS_PER_LINE];

    for (int64_t t = 0; t < n_tokens; ++t) {
        const float * d = (const float *) ((const char *) delta->data + t*delta->nb[1]);
        float       * y = (float *) ((char *) dst->data + t*dst->nb[1]);

        active_neurons.clear();
        if (L.params->down_ladder && (!L.down_iq1s.empty() || !L.down_blocks_lq.empty())) {
            // tier partition: by-active mode (LLAMA_DNP_DOWN_BY_ACTIVE):
            // HQ tier for route-active neurons (down_tier==1, written by
            // route), LQ tier for route-inactive computed neurons.
            // Score mode: HQ iff |delta| * sigma_down,i > tol2.
            thread_local std::vector<dna_iq3_cxs2_active_neuron> lq_neurons;
            lq_neurons.clear();
            const bool by_active = L.params->down_by_active &&
                (int64_t) L.down_tier.size() == L.n_ff;
            for (int64_t i = 0; i < L.n_ff; ++i) {
                if (d[i] == 0.0f) { continue; }
                bool use_lq;
                if (by_active) {
                    use_lq = L.down_tier[(size_t) i] == 0;
                } else {
                    const double score = fabs((double) d[i]) * (double) L.down_sigma[(size_t) i];
                    use_lq = score <= (double) L.params->down_tol2;
                }
                if (use_lq) {
                    lq_neurons.push_back({ (int32_t) i, d[i] });
                } else {
                    active_neurons.push_back({ (int32_t) i, d[i] });
                }
            }
            if (ith == 0) {
                L.pred_down_hq.fetch_add((uint64_t) active_neurons.size(), std::memory_order_relaxed);
                L.pred_down_lq.fetch_add((uint64_t) lq_neurons.size(), std::memory_order_relaxed);
            }
            for (size_t tile = tile_0; tile < tile_1; ++tile) {
                const size_t j_offset = tile * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
                const size_t j_count = std::min((size_t) DNA_IQ3_CXS2_WEIGHTS_PER_LINE,
                                                (size_t) L.n_embd - j_offset);
                const size_t n_subblocks = (j_count + DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK - 1) /
                                           DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK;
                memcpy(tile_accum, L.c0.data() + j_offset, j_count * sizeof(float));
                std::fill(tile_accum + j_count, tile_accum + DNA_IQ3_CXS2_WEIGHTS_PER_LINE, 0.0f);
                if (L.down_q5k.empty() && L.down_iq1s.empty()) {
#if defined(LLAMA_DNA_X86)
                    if (g_x86_fast) {
                        dna_iq3_cxs2_down_tile_accum_avx2(tile_accum, active_neurons.data(), active_neurons.size(),
                            tile, L.down_blocks_per_neuron, L.down_blocks.data(), L.down_scales.data(), n_subblocks);
                        dna_iq3_cxs2_down_tile_accum_avx2(tile_accum, lq_neurons.data(), lq_neurons.size(),
                            tile, L.down_blocks_per_neuron, L.down_blocks_lq.data(), L.down_scales_lq.data(), n_subblocks);
                    } else
#endif
                    {
                        dna_iq3_cxs2_down_tile_accum(tile_accum, active_neurons.data(), active_neurons.size(),
                            tile, L.down_blocks_per_neuron, L.down_blocks.data(), L.down_scales.data(), n_subblocks);
                        dna_iq3_cxs2_down_tile_accum(tile_accum, lq_neurons.data(), lq_neurons.size(),
                            tile, L.down_blocks_per_neuron, L.down_blocks_lq.data(), L.down_scales_lq.data(), n_subblocks);
                    }
                } else {
                    // C-only block-tier dispatch (Q5_K HQ / IQ1_S LQ).
                    llama_dna_down_add_tier(tile_accum, tile, j_offset, j_count, n_subblocks,
                            active_neurons.data(), active_neurons.size(), L, false);
                    llama_dna_down_add_tier(tile_accum, tile, j_offset, j_count, n_subblocks,
                            lq_neurons.data(), lq_neurons.size(), L, true);
                }
                memcpy(y + j_offset, tile_accum, j_count * sizeof(float));
            }
            continue;
        }
        for (int64_t i = 0; i < L.n_ff; ++i) {
            if (d[i] != 0.0f) {
                active_neurons.push_back({
                    (int32_t) i,
                    d[i],
                });
            }
        }
        if (ith == 0 && L.params->measure) {
            L.meas_mlp_down += (uint64_t) active_neurons.size() * (uint64_t) L.n_embd;
        }

        for (size_t tile = tile_0; tile < tile_1; ++tile) {
            const size_t j_offset =
                tile * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
            const size_t j_count = std::min(
                (size_t) DNA_IQ3_CXS2_WEIGHTS_PER_LINE,
                (size_t) L.n_embd - j_offset);
            const size_t n_subblocks =
                (j_count + DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK - 1) /
                DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK;

            memcpy(tile_accum, L.c0.data() + j_offset, j_count * sizeof(float));
            std::fill(tile_accum + j_count,
                      tile_accum + DNA_IQ3_CXS2_WEIGHTS_PER_LINE,
                      0.0f);

            if (!L.down_q5k.empty()) {
                llama_dna_down_add_block_tier(tile_accum, j_offset, j_count,
                        active_neurons.data(), active_neurons.size(),
                        L.down_q5k.data(), L.down_q5k_row_size, GGML_TYPE_Q5_K);
            }
#if defined(LLAMA_DNA_X86)
            else if (g_x86_fast) {
                dna_iq3_cxs2_down_tile_accum_avx2(
                    tile_accum,
                    active_neurons.data(),
                    active_neurons.size(),
                    tile,
                    L.down_blocks_per_neuron,
                    L.down_blocks.data(),
                    L.down_scales.data(),
                    n_subblocks);
            } else
#endif
            {
                dna_iq3_cxs2_down_tile_accum(
                    tile_accum,
                    active_neurons.data(),
                    active_neurons.size(),
                    tile,
                    L.down_blocks_per_neuron,
                    L.down_blocks.data(),
                    L.down_scales.data(),
                    n_subblocks);
            }

            memcpy(y + j_offset, tile_accum, j_count * sizeof(float));
        }
    }

    if (ith == 0) {
        L.t_down_us += ggml_time_us() - t_start;
    }
}

// op_expert_observe: userdata is llama_dna_moe_layer*, src0 = x, src1 = gate out,
// src2 = up out, src3 = selected_experts
void llama_dna::op_expert_observe(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_moe_layer & M = *(llama_dna_moe_layer *) userdata;
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * go = dst->src[1];
    const ggml_tensor * uo = dst->src[2];
    const ggml_tensor * sel = dst->src[3];

    const int64_t n_tokens = x->ne[1];
    const int64_t n_slots = sel->ne[0];
    const int64_t n_ff = go->ne[0];
    const int R = LLAMA_DNA_RESERVOIR;

    const int64_t s0 = n_slots*ith/nth;
    const int64_t s1 = n_slots*(ith + 1)/nth;

    for (int64_t s = s0; s < s1; ++s) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t e = ((const int32_t *) sel->data)[t*sel->nb[1]/sizeof(int32_t) + s];
            if (e < 0 || e >= M.n_expert) {
                continue;
            }
            llama_dna_layer * L = M.experts[e];
            if (!L || L->phase == LLAMA_DNA_PHASE_PREDICT) {
                continue;
            }
            const uint32_t sample = L->n_tok_next.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(L->observe_mutex);
            const float * xr = (const float *) ((const char *) x->data + t*x->nb[1]);
            const float * gr = (const float *) ((const char *) go->data + s*go->nb[1] + t*go->nb[2]);
            const float * ur = (const float *) ((const char *) uo->data + s*uo->nb[1] + t*uo->nb[2]);
            thread_local std::vector<uint8_t> xq_pred;
            xq_pred.assign(ggml_row_size(L->pred_vdt, L->n_embd), 0);
            L->pred_from_float(xr, xq_pred.data(), L->n_embd);
            thread_local std::vector<uint8_t> xq_up_lq;
            if (L->is_dnp) {
                xq_up_lq.assign(ggml_row_size(L->vdt_up_lq, L->n_embd), 0);
                L->from_float_up_lq(xr, xq_up_lq.data(), L->n_embd);
            }
            const uint32_t k = L->n_slot + sample;
            for (int64_t i = 0; i < n_ff; ++i) {
                const float ge = llama_dna_estimate(*L, i, xq_pred.data());
                const float g  = gr[i];
                if (L->phase == LLAMA_DNA_PHASE_STATS) {
                    llama_dna_reservoir_push(L->res.data()     + i*R, (uint32_t) (2*i),     k, g);
                    llama_dna_reservoir_push(L->res_est.data() + i*R, (uint32_t) (2*i + 1), k, ge);
                    L->sum_g[i]      += g;
                    L->sum_g2[i]     += (double) g*g;
                    L->sum_ge[i]     += ge;
                    L->sum_ge2[i]    += (double) ge*ge;
                    L->sum_gge[i]    += (double) g*ge;
                    L->sum_abs_ge[i] += fabsf(ge);
                    if (L->is_dnp) {
                        const float u  = ur[i];
                        const float ue = llama_dna_estimate_up_lq(*L, i, xq_up_lq.data());
                        L->sum_u[i]  += u;
                        L->sum_u2[i] += (double) u*u;
                        L->sum_ue[i] += ue;
                        L->sum_ue2[i] += (double) ue*ue;
                        L->sum_uue[i] += (double) u*ue;
                    }
                } else {
                    const float h   = llama_dna_act(L->act, g) * ur[i];
                    const float dev = fabsf(ge - L->med_est[i]);
                    L->sum_h2[i] += (double) h*h;
                    if (dev < L->band[i]) {
                        L->mu_sum[i] += h;
                        L->mu_sum2[i] += (double) h*h;
                        L->sum_u2_inact[i] += (double) ur[i] * (double) ur[i];
                        L->mu_cnt[i]++;
                    } else {
                        L->sum_h2_act[i] += (double) h*h;
                        L->n_act[i]++;
                    }
                    llama_dna_reservoir_push(L->res.data() + i*R, (uint32_t) (2*i), k, L->band[i] > 0.0f ? dev / L->band[i] : 0.0f);
                }
            }
        }
    }

}

// MoE ops: userdata is llama_dna_moe_layer*
// op_expert_route: src0 = x, src1 = gate or merged gate/up, src2 = up or merged gate/up,
// src3 = selected_experts
//   -> delta [n_ff, n_expert_used, n_tokens]
void llama_dna::op_expert_route(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_moe_layer & M = *(llama_dna_moe_layer *) userdata;
    const ggml_tensor * x    = dst->src[0];
    const ggml_tensor * gate = dst->src[1];
    const ggml_tensor * up   = dst->src[2];
    const ggml_tensor * sel  = dst->src[3];

    const int64_t n_tokens = x->ne[1];
    const int64_t n_slots  = sel->ne[0];
    const int64_t n_ff     = dst->ne[0];

    const int64_t s0 = n_slots*ith/nth;
    const int64_t s1 = n_slots*(ith + 1)/nth;

    thread_local llama_dna_xq_cache dnp_xq;
    for (int64_t s = s0; s < s1; ++s) {
        for (int64_t t = 0; t < n_tokens; ++t) {
            const int32_t e = ((const int32_t *) sel->data)[t*sel->nb[1]/sizeof(int32_t) + s];
            float * out = (float *) ((char *) dst->data + s*dst->nb[1] + t*dst->nb[2]);
            if (e < 0 || e >= M.n_expert) {
                memset(out, 0, n_ff*sizeof(float));
                continue;
            }
            llama_dna_layer * L = M.experts[e];
            if (!L || L->phase != LLAMA_DNA_PHASE_PREDICT) {
                memset(out, 0, n_ff*sizeof(float));
                continue;
            }
            const float * xr = (const float *) ((const char *) x->data + t*x->nb[1]);
            if (L->is_dnp) {
                GGML_ASSERT(n_tokens == 1);
                llama_dna_ensure_down_packed(*L);
                dnp_xq.size = 0;
                const void * xq_gate_hq = dnp_xq.get(L->vdt_gate, L->from_float_gate, xr, L->n_embd);
                const void * xq_gate_lq = dnp_xq.get(L->vdt_gate_lq, L->from_float_gate_lq, xr, L->n_embd);
                const void * xq_up_hq = dnp_xq.get(L->vdt_up, L->from_float_up, xr, L->n_embd);
                const void * xq_up_lq = dnp_xq.get(L->vdt_up_lq, L->from_float_up_lq, xr, L->n_embd);
                const void * xq_gate_mq = (L->params->ablate == 6 && L->gate_mq) ?
                    dnp_xq.get(L->vdt_gate_mq, L->from_float_gate_mq, xr, L->n_embd) : nullptr;
                uint64_t n_active = 0;
                uint64_t n_up = 0;
                uint64_t n_lq = 0;
                uint64_t n_hq = 0;
                uint64_t n_mu = 0;
                uint64_t n_border = 0;
                uint64_t n_mq = 0;
                for (int64_t i = 0; i < n_ff; ++i) {
                    const bool was_active = L->active_prev[(size_t) i] != 0;
                    // Combined DNA+DNP: gate always LQ (see op_route comment).
                    const bool gate_hq = was_active && L->params->dnp_only;
                    const char * grow_hq = (const char *) gate->data +
                        (size_t) e * gate->nb[2] + (size_t) i * gate->nb[1];
                    const char * grow = gate_hq ? grow_hq : llama_dna_lq_row(*L, true, i);
                    n_hq += gate_hq;
                    n_lq += !gate_hq;
                    float g = 0.0f;
                    (gate_hq ? L->vec_dot_gate : L->vec_dot_gate_lq)(
                            (int) L->n_embd, &g, 0, grow, 0,
                            gate_hq ? (const char *) xq_gate_hq : (const char *) xq_gate_lq, 0, 1);
                    if (!L->gate_b.empty()) {
                        g += L->gate_b[(size_t) i];
                    }
                    g *= L->gate_s;
                    bool is_active; // HQ-first latch, see op_route
                    if (L->params->dnp_only) {
                        float ge = g;
                        if (gate_hq) {
                            ge = 0.0f;
                            L->vec_dot_gate_lq((int) L->n_embd, &ge, 0, llama_dna_lq_row(*L, true, i), 0,
                                               (const char *) xq_gate_lq, 0, 1);
                            if (!L->gate_b.empty()) {
                                ge += L->gate_b[(size_t) i];
                            }
                            ge *= L->gate_s;
                        }
                        const float corr_a = (!gate_hq && !L->gate_corr_a.empty()) ? L->gate_corr_a[(size_t) i] : 1.0f;
                        const float corr_b = (!gate_hq && !L->gate_corr_b.empty()) ? L->gate_corr_b[(size_t) i] : 0.0f;
                        llama_dna_inactive_run_touch(*L, i, ge, corr_a, corr_b);
                        L->w_sum[(size_t) i]  += (double) ge;
                        L->w_sum2[(size_t) i] += (double) ge * (double) ge;
                        // per-neuron affine gate correction (see op_route)
                        if (corr_a != 1.0f || corr_b != 0.0f) {
                            ge = corr_a * ge + corr_b;
                            g  = ge;
                        }
                        const bool latched_lq = !was_active ||
                            (L->dnp_inactive_run[(size_t) i] >= L->params->dnp_wait &&
                             L->dnp_inactive_run[(size_t) i] > 0);
                        is_active = !latched_lq;
                        // Ablation diagnostics, see op_route.
                        switch (L->params->ablate) {
                            case 1: {
                                float ghq = g;
                                if (!gate_hq) {
                                    ghq = 0.0f;
                                    L->vec_dot_gate((int) L->n_embd, &ghq, 0,
                                            grow_hq, 0, (const char *) xq_gate_hq, 0, 1);
                                    if (!L->gate_b.empty()) { ghq += L->gate_b[(size_t) i]; }
                                    ghq *= L->gate_s;
                                }
                                is_active = fabsf(ghq - L->med_est[(size_t) i]) >= L->band[(size_t) i];
                                break;
                            }
                            case 2:
                                if (is_active && !gate_hq) {
                                    float ghq = 0.0f;
                                    L->vec_dot_gate((int) L->n_embd, &ghq, 0,
                                            grow_hq, 0, (const char *) xq_gate_hq, 0, 1);
                                    if (!L->gate_b.empty()) { ghq += L->gate_b[(size_t) i]; }
                                    ghq *= L->gate_s;
                                    g = ghq;
                                }
                                break;
                            case 4:
                                if (!is_active && !gate_hq) {
                                    float ghq = 0.0f;
                                    L->vec_dot_gate((int) L->n_embd, &ghq, 0,
                                            grow_hq, 0, (const char *) xq_gate_hq, 0, 1);
                                    if (!L->gate_b.empty()) { ghq += L->gate_b[(size_t) i]; }
                                    ghq *= L->gate_s;
                                    g = ghq;
                                }
                                break;
                            case 5: {
                                const double dev = fabs((double) ge - (double) L->med_est[(size_t) i]);
                                const double bd  = (double) L->band[(size_t) i];
                                if (bd > 0.0 && dev >= (double) L->params->border_lo * bd &&
                                    dev <= (double) L->params->border_hi * bd && !gate_hq) {
                                    float ghq = 0.0f;
                                    L->vec_dot_gate((int) L->n_embd, &ghq, 0, grow_hq, 0,
                                                    (const char *) xq_gate_hq, 0, 1);
                                    if (!L->gate_b.empty()) { ghq += L->gate_b[(size_t) i]; }
                                    ghq *= L->gate_s;
                                    g = ghq;
                                    n_border++;
                                    is_active = fabsf(ghq - L->med_est[(size_t) i]) >= L->band[(size_t) i];
                                }
                                break;
                            }
                            case 7: { // posterior_hq_recompute, see op_route
                                if (!gate_hq && !L->gate_sigma.empty()) {
                                    const float a_c = corr_a;
                                    const float b_c = corr_b;
                                    const float med_c  = a_c * L->med_est[(size_t) i] + b_c;
                                    const float band_c = fabsf(a_c) * L->band[(size_t) i];
                                    const float sig_c  = (float) L->params->post_w * fabsf(a_c) * L->gate_sigma[(size_t) i];
                                    const double margin = fabs((double) band_c - fabs((double) ge - (double) med_c));
                                    if (sig_c > 0.0f && margin <= (double) L->params->post_z * (double) sig_c) {
                                        float ghq = 0.0f;
                                        L->vec_dot_gate((int) L->n_embd, &ghq, 0, grow_hq, 0,
                                                        (const char *) xq_gate_hq, 0, 1);
                                        if (!L->gate_b.empty()) { ghq += L->gate_b[(size_t) i]; }
                                        ghq *= L->gate_s;
                                        g = ghq;
                                        n_border++;
                                        is_active = fabsf(ghq - L->med_est[(size_t) i]) >= L->band[(size_t) i];
                                    }
                                }
                                break;
                            }
                            case 6: { // mq_oracle_route, see op_route
                                if (L->gate_mq) {
                                    float gmq = 0.0f;
                                    L->vec_dot_gate_mq((int) L->n_embd, &gmq, 0,
                                            llama_dna_mq_row(*L, true, i), 0,
                                            (const char *) xq_gate_mq, 0, 1);
                                    if (!L->gate_b.empty()) { gmq += L->gate_b[(size_t) i]; }
                                    gmq *= L->gate_s;
                                    n_mq++;
                                    is_active = fabsf(gmq - L->med_est[(size_t) i]) >= L->band[(size_t) i];
                                    if (!is_active) {
                                        g = ge; // LQ gate magnitude (below band)
                                    }
                                }
                                break;
                            }
                            default:
                                break;
                        }
                    } else {
                        is_active = fabsf(g - L->med_est[(size_t) i]) >= L->band[(size_t) i];
                    }
                    L->active_prev[(size_t) i] = is_active ? 1 : 0;
                    // Step-3 up ladder, see op_route.
                    int up_tier = is_active ? 2 : 1;
                    if (!is_active && L->params->up_ladder && L->params->up_tol > 0.0f &&
                        !L->up_sigma.empty() && !L->mu_sd.empty()) {
                        const float silu_g = fabsf(llama_dna_act(L->act, g));
                        const double err_lq = (double) silu_g * (double) L->up_sigma[(size_t) i];
                        const double err_mu = (double) L->mu_sd[(size_t) i];
                        const double tol = (double) L->params->up_tol;
                        if (err_mu <= tol && err_mu <= err_lq) {
                            up_tier = 0;
                        } else if (err_lq > tol) {
                            up_tier = 2;
                        }
                    }
                    if (up_tier == 0) {
                        out[i] = (L->params->nodown && !L->params->down_ladder) ? L->mu[(size_t) i] : 0.0f;
                        n_mu++;
                        continue;
                    }
                    if (!is_active && up_tier == 1 && L->params->dnp_skip_up_lq) {
                        out[i] = (L->params->nodown && !L->params->down_ladder) ? L->mu[(size_t) i] : 0.0f;
                        n_mu++;
                        continue;
                    }

                    const int64_t up_row_hq = L->gate_up_exps ? n_ff + i : i;
                    const char * urow_hq = (const char *) up->data +
                        (size_t) e * up->nb[2] + (size_t) up_row_hq * up->nb[1];
                    const bool up_hq = is_active || up_tier == 2 || (L->params->dnp_only && L->params->ablate == 3);
                    const char * urow = up_hq ? urow_hq : llama_dna_lq_row(*L, false, i);
                    n_hq += up_hq;
                    n_lq += !up_hq;
                    float u = 0.0f;
                    (up_hq ? L->vec_dot_up : L->vec_dot_up_lq)(
                            (int) L->n_embd, &u, 0, urow, 0,
                            up_hq ? (const char *) xq_up_hq : (const char *) xq_up_lq, 0, 1);
                    if (!L->up_b.empty()) {
                        u += L->up_b[(size_t) i];
                    }
                    u *= L->up_s;
                    const float h = llama_dna_act(L->act, g) * u;
                    out[i] = (L->params->nodown && !L->params->down_ladder) ? h : h - L->mu[(size_t) i];
                    if (L->params->down_by_active && (int64_t) L->down_tier.size() == L->n_ff) {
                        L->down_tier[(size_t) i] = is_active ? 1 : 0;
                    }
                    n_active += is_active;
                    n_up++;
                }
                L->pred_hq.fetch_add(n_hq, std::memory_order_relaxed);
                L->pred_lq.fetch_add(n_lq, std::memory_order_relaxed);
                L->pred_mu.fetch_add(n_mu, std::memory_order_relaxed);
                L->pred_border.fetch_add(n_border, std::memory_order_relaxed);
                L->pred_mq.fetch_add(n_mq, std::memory_order_relaxed);
                L->pred_tok.fetch_add(1, std::memory_order_relaxed);
                if (L->params->dnp_only) {
                    L->n_tok_next.fetch_add(1, std::memory_order_relaxed);
                }
                L->pred_act.fetch_add(n_active, std::memory_order_relaxed);
                if (L->params->measure) {
                    L->meas_mlp_gate.fetch_add((uint64_t) n_ff * (uint64_t) L->n_embd, std::memory_order_relaxed);
                    L->meas_mlp_up.fetch_add(n_up * (uint64_t) L->n_embd, std::memory_order_relaxed);
                }
                continue;
            }
            thread_local std::vector<uint8_t> xq_gate, xq_up, xq_pred;
            xq_gate.assign(ggml_row_size(L->vdt_gate, L->n_embd), 0);
            xq_up.assign(ggml_row_size(L->vdt_up, L->n_embd), 0);
            xq_pred.assign(ggml_row_size(L->pred_vdt, L->n_embd), 0);
            L->pred_from_float(xr, xq_pred.data(), L->n_embd);
            L->from_float_gate(xr, xq_gate.data(), L->n_embd);
            if (L->vdt_gate != L->vdt_up) {
                L->from_float_up(xr, xq_up.data(), L->n_embd);
            }
            const void * xq_u = L->vdt_gate == L->vdt_up ? xq_gate.data() : xq_up.data();
            uint64_t n_active = 0;
            for (int64_t i = 0; i < n_ff; ++i) {
                const float ge = llama_dna_estimate(*L, i, xq_pred.data());
                if (fabsf(ge - L->med_est[i]) < L->band[i]) {
                    out[i] = (L->params->nodown && !L->params->down_ladder) ? L->mu[i] : 0.0f;
                    continue;
                }
                float g, u;
                const char * grow = (const char *) gate->data + e*gate->nb[2] + i*gate->nb[1];
                const char * urow = (const char *) up->data + e*up->nb[2] +
                    (L->gate_up_exps ? i + n_ff : i)*up->nb[1];
                L->vec_dot_gate((int) L->n_embd, &g, 0, grow, 0, xq_gate.data(), 0, 1);
                L->vec_dot_up  ((int) L->n_embd, &u, 0, urow, 0, xq_u,           0, 1);
                const float h = llama_dna_act(L->act, g) * u;
                out[i] = (L->params->nodown && !L->params->down_ladder) ? h : h - L->mu[i];
                n_active++;
            }
            L->pred_tok.fetch_add(1, std::memory_order_relaxed);
            L->pred_act.fetch_add(n_active, std::memory_order_relaxed);
            if (L->params->measure) {
                L->meas_mlp_gate.fetch_add(n_active * (uint64_t) L->n_embd, std::memory_order_relaxed);
                L->meas_mlp_up.fetch_add(n_active * (uint64_t) L->n_embd, std::memory_order_relaxed);
            }
        }
    }
}

// op_expert_down: src0 = delta, src1 = weights [1, n_expert_used, n_tokens],
// src2 = selected_experts -> y [n_embd, n_tokens]
void llama_dna::op_expert_down(ggml_tensor * dst, int ith, int nth, void * userdata) {
    llama_dna_moe_layer & M = *(llama_dna_moe_layer *) userdata;
    const ggml_tensor * delta = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    const ggml_tensor * sel = dst->src[2];

    const int64_t n_embd = dst->ne[0];
    const int64_t n_tokens = dst->ne[1];
    const int64_t n_slots = delta->ne[1];
    const int64_t n_ff = delta->ne[0];

    const size_t n_tiles =
        ((size_t) n_embd + DNA_IQ3_CXS2_WEIGHTS_PER_LINE - 1) /
        DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
    const size_t tiles_per_thread = (n_tiles + nth - 1) / nth;
    const size_t tile_0 = std::min((size_t) ith * tiles_per_thread, n_tiles);
    const size_t tile_1 = std::min(tile_0 + tiles_per_thread, n_tiles);
    if (tile_0 >= tile_1) {
        return;
    }

    thread_local std::vector<std::vector<dna_iq3_cxs2_active_neuron>> active_by_slot;
    active_by_slot.resize((size_t) n_slots);
    thread_local std::vector<std::vector<dna_iq3_cxs2_active_neuron>> active_by_slot_lq;
    active_by_slot_lq.resize((size_t) n_slots);
    for (auto & v : active_by_slot_lq) { v.clear(); }
    alignas(64) float tile_accum[DNA_IQ3_CXS2_WEIGHTS_PER_LINE];

    for (int64_t t = 0; t < n_tokens; ++t) {
        float * y = (float *) ((char *) dst->data + t*dst->nb[1]);

        for (int64_t s = 0; s < n_slots; ++s) {
            std::vector<dna_iq3_cxs2_active_neuron> & active = active_by_slot[s];
            active.clear();

            const int32_t e =
                ((const int32_t *) sel->data)[t*sel->nb[1]/sizeof(int32_t) + s];
            if (e < 0 || e >= M.n_expert) {
                continue;
            }
            llama_dna_layer * L = M.experts[e];
            if (!L || L->c0.empty() || !llama_dna_down_any_packed(*L)) {
                continue; // unpacked sparse down (see op_down guard)
            }

            const float weight = ((const float *) weights->data)[
                t*weights->nb[1]/sizeof(float) + s*weights->nb[0]/sizeof(float)];
            const float * d = (const float *) (
                (const char *) delta->data + s*delta->nb[1] + t*delta->nb[2]);
            for (int64_t i = 0; i < n_ff; ++i) {
                if (d[i] != 0.0f) {
                    active.push_back({
                        (int32_t) i,
                        weight * d[i],
                    });
                }
            }
            // Step-4: split into HQ/LQ tiers when the ladder is packed.
            if (L->params->down_ladder && (!L->down_iq1s.empty() || !L->down_blocks_lq.empty())) {
                auto & lq_active = active_by_slot_lq[s];
                lq_active.clear();
                size_t w = 0;
                const bool by_active = L->params->down_by_active &&
                    (int64_t) L->down_tier.size() == L->n_ff;
                for (size_t r = 0; r < active.size(); ++r) {
                    const int32_t idx = active[r].index;
                    const float aval = active[r].activation; // weight * delta
                    bool use_lq;
                    if (by_active) {
                        use_lq = L->down_tier[(size_t) idx] == 0;
                    } else {
                        const double score = fabs((double) aval) * (double) L->down_sigma[(size_t) idx];
                        use_lq = score <= (double) L->params->down_tol2;
                    }
                    if (use_lq) {
                        lq_active.push_back(active[r]);
                    } else {
                        active[w++] = active[r];
                    }
                }
                active.resize(w);
                if (ith == 0) {
                    L->pred_down_hq.fetch_add((uint64_t) active.size(), std::memory_order_relaxed);
                    L->pred_down_lq.fetch_add((uint64_t) lq_active.size(), std::memory_order_relaxed);
                }
            }
            if (ith == 0 && L->params->measure) {
                L->meas_mlp_down.fetch_add(
                    (uint64_t) active.size() * (uint64_t) L->n_embd,
                    std::memory_order_relaxed);
            }
        }

        for (size_t tile = tile_0; tile < tile_1; ++tile) {
            const size_t j_offset =
                tile * DNA_IQ3_CXS2_WEIGHTS_PER_LINE;
            const size_t j_count = std::min(
                (size_t) DNA_IQ3_CXS2_WEIGHTS_PER_LINE,
                (size_t) n_embd - j_offset);
            const size_t n_subblocks =
                (j_count + DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK - 1) /
                DNA_IQ3_CXS2_WEIGHTS_PER_SUBBLOCK;
            std::fill(tile_accum,
                      tile_accum + DNA_IQ3_CXS2_WEIGHTS_PER_LINE,
                      0.0f);

            for (int64_t s = 0; s < n_slots; ++s) {
                const int32_t e =
                    ((const int32_t *) sel->data)[t*sel->nb[1]/sizeof(int32_t) + s];
                if (e < 0 || e >= M.n_expert) {
                    continue;
                }
                llama_dna_layer * L = M.experts[e];
                if (!L) {
                    continue;
                }

                const float weight = ((const float *) weights->data)[
                    t*weights->nb[1]/sizeof(float) + s*weights->nb[0]/sizeof(float)];
                for (size_t j = 0; j < j_count; ++j) {
                    tile_accum[j] += weight * L->c0[j_offset + j];
                }

                if (!L->down_q5k.empty() || !L->down_iq1s.empty()) {
                    // C-only block-tier dispatch (Q5_K HQ / IQ1_S LQ).
                    llama_dna_down_add_tier(tile_accum, tile, j_offset, j_count, n_subblocks,
                            active_by_slot[s].data(), active_by_slot[s].size(), *L, false);
                    llama_dna_down_add_tier(tile_accum, tile, j_offset, j_count, n_subblocks,
                            active_by_slot_lq[s].data(), active_by_slot_lq[s].size(), *L, true);
                }
#if defined(LLAMA_DNA_X86)
                else if (g_x86_fast) {
                    dna_iq3_cxs2_down_tile_accum_avx2(
                        tile_accum,
                        active_by_slot[s].data(),
                        active_by_slot[s].size(),
                        tile,
                        L->down_blocks_per_neuron,
                        L->down_blocks.data(),
                        L->down_scales.data(),
                        n_subblocks);
                    if (!active_by_slot_lq[s].empty()) {
                        dna_iq3_cxs2_down_tile_accum_avx2(
                            tile_accum,
                            active_by_slot_lq[s].data(),
                            active_by_slot_lq[s].size(),
                            tile,
                            L->down_blocks_per_neuron,
                            L->down_blocks_lq.data(),
                            L->down_scales_lq.data(),
                            n_subblocks);
                    }
                } else
#endif
                {
                    dna_iq3_cxs2_down_tile_accum(
                        tile_accum,
                        active_by_slot[s].data(),
                        active_by_slot[s].size(),
                        tile,
                        L->down_blocks_per_neuron,
                        L->down_blocks.data(),
                        L->down_scales.data(),
                        n_subblocks);
                    if (!active_by_slot_lq[s].empty()) {
                        dna_iq3_cxs2_down_tile_accum(
                            tile_accum,
                            active_by_slot_lq[s].data(),
                            active_by_slot_lq[s].size(),
                            tile,
                            L->down_blocks_per_neuron,
                            L->down_blocks_lq.data(),
                            L->down_scales_lq.data(),
                            n_subblocks);
                    }
                }
            }

            memcpy(y + j_offset, tile_accum, j_count * sizeof(float));
        }
    }
}
