#pragma once

// DNA - Dynamic Neuron Activation
//
// Runtime calibrated neuron skipping for dense and MoE FFNs on the CPU backend.
// An approximate gate projection (IQ4_XS by default, or any ggml quant reusing the
// native CPU vec_dot kernel, selected via --dnapred) routes each neuron to silent
// or active. Active neurons get the full precision gate/up/down, silent neurons
// contribute a calibrated bias.
// Calibration runs on the first tokens of normal inference, no model file or API change is needed.
//
// Supported affine terms (Restrictions 3, 4):
//   up_b / gate_b  / down_b  : per-neuron / per-output biases, stored as f32 vectors
//   up_s / gate_s  / down_s  : per-tensor scalar scales, shape {1}; applied in dense graph order
//                              (bias then scale for gate/up, scale after down projection for down)
// Activations (Restriction 7): non-F32 inputs are cast to F32 in the graph before the DNA ops;
//                              the kernels always see F32.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

enum llama_dna_phase {
    LLAMA_DNA_PHASE_STATS,   // per-neuron gate statistics and estimator bias
    LLAMA_DNA_PHASE_BIAS,    // silent-neuron bias mu with the final dead zone rule
    LLAMA_DNA_PHASE_PREDICT,
};

struct llama_dna_layer;
struct llama_dna_moe_layer;

struct llama_dna_moe_layer {
    int il = -1;
    int n_expert = 0;
    int n_expert_used = 0;
    std::vector<llama_dna_layer *> experts;
};

struct llama_dna_stats {
    bool enabled = false;
    int  n_layers_on  = 0;
    int  n_layers_off = 0;
    int  n_phase_stats   = 0;
    int  n_phase_bias    = 0;
    int  n_phase_predict = 0;
    uint32_t calib_done = 0;
    uint32_t calib_total = 0;
    double act_min = 0.0;
    double act_max = 0.0;
    double act_avg = 0.0;
    uint64_t pred_tokens = 0;
    uint64_t meas_mlp_up = 0;
    uint64_t meas_mlp_gate = 0;
    uint64_t meas_mlp_down = 0;
    // DNP (predict phase only): neuron evaluations by precision.
    // pred_lq/pred_hq count gate+up actually touched; pred_mu counts
    // inactive neurons emitted via mu with no gate/up touched.
    uint64_t pred_lq = 0;
    uint64_t pred_hq = 0;
    uint64_t pred_mu = 0;
    uint64_t pred_border = 0; // extra HQ gate dots from borderline recompute (ablate=5)
    uint64_t pred_mq = 0;     // MQ gate dots (ablate=6 routing estimator)
    uint64_t pred_down_hq = 0; // Step-4: active neurons taking HQ down tier
    uint64_t pred_down_lq = 0; // Step-4: active neurons taking LQ down tier
    // per-expert threshold solve (DNP): achieved preserved deviation energy
    double   r_min = 1.0;
    double   r_avg = 0.0;
    double   r_max = 0.0;
    double   thresh_min = 0.0;
    double   thresh_avg = 0.0;
    double   thresh_max = 0.0;
    uint32_t n_thresh_solved = 0;
};

// predictor kind: kQuant = re-quantized gate weights in any ggml type with a CPU
// vec_dot kernel (default IQ4_XS; the XOR sign predictor is known-bad and removed)
enum llama_dna_pred_kind {
    LLAMA_DNA_PRED_QUANT = 0,
};

// parse a predictor name (a ggml type name such as "iq4_xs", case-insensitive)
// returns false when the name is not a ggml type
bool llama_dna_pred_from_name(const char * name, enum llama_dna_pred_kind & kind, enum ggml_type & type);

// gate activation applied to g before the up multiply (dna_act): SILU = silu(g),
// GELU = tanh-approximation gelu(g) as used by ggml_geglu_split
enum llama_dna_act {
    LLAMA_DNA_ACT_SILU = 0,
    LLAMA_DNA_ACT_GELU,
    LLAMA_DNA_ACT_GELU_ERF,
    LLAMA_DNA_ACT_RELU,
};

struct llama_dna_params {
    const llama_model * model_lq = nullptr;
    const llama_model * model_mq = nullptr; // optional middle tier (ablate=6)
    bool     dna_only     = false; // calibrate with the quant predictor and skip inactive neurons (DNA)
    bool     dnp_only     = false; // route from token 0 with a safe threshold, refined online (DNP-only)
    bool     has_dnp_lq   = false; // an LQ model is loaded; combined DNA+DNP when dna_only too
    float    dnp_safe_T   = 0.3f;  // DNP-only seed threshold (imatrix Q5/IQ3 sweep best, flat 0.2-1.0)
    float    dnp_r_target = 0.95f; // preserved deviation energy target per expert/layer; 0 = off (use global T)
    std::string calib_save;        // LLAMA_DNP_CALIB_SAVE: write refined state here at exit
    std::string calib_load;        // LLAMA_DNP_CALIB_LOAD: read state from here at layer creation
    int32_t     ablate = 0;        // LLAMA_DNP_ABLATE diagnostics (0=off,1=oracle_route,2=hq_gate_active,3=hq_up_inactive,4=hq_gate_inactive,5=borderline_hq_recompute,6=mq_oracle_route,7=posterior_hq_recompute)
    std::string mq_path;           // LLAMA_DNP_MQ: optional middle-tier GGUF for ablate=6
    float       border_lo = 0.5f;  // LLAMA_DNP_BORDER_LO: borderline window lower edge (x band)
    float       border_hi = 1.5f;  // LLAMA_DNP_BORDER_HI: borderline window upper edge (x band)
    float       post_z    = 1.0f;  // LLAMA_DNP_POST_Z: posterior window half-width in widened sigma units (ablate=7)
    float       post_w    = 1.4f;  // LLAMA_DNP_POST_W: sigma widening factor for heavy tails (ablate=7)
    bool        up_ladder = false; // LLAMA_DNP_UP_LADDER: three-way up tier choice for inactive neurons (mu/LQ/HQ)
    float       up_tol    = 0.0f;  // LLAMA_DNP_UP_TOL: max expected |delta h| RMS to accept a cheaper up tier (0 = ladder off)
    bool        down_ladder = false; // LLAMA_DNP_DOWN_LADDER: transposed dual-pack down; HQ iff |delta|*sigma_down > tol2 (see below)
    float       down_tol2   = 0.0f;  // LLAMA_DNP_DOWN_TOL2: accept LQ down iff |delta|*sigma_down,i <= tol2 (0 = all HQ)
    enum ggml_type down_hq_type = GGML_TYPE_Q5_K;     // LLAMA_DNP_DOWN_HQ_FMT: sparse HQ down format (q5_k|iq3_cxs2)
    enum ggml_type down_lq_type = GGML_TYPE_IQ1_S;    // LLAMA_DNP_DOWN_LQ_FMT: sparse LQ down format (iq1_s|iq3_cxs2)
    bool        down_by_active = false; // LLAMA_DNP_DOWN_BY_ACTIVE=1: HQ down for route-active neurons, LQ(=MQ) down for route-inactive computed neurons (overrides score split)
    uint32_t dnp_wait     = 1;     // DNP-only HQ-first latch: consecutive inactive tokens before LQ
    float    thresh     = 0.5f;  // dead zone half-width, in units of mean |g~| or per-neuron std (see zmode)
    uint32_t n_calib    = 256;   // calibration tokens per phase (calibration runs on the first tokens of inference)
    float    min_active = 0.02f; // floor on the active fraction per layer
    int      zmode      = 0;     // 0: band = thresh * mean |g~|, 1: band = thresh * per-neuron std of g~
    int      max_batch  = 32;    // larger batches use the dense FFN, skipping neurons only pays off when memory bound
    int      verbose    = 0;
    bool     measure    = false;
    bool     nodown     = false; // use regular full down matmul; skip sparse down preparation
    bool     dnp_skip_up_lq = false;
    enum llama_dna_pred_kind pred_kind = LLAMA_DNA_PRED_QUANT;
    enum ggml_type           pred_type = GGML_TYPE_IQ4_XS; // quant predictor type

    // env: LLAMA_DNA_T, LLAMA_DNA_CALIB, LLAMA_DNA_MIN_ACTIVE, LLAMA_DNA_ZMODE, LLAMA_DNA_MAX_BATCH, LLAMA_DNA_VERBOSE, LLAMA_DNA_PRED, LLAMA_DNP_SKIP_UP_LQ, LLAMA_DNP_T, LLAMA_DNP_WAIT, LLAMA_DNP_R, LLAMA_DNP_CALIB_SAVE, LLAMA_DNP_CALIB_LOAD, LLAMA_DNP_ABLATE, LLAMA_DNP_BORDER_LO, LLAMA_DNP_BORDER_HI, LLAMA_DNP_POST_Z, LLAMA_DNP_POST_W, LLAMA_DNP_UP_LADDER, LLAMA_DNP_UP_TOL, LLAMA_DNP_DOWN_LADDER, LLAMA_DNP_DOWN_TOL2, LLAMA_DNP_DOWN_HQ_FMT, LLAMA_DNP_DOWN_LQ_FMT, LLAMA_DNP_DOWN_BY_ACTIVE
    static llama_dna_params from_env();

    // select the predictor by name (ggml type name); throws std::runtime_error on unknown names
    void set_pred_from_name(const char * name);
};

class llama_dna {
public:
    llama_dna(const llama_model & model, ggml_backend_t backend_cpu, const llama_dna_params & params);
    ~llama_dna();

    // state for the dense FFN of layer il, nullptr when the layer cannot use DNA
    // the *_b / *_s tensors may be nullptr (absent affine terms); non-null ones must be
    // readable f32 host tensors with shapes gate_b/up_b={n_ff}, down_b={n_embd}, *_s={1}
    llama_dna_layer * get_layer(int il,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_b, const ggml_tensor * up_b, const ggml_tensor * down_b,
        const ggml_tensor * gate_s, const ggml_tensor * up_s, const ggml_tensor * down_s,
        enum llama_dna_act act);

    // state for one MoE expert of layer il.
    llama_dna_layer * get_moe_expert(int il, int expert,
        const ggml_tensor * gate_up_exps, const ggml_tensor * gate_exps, const ggml_tensor * up_exps,
        const ggml_tensor * down_exps, enum llama_dna_act act);

    // state for the shared dense FFN, nullptr when the layer cannot use DNA
    // (same affine rules as get_layer; act is the shared FFN's gate activation;
    //  stored in `layers` under the shared ffn_gate key, not a MoE holder)
    llama_dna_layer * get_shared_layer(int il,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * down,
        const ggml_tensor * gate_b, const ggml_tensor * up_b, const ggml_tensor * down_b,
        const ggml_tensor * gate_s, const ggml_tensor * up_s, const ggml_tensor * down_s,
        enum llama_dna_act act);

    // MoE holder for layer il (fallback for kernels that need the holder). The
    // common path is per-expert get_moe_expert + the static ops below.
    llama_dna_moe_layer * get_moe_layer(int il,
        const ggml_tensor * gate_up_exps, const ggml_tensor * gate_exps, const ggml_tensor * up_exps,
        const ggml_tensor * down_exps, enum llama_dna_act act);

    static bool moe_is_predict(const llama_dna_moe_layer * moe);

    // moe_is_predict for DNA/combined; for DNP-only every non-null expert
    // routes from token 0, so this is true once the holder exists
    bool moe_can_route(const llama_dna_moe_layer * moe) const;

    // per-expert routed delta: userdata is the llama_dna_moe_layer*, src0 = x,
    // src1 = gate_up_exps (or gate_exps), src2 = selected_experts ->
    // delta [n_ff, n_expert_used, n_tokens]
    static void op_expert_route(ggml_tensor * dst, int ith, int nth, void * userdata);
    // weighted down: userdata is the llama_dna_moe_layer*, src0 = delta,
    // src1 = router weights [1, n_expert_used, n_tokens], src2 = selected_experts ->
    // y [n_embd, n_tokens] = sum_s w[s] * (D[e_s] @ delta[:,s] + c0[e_s])
    static void op_expert_down(ggml_tensor * dst, int ith, int nth, void * userdata);
    // calibration observe: userdata is the llama_dna_moe_layer*, src0 = x,
    // src1 = gate out, src2 = up out, src3 = selected_experts
    static void op_expert_observe(ggml_tensor * dst, int ith, int nth, void * userdata);

    // apply pending calibration results, returns a counter that changes when the graph topology must change
    uint32_t update();

    static bool layer_is_predict(const llama_dna_layer * layer);

    // true when this layer may route now: DNA layers after calibration,
    // DNP-only layers from token 0 (safe threshold, refined online)
    bool layer_can_route(const llama_dna_layer * layer) const;

    // ggml custom ops, userdata is the llama_dna_layer
    static void op_observe(ggml_tensor * dst, int ith, int nth, void * userdata); // src: x, gate out, up out
    static void op_route  (ggml_tensor * dst, int ith, int nth, void * userdata); // src: x, gate w, up w -> delta [n_ff, n_tokens]
    static void op_down   (ggml_tensor * dst, int ith, int nth, void * userdata); // src: delta -> y [n_embd, n_tokens]
    // effective nodown (dense HQ down): true when the sparse transposed
    // down path is not in use; the down ladder forces the sparse path.
    bool use_nodown() const { return params.nodown && !params.down_ladder; }

    void print_stats() const;
    void print_turn_stats() const;
    llama_dna_stats get_stats() const;
    void reset_measurement();

    // DNP calibration persistence (LLAMA_DNP_CALIB_SAVE / _LOAD); no-op when unset
    void save_calibration() const;
    void load_calibration_for(llama_dna_layer & L);

    const llama_dna_params params;

private:
    typedef const ggml_type_traits_cpu * (*get_type_traits_cpu_t)(enum ggml_type);

    const llama_model & model;

    get_type_traits_cpu_t get_traits = nullptr;

    friend void llama_dna_init_layer_traits(llama_dna *, llama_dna_layer &);

    // keyed by the gate tensor (dense/shared), nullptr entries are rejected layers
    std::map<const ggml_tensor *, std::unique_ptr<llama_dna_layer>> layers;
    std::map<const ggml_tensor *, std::map<int, std::unique_ptr<llama_dna_layer>>> moe_expert_layers;
    std::map<const ggml_tensor *, std::unique_ptr<llama_dna_moe_layer>> moe_layers;

    uint32_t epoch = 1;
};
