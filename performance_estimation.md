# Performance and Working Memory Estimation (DEA + DNP + DNA)

These numbers are **analytical estimates** for single-token decode (`n_tokens = 1`) on sparse MoE models, assuming memory-bandwidth-bound execution and fast SIMD kernels. They have not yet been measured end-to-end on Ook.

## Assumptions

- **Async attention:** a separate low-compute, low-bandwidth algorithm that reads only select values instead of streaming all attention weights/KV cache. Its latency (a few hundred microseconds) is hidden off the critical path on CPU threads, so routed MoE MLP dominates the critical path (`f = 85-90%`).
- **DEA (Dynamic Expert Activation):** nominal `n_expert_used = 8`, average `k = 3-4` active experts (`37.5%-50.0%`), dropping to `k = 2` (`25%`) in extreme cases.
- **DNP + DNA skipping:** `HQ = Q4_K` (`4.50 bpw`) or `Q5_K` (`5.50 bpw`), `LQ = TQ1_0` (`1.6875 bpw`), with `Q2_K` (`2.625 bpw`) listed for reference. Exact `ggml` block sizes are from `ggml/src/ggml-common.h`.
- **4 KiB page-aligned per-neuron quant format:** packs `(gate[i], up[i], down[:, i])` into 4 KiB pages using new page-aligned quant formats (replacing legacy 256-wide block types), eliminating both spatial false sharing across neurons and padding waste.

---

## 1. Per-expert weight traffic (bpw)

Baseline dense `Q4_K` expert (`gate + up + down`): `3 x 4.50 = 13.50 bpw`.

| Mode (per active expert) | `gate` | `up` | `down` | Total (bpw) | vs Dense |
|---|---:|---:|---:|---:|---:|
| Dense `Q4_K` | 4.50 | 4.50 | 4.50 | 13.50 | - |
| DNP (`TQ1_0` on `gate`/`up`, full HQ `down`, `p=35%`) | 2.67 | 2.67 | 4.50 | 9.84 | -27.1% (1.37x) |
| DNP (`TQ1_0` on `gate`/`up`/`down`, no skip, `p=35%`) | 2.67 | 2.67 | 2.67 | 8.02 | -40.6% (1.68x) |
| DNP + DNA skip (`TQ1_0` `gate`, `mu`/`c0` on `up`/`down`, `p=35%`) | 2.67 | 1.58 | 1.58 | 5.82 | -56.9% (2.32x) |
| DNP + DNA skip (`Q2_K` `gate`, `mu`/`c0` on `up`/`down`, `p=35%`) | 3.28 | 1.58 | 1.58 | 6.43 | -52.4% (2.10x) |
| DNP + DNA skip (`TQ1_0` `gate`, `mu`/`c0` on `up`/`down`, `p=20%`) | 2.25 | 0.90 | 0.90 | 4.05 | -70.0% (3.33x) |

With `HQ = Q5_K` (`16.50 bpw` baseline) and `TQ1_0` at `p = 35%`, DNP + DNA skip drops to **6.87 bpw (-58.4%, 2.40x)**.

---

## 2. Combined DEA + DNP + DNA routed MoE traffic

DEA scales routed-expert weight traffic linearly by `k / n_expert_used`. For `Q4_K + TQ1_0` with DNP + DNA skip (`mu`/`c0` on `up`/`down`):

| Active experts `k` (of 8) | Active neurons `p` | MoE traffic vs dense (`r`) | Reduction |
|---|---:|---:|---:|
| `4 / 8` (average high) | 35% | 21.6% (`0.216`) | -78.4% (4.64x) |
| `3 / 8` (average low) | 35% | 16.2% (`0.162`) | -83.8% (6.18x) |
| `2 / 8` (extreme case) | 35% | 10.8% (`0.108`) | -89.2% (9.28x) |
| `4 / 8` | 20% | 15.0% (`0.150`) | -85.0% (6.67x) |
| `3 / 8` | 20% | 11.3% (`0.113`) | -88.8% (8.89x) |
| `2 / 8` | 20% | 7.5% (`0.075`) | -92.5% (13.33x) |

---

## 3. End-to-end generation speedup (Amdahl's Law)

With async attention off the critical path and low bandwidth, `Speedup = 1 / ((1 - f) + f * r)` for `Q4_K + TQ1_0`, DNP + DNA skip at `p = 35%`:

| Routed MoE share `f` | `k = 4/8` (`r=0.216`) | `k = 3/8` (`r=0.162`) | `k = 2/8` (`r=0.108`) |
|---:|---:|---:|---:|
| 85% | 3.00x | 3.48x | 4.14x |
| 90% | 3.40x | 4.07x | 5.07x |

At `p = 20%` and `f = 90%`, the ceiling rises to **4.26x** (`k=4/8`), **4.96x** (`k=3/8`), and **5.97x** (`k=2/8`).

---

## 4. Working memory over a stretch of a few seconds

Distinguish between **per-token bandwidth** and **unique weight pages touched over ~50-150 tokens**:

- **Per-token streaming set:** drops by **~78%-89%** on routed MoE weights at `p=35%`, `k=2-4/8`.
- **Rare / warm experts (1-3 activations in a few seconds):**
  - DEA avoids faulting in many tail experts altogether (especially with cache-aware expert substitution from [DEA.md](DEA.md)).
  - With **4 KiB page-aligned per-neuron `(gate, up, down)` layout**, an expert activated once faults only ~35% (or ~20%) of its HQ pages with zero false sharing of silent neighbors.
- **Hot experts (10+ activations in a few seconds):**
  - Temporal union still grows across tokens (under independent draws, `1 - 0.65^N` reaches 73% at `N=3`, 88% at `N=5`, and 99% at `N=10`; real token-to-token neuron correlation lowers this somewhat).
  - Persistently cold neurons within a topic/window cost **0 HQ pages** in RAM.
- **Extra `LQ` footprint (relative to HQ):**
  - `TQ1_0` on `gate` only (DNA skip `up`/`down`): **+12.5%** vs `Q4_K` (**+10.2%** vs `Q5_K`).
  - `TQ1_0` on `gate` + `up` (DNA skip `down`): **+25.0%** vs `Q4_K` (**+20.5%** vs `Q5_K`).
  - `TQ1_0` on `gate` + `up` + `down`: **+37.5%** vs `Q4_K` (**+30.7%** vs `Q5_K`).

---

## 5. Practical notes for the 4 KiB-aligned format

Legacy 256-wide block types (`Q4_K`, `Q5_K`) do not align cleanly to 4 KiB pages when bundling `(gate[i], up[i], down[:, i])` (`3 * n_embd` weights per neuron):
- `n_embd = 1536`, `Q4_K`: 2,592 B (36.7% waste in 4 KiB).
- `n_embd = 2048`, `Q4_K`: 3,456 B (15.6% waste in 4 KiB).
- `n_embd = 2048`, `Q5_K`: 4,224 B (just 128 B over 4 KiB -> 48.4% waste in 8 KiB).
- `n_embd = 2560`, `Q4_K`: 4,320 B (47.3% waste in 8 KiB).
- `n_embd = 4096`, `Q4_K`: 6,912 B (15.6% waste in 8 KiB).

Designing a new 4 KiB-aligned per-neuron quant avoids this padding overhead and gives clean single-page (or exact multi-page) fetches per active neuron. For SSD/NVMe paging, batching active-neuron reads with sufficient queue depth is important to keep random 4 KiB read bandwidth high.
