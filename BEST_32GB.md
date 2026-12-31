# Best-known settings for large-model inference in 32 GB RAM

Both models are MoE. Weights are mmap'd (`CPU_Mapped`); only touched pages
reside in RAM. `LLAMA_DNA_VERBOSE=1` + `LLAMA_GRAPH_REUSE_DISABLE=1` give
per-layer tier counters in the logs.

## Shared scheme (measured best on Qwen4-35B; see `DNP.md`)

- **DNP-only** (`--dnp-lq`, no `--dna`): affine-corrected IQ1_S gate
  (`ĝ = aᵢ·g̃ + bᵢ`, persisted in calib flags 16/32/64/128/256), HQ-first
  latch `LLAMA_DNP_WAIT=1`, dead-zone `|ĝ−med| ≥ band`.
- **Borderline recompute** (`LLAMA_DNP_ABLATE=5`, window [0.8, 1.25]×band):
  HQ gate dot only near the boundary — the knee of the PPL-vs-bpw front.
  [0.5, 1.5] = dense-HQ quality; ablate=6/7 ladders and sparse down are
  all dominated (Steps 2–4).
- **Up**: HQ for active, LQ for inactive (`LLAMA_DNP_SKIP_UP_LQ=0`;
  mu-skip segfaults and is dominated anyway).
- **Down**: **dense HQ** (`nodown`) — sparse δ-form down (Q5_K/IQ3_CXS2/
  IQ1_S tiers, score or by-active partition) never beats it (Steps 4–4c).
- **Decode only**: `-ub 1` (DNP routes `n_tokens == 1` only; prefill falls
  back to dense HQ).
- Calibration: build once in combined mode (`--dna --dnp-lq`,
  `LLAMA_DNA_CALIB=64`), reuse via `LLAMA_DNP_CALIB_LOAD`.
- Memory discipline: `--cache-ram 0`, `-c FF_TOKEN_CTX`, `--fit off`.
  DNA/DNP loads disable whole-file prefetch and advise `MADV_RANDOM` on
  expert ranges — the kernel pages in only the experts actually routed.

## a) Qwen4-35B-A3B (`qwen4exp`, 41 layers, 256 experts/layer, top-8)

Files: `Qwen4-35B-A3B-UD-Q4_K_XL` (35 GB total; shard1 types Q5_K/Q4_K/Q6_K)
+ `Qwen4-35B-A3B-UD-IQ1_S` (9.7 GB). Calib: `~/dnp-results/upladder35/qwen35-up.calib` on `ook`.

```sh
LLAMA_DNP_ABLATE=5 LLAMA_DNP_BORDER_LO=0.8 LLAMA_DNP_BORDER_HI=1.25 \
LLAMA_DNP_CALIB_LOAD=$HOME/dnp-results/upladder35/qwen35-up.calib LLAMA_DNP_R=0 LLAMA_DNP_T=0.3 \
LLAMA_DNA_VERBOSE=1 LLAMA_GRAPH_REUSE_DISABLE=1 \
./build/bin/llama-cli -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dnp-lq Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf \
  --fit off --cache-ram 0 -c 8192 -ub 1 -b 512 -t 10 -ngl 0
```

Measured (WikiText-2, `-ub 1`): dense HQ PPL 5.7229 (4×512); DNP best
5.7457 @ [0.5,1.5] (3.14 eff. bpw) / 5.8939 @ [0.8,1.25] (2.61 eff. bpw)
vs dense 4.6 eff. bpw. **Memory on 32 GB: fits with a wide headroom** —
routing touches ~40% HQ + ~57% LQ gate/up rows per token (page-granular,
expert-local), calibration state is small; the binding consumer is KV:
~0.31 MB/token (2 KV heads × 256 dim × 41 layers, f16) → 8k ctx ≈ 2.5 GB,
32k ≈ 10 GB. Keep `-c ≤ 16384` to leave room for page cache + OS.

## b) Mistral 5 Nano — `NemoChonk-Nano-95B-A7B-Preview` (`nemochonk` arch)

Files on `ook`: `UD-Q4_K_XL` (50.6 GB total; experts **MXFP4** 44.5 GB +
Q8_0 attention 4.8 GB — "Q4_K_XL" here denotes the mix, not K-quants),
imatrix (272 MB), MTP head (3.3 GB). 40 layers, 512 experts, embedding
3072, FFN 12288 (dense path) — **no `*_expert_feed_forward_length`**
(0 = arch default), **1 shared expert**, top-10.

**Status: NOT yet runnable under DNP** — two blockers:

1. **No LQ GGUF exists** for this model (no IQ1_S file on `ook`). Produce
   one first (quantize from 16-bit source with the provided imatrix;
   never double-quantize):
   ```sh
   ./build/bin/llama-quantize --imatrix NemoChonk-Nano-95B-A7B-Preview-UD.imatrix.gguf \
     <16bit-source.gguf> NemoChonk-Nano-95B-A7B-Preview-UD-IQ1_S.gguf IQ1_S
   ```
2. **DNP pairing for `nemochonk` is unverified** — `get_moe_expert` must
   pair the arch's expert tensors (MXFP4 experts; shared expert) with the
   LQ file's. Expect to fix pairing rejects on first run (log says
   `DNA disabled: ...`); run `test-dnp-proof` first.

Once paired, the recipe is (a) with Nano paths + a fresh NNpoly calib
(combined `CALIB=64` warmup → save → load):

```sh
# warmup (once): combined --dna --dnp-lq IQ1_S, LLAMA_DNA_CALIB=64,
#   LLAMA_DNP_CALIB_SAVE=~/nano-up.calib
LLAMA_DNP_ABLATE=5 LLAMA_DNP_BORDER_LO=0.8 LLAMA_DNP_BORDER_HI=1.25 \
LLAMA_DNP_CALIB_LOAD=$HOME/nano-up.calib LLAMA_DNP_R=0 LLAMA_DNP_T=0.3 \
LLAMA_DNA_VERBOSE=1 LLAMA_GRAPH_REUSE_DISABLE=1 \
./build/bin/llama-cli -m NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --dnp-lq NemoChonk-Nano-95B-A7B-Preview-UD-IQ1_S-00001-of-00002.gguf \
  --fit off --cache-ram 0 -c 4096 -ub 1 -b 512 -t 10 -ngl 0
```

**Memory reality check (32 GB):** do *not* expect the Qwen4 headroom.
10/512 experts per layer are routed per token (dense FFN path 12288 wide
when the shared/dense branch fires); MXFP4 expert pages touched per token
are ~2% of the expert pool but the pool is 44.5 GB, and `MADV_RANDOM`
only bounds residency to pages *touched*. Working set ≈ routed experts
(10 × 40 layers) + Q8_0 attention (4.8 GB if fully paged) + KV
(~0.4 MB/token f16, 2 KV heads). **Start `-c 4096`, watch RSS/`/proc` page
residency, raise only with headroom.** If residency exceeds RAM, the
fallback is *not* dense (50 GB file) — it is IQ1_S-only dense (file
~15–18 GB at 1.56 bpw over 95B params) until DNP pairing lands.
