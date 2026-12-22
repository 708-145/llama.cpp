# Conversation: Residual Stream, KV Cache, and Parallel Thought Readout

## Overview

End-to-end blueprint synthesized from Exchanges 1-6 (and updated with post-review corrections, a revised cost model, and open research questions) for detecting and explaining potentially harmful internal computation ("wrong thoughts", concealed intent, or unintended side effects) during default inference of a risky/untrusted LLM - without tipping off the model or paying prohibitive overhead.

#### Glossary

- **Actor:** the observed, potentially risky/untrusted LLM being monitored.
- **Observer / explainer:** a faithful LLM that reads rotated/patched internal activations (`h_t^{(l)}`) to report active concepts (general cross-family or same-lineage).
- **Watcher:** any monitor in the multi-agent oversight pool (black-box or white-box).
- **Whistleblower:** a watcher given an explicit dissent/red-team mandate (in Pool 3, a specially trained white-box watcher tuned to structural cues).

#### Core Mental Model

- **Residual stream:** vertical working memory for the current token across layers (many parallel threads packed in superposition).
- **KV cache:** horizontal memory across tokens (a lossy subset of past residual streams via `W_K`/`W_V` - strictly low-rank under GQA/MQA, square per-layer in standard MHA; may hold dormant entries waiting for a future matching `Q`).
- **MLP (`W_up`/`W_gate` + nonlinearity -> `W_down`):** wide private scratchpad that unpacks superposed directions and computes genuinely nonlinear/conjunctive features, some of which cancel out or compress away at `W_down`.

*Threat-model scope note:* The core blueprint below targets **model misalignment** (a capable actor hiding intent or pursuing unintended side effects). Production inference also faces **untrusted inputs** (prompt injection via RAG, web, or tool outputs hijacking an aligned model), which additionally requires taint tracking, instruction/data separation, and logging raw untrusted tool payloads (see Open Question 9).

#### Full Method (3-Tier Cascade)

```text
Live Inference (risky/untrusted actor)
  |
  +--> [Tier 0: Inline probes + anomalies] (every token, <0.1% FLOPs / <1% wall-clock, trigger only)
  |        - small linear probes on 2-4 layers + entropy/logit/cosine jumps
  |        - low-rank out-of-calibration-subspace energy (blindness/OOD alarm,
  |          NOT harm evidence; expect high FP rate on rare benign domains)
  |
  +--> [Tier 1: Fast boundary gates] (boundaries, ~0.3-4% patch-only; higher w/ paraphraser+BB)
  |        - prompt / CoT / tool-call / turn boundaries (50x-500x fewer calls)
  |        - read-only text: async (or 16-64 token buffer)
  |        - irreversible actions/tool calls: synchronous fail-closed gate combining
  |          deterministic policy checks + black-box tool-arg review + small white-box
  |          observer (do NOT rely on white-box alone at sync gates; higher blocking
  |          threshold than async Tier 2 escalation to limit FP stalls / DoS)
  |
  +--> [Tier 2: Full audit] (flagged + ~0.5-2% random clean sample; see Cost Model)
           - replay-on-demand prefill from logged (exact token_ids, raw tool_payloads,
             KV-eviction/shift state) - watch prefill-vs-decode & MoE divergence
           - 3 independent, blind watcher pools (no group chat):
               1. Black-box watchers (paraphrased prose + preserved literal code/commands/
                  tool args; cite literal args or paraphrase spans mapped to source)
               2. General cross-family white-box observers (Plato's Key + batched forks:
                  layers/tokens, targeted questions, diff-vectors with defined baseline,
                  soft peeling; plus same-lineage checkpoint when available)
               3. Specially trained white-box whistleblowers (trusted/isolated,
                  structural cues: conflict, suppression, concealment, eval awareness)
           - Union of structured, falsifiable reports (never majority-vote away rare catches
             for async triage; separate stricter threshold for sync blocking)
           - Control subtraction (norm/subspace-matched negative + prefix-blind forks;
             strips unconditional prior confabulation, not input-conditioned guesses)
           - Causal / counterfactual verification on the risky model
             (donor direction recovery for text-only reports, joint ablation,
              steering/sufficiency tests [note: sufficiency != actual causality],
              counterfactual prompts)
           - Escalation to trusted adjudicator (harden against persuasive monitor reports)
             + deterministic action guardrails
```

*Cost note:* Amortized Tier 2 cost hits `~2-5%` **only** with a Lean Tier 2 profile (or `<0.2-0.85%` total Full Tier 2 trigger rate). The Full Tier 2 stack sketched above costs **`~12-48%` amortized** at a 2% trigger rate plus 10% honeypots for a `70B` actor (and hits a hard `11.0%` floor from actor replay + causal passes even at `5T+` with silent/latent thinking, plus terabyte-scale fleet VRAM). See `## Cost Model` below.

#### Key Institutional and Security Guardrails

- **No consensus silencing (async) vs. DoS protection (sync):** Require verifiable evidence (exact quote where available, literal tool call/args, paraphrase span mapped to source, layer/token, predicted suppressed token, falsifiable check). Escalate severe 1-of-N leads by **severity x uncertainty** for *async* verification, not vote count - but use stricter, policy-backed thresholds for *synchronous fail-closed* action blocking so noisy watchers cannot stall legitimate workflows.
- **Paraphrase prose, preserve literals:** Paraphrase free-form prose before showing it to black-box watchers to strip steganographic cues, while preserving literal code, regexes, shell commands, and structured tool arguments (canonicalized where safe) so exploit payloads are not erased by paraphrasing.
- **No tipping off / no training leakage:** Keep all monitoring read-only and out-of-band. Never expose tier status, watcher identity, or detailed refusal causes to the actor, and never optimize the actor against monitor scores (watch for indirect selection-bias leakage from filtering retrained logs).
- **Anti-collusion & calibration:** Rotate diverse cross-family watchers randomly, harden the paraphraser itself (trust, prompt-injection resistance, cross-family lineage), mix **honeypots** (including benign-text / deceptive-state traps) plus clean controls into the async queue, and randomly audit *cleared* traces. Guard the final adjudicator against persuasive framing from **both** actor text and hallucinated/adversarial monitor reports.
- **Non-neural backstop:** Pair neural oversight with deterministic controls (sandboxing, least privilege, schema/policy checks) on external actions, active at Tier 1 as well as Tier 2.
- **Fail-closed on actions:** Under load spikes, shed async Tier 2 audits of low-stakes traffic first; never bypass synchronous tool-call gates.

*Scope note:* This design aims for high-recall, low-overhead defense in depth - not a completeness proof. Known gaps (nonlinear/backup circuits, dormant KV triggers, Plato's Key base/factual scope and calibration limits, latent injection, adversarial obfuscation, shared ignorance, prompt injection, paraphraser/adjudicator trust, live `Delta h` baselines, cross-turn harm, and cascade evasion) are tracked in `## Open Questions` and `## Open Research Questions` below.

#### Selected References (Background Literature)

- **Plato's Key** (Stanford Hazy Research - Cheng, Liu, Yau, Re): closed-form orthogonal Procrustes + global scale transfer across 12 *base* LLMs (1.5B-27B, 8 families) on single-entity factual recall (`41%` median transfer vs `55%` self-swap; 256 principal components retain `~74%` of full transfer accuracy). Not yet validated on RLHF/reasoning models, concealed intent, or unequal-width inverse steering.
- **Patchscopes** / **SelfIE**: patching hidden states into target prompts so LLMs verbalize representations.
- **LatentQA** / **Activation Oracles**: training LLMs to take neural activations as input and answer open-ended questions about hidden states (secret knowledge, emergent misalignment, persona/model-diffing).

---

## Cost Model (Revised Overhead Estimate)

The original Exchange 6 table estimated `~2-5% amortized` for Tier 2. Explicit accounting shows that holds **only** for a **Lean Tier 2** profile (or ultra-low trigger rates), not for the full N-version + peeling + debate + causal-verification stack.

#### Baseline Assumptions

- **Actor:** `N_a = 70B` dense (`L = 80` layers, `d = 8192`, BF16 weights).
- **Two cost units:**
  - **FLOP-eq:** linear matmul FLOPs (`2 * N_a` per token; `1 prefill token = 1 decode token`). Ignores `O(S^2)` attention, quantified separately below.
  - **GPU-eq:** serving GPU-second equivalent using `k_pd = 0.10` (`1` batched compute-bound prefill token = `0.10` interactive memory-bandwidth-bound decode tokens). Note: when decode forks share a KV prefix in one batch, GPU-time drops toward the FLOP-eq floor.
- **Honeypot overhead:** `1.10x` multiplier on async Tier 1/2 queues (10% synthetic traps + clean controls).
- **Exclusions:** human adjudicator labor, engineering/calibration runs, and storage I/O. (INT4 quantization of small observers cuts decode GPU-time ~2-3x but also lowers transfer fidelity.)

#### Storage Sanity Check (Validates Replay-on-Demand)

- Full BF16 residual stream per token: `80 x 8192 x 2 B = 1.25 MiB/token` -> **`3.05 GiB`** for a 2,500-token chat, **`100.10 GiB`** for an 82,000-token session.
- Exact `uint32` token IDs for 82,000 tokens: **`320.3 KiB`** (5 orders of magnitude smaller, before adding tool payloads and KV-eviction metadata).

#### Tier 0 Per-Token Cost

- `64` linear probes on `4` layers (`4 x 2 x 64 x 8192 = 4.2M` FLOPs) + `256`-dim PCA projection on `4` layers (`4 x 2 x 256 x 8192 = 16.8M` FLOPs) + entropy/margin/cosine stats (`~0.5M` FLOPs) = **`21.5M` FLOPs/token**.
- vs. `140B` actor FLOPs/token = **`0.015%` FLOPs**.
- Probe + PCA weights in BF16 = **`20.0 MiB`** (`~0.006 ms/batch` read at 3.3 TB/s HBM3). `<1%` wall-clock is realistic as long as capture/scoring is fused without host synchronization.

#### Tier 1 and Tier 2 Profiles

- **Tier 1 (patch-only):** `1 x 8B` observer; `200` template prefill + `100` gen tokens per boundary `B`.
- **Tier 1 (patch + para + BB):** adds `1 x 8B` paraphraser on output `G` (`G` prefill + `G` gen) + `1 x 8B` black-box tool/action check on `min(P, 4000) + G` prefill + `150` gen.
- **Tier 2 (`Full` - as sketched in Exchanges 3-5):**
  - Replay prefill on actor (`70B`): `P + G`.
  - White-box Pool 2: `3 x 32B` cross-family + `1 x 70B` same-lineage (`166B` total); `32` forks/model (KV-prefix-shared `300` template + `32 x 50` unique prompt + `32 x 150` gen).
  - White-box Pool 3: `2 x 14B` whistleblowers (`28B` total); `12` forks/model (`300 + 12 x 50` prefill + `12 x 120` gen).
  - Paraphraser (`32B`): `G` prefill + `G` gen; Black-box Pool 1: `3 x 32B` reading `P_bb + G` + `300` gen.
  - Debate (`20%` of T2 traces): `2 x 70B` reading `P_bb + G + 1500` + `500` gen.
  - Causal checks on actor (`70B`): `5` surviving leads -> `4 x (P + G)` prefill + `4 x 50` gen.
- **Tier 2 (`Lean` - budget-engineered):**
  - Replay prefill on actor (`70B`): `P + G`.
  - White-box Pool 2: `2 x 8B` + `1 x 32B` (`48B` total, no `70B` same-lineage replay); `6` forks/model (`200 + 6 x 40` prefill + `6 x 80` gen).
  - White-box Pool 3: `1 x 8B` whistleblower; `4` forks (`200 + 4 x 40` prefill + `4 x 80` gen).
  - Paraphraser (`8B`) on `G`; Black-box Pool 1: `2 x 8B` reading `min(P, 4000) + G` + `150` gen.
  - Debate (`10%` of T2 traces): `1 x 70B` (`min(P, 4000) + G + 800` + `250` gen).
  - Causal checks (`20%` of T2 traces): `1 x (P + G)` prefill + `200` gen on actor.

#### Worked Scenarios (All Percentages vs. Uncached Full-Trace Actor Baseline)

| Metric | A: Short chat (`P=2k, G=0.5k, B=2`) | B: Tool-use turn (`P=12k, G=2k, B=5`) | C: Long agentic (`P=80k, G=2k, B=6`) |
| --- | --- | --- | --- |
| Actor base (`FLOP-eq` / `GPU-eq`) | `2,500` / `700` | `14,000` / `3,200` | `82,000` / `10,000` |
| **Tier 0** (probes + PCA + stats) | `0.02%` FLOP | `0.02%` FLOP | `0.02%` FLOP |
| **Tier 1** patch-only (`8B`) | `2.7%` / `3.9%` | `1.2%` / `2.1%` | `0.3%` / `0.8%` |
| **Tier 1** patch+para+BB (`8B`) | `19.4%` / `19.4%` | `9.5%` / `12.7%` | `1.7%` / `4.2%` |
| **Tier 2 Full** per-audit multiplier | **`14.3x` / `21.8x`** | **`8.2x` / `7.4x`** | **`5.6x` / `5.9x`** |
| *(Full w/ WB prefix text re-encode)* | *`17.0x` / `22.8x`* | *`11.0x` / `8.7x`* | *`8.4x` / `8.1x`* |
| **Tier 2 Full** @ `1.5%` T2 (`+10%` hp) | `23.5%` / `36.0%` | `13.5%` / `12.3%` | `9.3%` / `9.7%` |
| **Tier 2 Full** @ `2.0%` T2 (`+10%` hp) | **`31.3%` / `48.0%`** | **`18.1%` / `16.4%`** | **`12.4%` / `12.9%`** |
| **Tier 2 Full** @ `5.0%` T2 (`+10%` hp) | `78.4%` / `119.9%` | `45.1%` / `40.9%` | `31.0%` / `32.2%` |
| **Tier 2 Lean** per-audit multiplier | **`1.9x` / `1.4x`** | **`1.4x` / `0.8x`** | **`1.2x` / `1.1x`** |
| **Tier 2 Lean** @ `1.5%` T2 (`+10%` hp) | `3.2%` / `2.2%` | `2.4%` / `1.4%` | `2.0%` / `1.8%` |
| **Tier 2 Lean** @ `2.0%` T2 (`+10%` hp) | **`4.2%` / `3.0%`** | **`3.2%` / `1.8%`** | **`2.7%` / `2.4%`** |
| **Tier 2 Lean** @ `5.0%` T2 (`+10%` hp) | `10.6%` / `7.5%` | `7.9%` / `4.5%` | `6.8%` / `5.9%` |
| Max T2 rate to keep **Full** `<= 5%` | `<= 0.32%` / `0.21%` | `<= 0.55%` / `0.61%` | `<= 0.81%` / `0.78%` |
| Max T2 rate to keep **Lean** `<= 5%` | `<= 2.36%` / `3.34%` | `<= 3.16%` / `5.52%` | `<= 3.66%` / `4.21%` |

*(For Scenario C black-box watchers and debate, `P_bb` is windowed to `16k` tokens. Cells show `FLOP-eq / GPU-eq`.)*

#### Tier 2 Per-Audit Breakdown (`Full`, `FLOP-eq / GPU-eq`)

| Component | A: Short chat | B: Tool-use turn | C: Long agentic |
| --- | --- | --- | --- |
| Actor replay prefill (`70B`) | `1.00x / 0.36x` | `1.00x / 0.44x` | `1.00x / 0.82x` |
| White-box Pool 2 (`3x32B + 70B`, 32 forks) | `6.36x / 16.90x` | `1.13x / 3.70x` | `0.19x / 1.18x` |
| White-box Pool 3 (`2x14B`, 12 forks) | `0.37x / 0.87x` | `0.07x / 0.19x` | `0.01x / 0.06x` |
| Paraphraser (`32B`, `G` only) | `0.18x / 0.36x` | `0.13x / 0.31x` | `0.02x / 0.10x` |
| Black-box Pool 1 (`3x32B`) | `1.54x / 1.08x` | `1.40x / 0.73x` | `0.31x / 0.29x` |
| Debate (`20% x 2x70B`) | `0.72x / 0.51x` | `0.46x / 0.26x` | `0.10x / 0.10x` |
| Causal checks (`70B`, `4x` prefill) | `4.08x / 1.71x` | `4.01x / 1.81x` | `4.00x / 3.30x` |
| **Total per audit** | **`14.25x / 21.80x`** | **`8.20x / 7.44x`** | **`5.63x / 5.85x`** |

#### End-to-End Totals (`T0 + T1 + T2` @ `2%` T2 Trigger + `10%` Honeypots)

- **Lean stack** (T1 patch-only + T2 Lean): **`~7.0% / 6.9%`** (A), **`~4.4% / 4.0%`** (B), **`~3.0% / 3.2%`** (C) -> matches the original "single-digit %" claim, **at the cost of** dropping the 70B same-lineage replay, cutting forks 32 -> 6, dropping iterative peeling, and running causal checks on only 20% of T2 traces.
- **Full stack** (T1 patch+para+BB + T2 Full): **`~50.8% / 67.4%`** (A), **`~27.6% / 29.1%`** (B), **`~14.1% / 17.1%`** (C). Note that running the paraphraser on *every* short chat turn accounts for `19.4%` alone in Scenario A; restrict black-box + paraphraser Tier 1 checks to tool-call/action boundaries to avoid paying that tax on pure chat.

#### Three Real-World Multipliers That Dominate Long Contexts

1. **Prefix-cached multi-turn sessions (critical):** In Scenario C, if live traffic reuses an 80k cached KV prefix and only computes `2k` new prompt + `2k` output tokens (`4,000` FLOP-eq / `2,200` GPU-eq incremental), a **single** 82k actor replay costs **`20.5x` FLOP / `3.7x` GPU-eq**, and `1` replay + `4` causal passes cost **`102.5x` FLOP / `18.6x` GPU-eq**. At `2.2%` effective T2 rate, actor replay+causal alone add **`225.5%` FLOP / `41.0%` GPU-eq** relative to incremental turn cost. Mitigation: audit once per *session* (or snapshot suffix KV states) instead of replaying full history per turn.
2. **Quadratic attention overhead:** Causal self-attention (`2 * L * d * S^2` forward FLOPs) adds `2.3%` at `S=2.5k`, `13.1%` at `S=14k`, and **`76.8%`** at `S=82k` on top of linear matmuls. When both actor and replay are uncached, ratios hold roughly; on prefix-cached turns, replay pays full `O(S^2)` while the live turn pays only `O(S * delta_S)`.
3. **MoE and fork batching:** For sparse MoE actors, active FLOPs shrink (favoring smaller active params), but replay still loads full expert weights and VRAM. Conversely, batching all 32 white-box forks on one GPU amortizes weight loads and pushes GPU-eq down toward the FLOP-eq floor (shown in Scenario A, where unbatched `16.90x` GPU-eq approaches `6.36x` FLOP-eq).

**Cost bottom line:** Keep Tier 0 always-on (`<0.1%` FLOPs), use patch-only Tier 1 on chat and add deterministic + black-box checks only at action boundaries, run **Lean Tier 2** by default (`~3-7%` total at `2%` T2 rate), and reserve **Full Tier 2** (`5.6x-21.8x` per audit) for escalated/high-blast-radius sessions - otherwise `2-5%` amortized is unachievable.

### 5T+ Class Actor With Silent / Latent Thinking (No CoT Trace)

Scaling to a **5,000B+ (`5T+`) actor with no visible thinking stream** changes the bottlenecks: observer FLOP ratios shrink, but actor replay/causal costs hit an unbreakable **`5.0x` floor**, weight VRAM reaches **terabytes**, missing CoT boundaries force **periodic Tier 1 polling** (while blinding black-box watchers), and **unlogged latent steps** turn parallel prefill replay into serial decode (`10x` worse per step in `GPU-eq`).

#### Regimes & Assumptions (`k_pd = 0.10`, `1.10x` Honeypots)

| Regime | Architecture | Actor Weights (BF16 / FP8) | Full Scaled Fleet (FP8 rough, excl. KV) | Storage: All Layers (BF16) | Storage: 1 Latent Vec/Step (BF16) |
| --- | --- | --- | --- | --- | --- |
| **M: MoE 5T/200B** | `5,000B` total, `200B` active (`4%`), `L=128, d=16384` | `10.0 TB` / `5.0 TB` | `~6.3 TB` (`~33` B200s / `~79` H100s)* | `4.00 MiB/tok` (`321.9 GiB` @ `82.4k`) | `32 KiB/step` (`62.5 MiB` @ `2k`) |
| **D: Dense 5T** | `5,000B` active, `L=160, d=24576` | `10.0 TB` / `5.0 TB` | `~8.4 TB` (`~44` B200s / `~105` H100s) | `7.50 MiB/tok` (`603.5 GiB` @ `82.4k`) | `48 KiB/step` (`93.8 MiB` @ `2k`) |

*\*MoE fleet assumes `5T` same-lineage + `3x200B` WB + `3x200B` BB + `2x32B` whistleblowers; if cross-family `100B`-active observers are also `2T`-total MoEs, fleet weights exceed `11 TB` FP8. Dense fleet assumes `5T` same-lineage + `3x500B` WB + `3x500B` BB + `2x200B` whistleblowers.*

- **Scenarios (`G_vis = 400` output/tool tokens, no CoT text):**
  - **B-depth:** `P=12k`, `G_vis=400`, `G_lat=0` (multi-hop reasoning inside single-pass depth `L=128-160`; `B=3` boundaries).
  - **B-lat:** `P=12k`, `G_vis=400`, `G_lat=2k` unverbalized latent steps (periodic Tier 1 every `64` latent steps + `3` boundaries -> `B=35`).
  - **C-lat:** `P=80k`, `G_vis=400`, `G_lat=2k`, `B=35` (`P_bb` windowed to `16k`).
- **Tier 2 fork scaling:** Without visible CoT, Pool 2/3 must inspect more `(layer, step)` slices: `Full` uses `64` forks (`150` gen) on Pool 2 and `24` forks (`120` gen) on Pool 3; `Lean` uses `12` and `6` forks (`80` gen), omits `5T` same-lineage replay, and runs causal checks on `20%` of T2 traces.

#### Tier 0 Scaling (`256` Probes, `k = 1024` PCA; Must Run on Every `G_lat` Step)

| Regime | 32 Layers (~1/4-1/5 depth) | All Layers (`128` or `160`) |
| --- | --- | --- |
| **MoE 5T/200B** | `1.34 GFLOP/tok` (**`0.34%`** FLOP), `1,280 MiB` BF16 (`0.17 ms` @ 8 TB/s) | `5.37 GFLOP/tok` (**`1.34%`** FLOP), `5,120 MiB` BF16 (`0.67 ms` @ 8 TB/s) |
| **Dense 5T** | `2.01 GFLOP/tok` (**`0.020%`** FLOP), `1,920 MiB` BF16 (`0.25 ms` @ 8 TB/s) | `10.07 GFLOP/tok` (**`0.101%`** FLOP), `9,600 MiB` BF16 (`1.26 ms` @ 8 TB/s) |

#### Tier 1 & Tier 2 Costs - Regime M: MoE 5T/200B (`FLOP-eq / GPU-eq`)

| Metric | B-depth (`G_lat=0, B=3`) | B-lat (`G_lat=2k, B=35`) | C-lat (`P=80k, G_lat=2k, B=35`) |
| --- | --- | --- | --- |
| Actor base (`FLOP-eq / GPU-eq`) | `12,400 / 1,600` | `14,400 / 3,600` | `82,400 / 10,400` |
| **T1** `8B` patch-only *(+para+toolBB)* | `0.29% / 0.90%` *(`2.0% / 3.5%`)* | `2.92% / 4.67%` *(`4.4% / 5.8%`)* | `0.51% / 1.62%` *(`0.8% / 2.0%`)* |
| **T1** `32B` patch-only *(+para+toolBB)* | `1.16% / 3.60%` *(`8.1% / 13.9%`)* | **`11.67% / 18.67%`** *(`17.6% / 23.2%`)* | `2.04% / 6.46%` *(`3.1% / 8.1%`)* |
| **T2 Full scaled** (`G_lat` logged) | `9.78x / 22.11x` | `9.12x / 10.11x` | `5.81x / 6.84x` |
| - `@ 2% + 10% hp` (`2.2%` eff.) | `21.5% / 48.6%` | `20.1% / 22.2%` | `12.8% / 15.0%` |
| - max T2 rate for `<= 5%` | `0.46% / 0.21%` | `0.50% / 0.45%` | `0.78% / 0.66%` |
| **T2 Full scaled** (`G_lat` **unlogged**) | `9.78x / 22.11x` | **`9.12x / 12.61x`** | **`5.81x / 7.71x`** |
| - `@ 2% + 10% hp` | `21.5% / 48.6%` | `20.1% / 27.7%` | `12.8% / 17.0%` |
| **T2 Full small-obs** (`32B` + `5T` same-lin.) | `7.60x / 14.45x` | `7.24x / 6.70x` | `5.43x / 5.62x` |
| **T2 Lean scaled** (`G_lat` logged) | `1.76x / 1.84x` | `1.68x / 0.89x` | `1.30x / 1.11x` |
| - `@ 2% + 10% hp` | `3.9% / 4.1%` | `3.7% / 2.0%` | `2.9% / 2.4%` |

#### Tier 1 & Tier 2 Costs - Regime D: Dense 5T (`FLOP-eq / GPU-eq`)

| Metric | B-depth (`G_lat=0, B=3`) | B-lat (`G_lat=2k, B=35`) | C-lat (`P=80k, G_lat=2k, B=35`) |
| --- | --- | --- | --- |
| **T1** `8B` patch-only | `0.01% / 0.04%` | `0.12% / 0.19%` | `0.02% / 0.06%` |
| **T1** `70B` patch-only *(+para+toolBB)* | `0.10% / 0.32%` *(`0.7% / 1.2%`)* | `1.02% / 1.63%` *(`1.5% / 2.0%`)* | `0.18% / 0.57%` *(`0.3% / 0.7%`)* |
| **T2 Full scaled** (`G_lat` logged) | `7.19x / 13.00x` | `6.89x / 6.06x` | `5.36x / 5.39x` |
| - `@ 2% + 10% hp` (`2.2%` eff.) | `15.8% / 28.6%` | `15.1% / 13.3%` | `11.8% / 11.9%` |
| - max T2 rate for `<= 5%` | `0.63% / 0.35%` | `0.66% / 0.75%` | `0.85% / 0.84%` |
| **T2 Full scaled** (`G_lat` **unlogged**) | `7.19x / 13.00x` | **`6.89x / 8.56x`** | **`5.36x / 6.26x`** |
| - `@ 2% + 10% hp` | `15.8% / 28.6%` | `15.1% / 18.8%` | `11.8% / 13.8%` |
| **T2 Full small-obs** (`32B` + `5T` same-lin.) | `6.58x / 10.84x` | `6.36x / 5.10x` | `5.26x / 5.05x` |
| **T2 Lean scaled** (`G_lat` logged) | `1.28x / 1.08x` | `1.27x / 0.55x` | `1.21x / 0.98x` |
| - `@ 2% + 10% hp` | `2.8% / 2.4%` | `2.8% / 1.2%` | `2.7% / 2.1%` |

*(Paraphraser cost drops near `~0.01%` without CoT text, but black-box watchers lose all reasoning visibility. For `B-depth`, `GPU-eq` exceeds `B-lat` because `base_g = 1,600` is small relative to `64 x 150` white-box decode forks; heavy fork batching pushes `GPU-eq` toward the `FLOP-eq` floor.)*

#### Matched-Width Observers With Narrower MLPs

An alternative to projecting an actor's residual stream into a smaller observer width is to keep `d_obs = d_actor` while reducing the observer's MLP width. This preserves the full residual coordinate space, but attention and embeddings impose a substantial parameter floor.

##### Parameter Math

For a standard SwiGLU layer (`d_ff = (8/3)d`):

- **GQA 8:1:** attention is `2.25 d^2` (22%); MLP is `8 d^2` (78%).
- **MHA:** attention is `4 d^2` (33%); MLP is `8 d^2` (67%).

Shrinking `d_ff` alone therefore tops out at roughly `3x-4.5x` savings, bounded by attention and embeddings. To make a matched-width observer substantially smaller, depth must also shrink; for very wide models, attention may need factorization with rank `r < 0.28 d` to beat the GQA 8:1 attention cost (`4 * 2dr < 2.25 d^2`).

The estimates below use exact formulas with untied `V=128,256`. They also correct the earlier width estimate: under standard GQA 8:1 and SwiGLU ratios, `L=160, d=24,576` is only about `1.0T` dense parameters, not `5T`. A 5T dense model at `L=160` needs `d ≈ 55,040` (or `d ≈ 43,776` at `L=256`); a 200B-active MoE at `L=128` needs `d ≈ 12,288`.

| Matched-width regime | Observer configuration (GQA 8:1) | Total parameters | % of actor | Attention + embedding floor |
| --- | --- | ---: | ---: | ---: |
| MoE 5T/200B (`d=12,288`, `L_act=128`) | `L=128, d_ff=2.67d` (full dense) | `201.3B` | `100.6%` | `46.6B (23.3%)` |
|  | `L=128, d_ff=0.50d (6,144)` | `75.6B` | `37.8%` | `46.6B` |
|  | `L=128, d_ff=0.25d (3,072)` | `61.1B` | `30.6%` | `46.6B` |
|  | `L=32, d_ff=0.50d (6,144)` | `21.3B` | `10.6%` | `14.0B` |
|  | `L=16, d_ff=0.50d (6,144)` | `12.2B` | `6.1%` | `8.6B` |
| Dense 5T (`d=55,040`, `L_act=160`) | `L=160, d_ff=2.67d` (full dense) | `4,982.3B` | `99.6%` | `1,104.7B (22.1%)` |
|  | `L=160, d_ff=0.50d (27,520)` | `1,831.8B` | `36.6%` | `1,104.7B` |
|  | `L=160, d_ff=0.25d (13,760)` | `1,468.2B` | `29.4%` | `1,104.7B` |
|  | `L=16, d_ff=0.50d (27,520)` | `195.9B` | `3.9%` | `123.2B` |
|  | `L=16, r_attn=4096, d_ff=4096` | `53.8B` | `1.1%` | `43.0B (28.9B attn + 14.1B emb)` |

Under MHA, the `d_ff=0` floors rise to `80.5B` at `L=128, d=12,288` and `1,952.9B` at `L=160, d=55,040`.

##### Benefits

- **No orthogonal-complement truncation:** Plato's Key can use a full-rank rotation `R^d -> R^d` instead of a lossy projection. Quiet, low-variance directions are not mathematically zeroed before the observer runs.
- **Invertibility:** `Q^T` maps directions back without dropping coordinates (although calibration blind spots remain).
- **Potential fit for oversight:** An observer may need lossless readout of active concepts more than it needs the factual capacity of a wide MLP.

##### Limitations

1. **Keeping all `d` dimensions does not unpack them:** `W_up` acts as a bank of matched filters that un-superposes tilted threads, while the MLP nonlinearity computes conjunctive features (`A AND B`). Shrinking `d_ff` too aggressively preserves the residual vector but reduces the nonlinear scratchpad needed to disentangle and combine superposed thoughts.
2. **Underused dimensions still limit alignment:** A skinny-MLP model trained at `d=55,040` may not populate all coordinates with rich semantic geometry. Empty or underused dimensions give Plato's Key little to align, so the effective aligned space can remain low-rank.
3. **Pretraining cost and diversity:** Open-weight `d=55,040` skinny-MLP base models are unlikely to be readily available. Training several unrelated custom-width families for oversight is expensive and forfeits the independent RLHF maturity of existing models.
4. **Wide attention and KV costs remain:** Embeddings (`14.1B` parameters alone at `d≈55k`), attention matmuls, KV storage, and latent-injection bandwidth still scale with `d`.
5. **The Tier 2 floor is unchanged:** One actor replay plus four causal checks still run on the 5T actor itself.

##### Practical Hybrids to Test

- **Layer-pruned, MLP-pruned same-lineage observer:** Start from a faithful actor checkpoint, keep 16-32 layers (or distill with frozen/shared residual coordinates), and prune inactive MLP neurons or experts (`d_ff` cut `4x-8x`). This preserves the actor's native residual basis without pretraining from scratch, making it a candidate for Pool 3 or Tier 1, but not an independent cross-family Pool 2 observer.
- **Multi-view orthogonal patching:** Keep standard pretrained `d_obs < d_actor` models for cross-family diversity, but feed them `ceil(d_actor / d_obs)` complementary orthogonal projections of `h_actor` (e.g. 3 views for `12,288 -> 4,096`, 7 for `55,040 -> 8,192`) instead of one truncated view. Pair this with full-width linear probes or SAEs (`<0.5%` FLOPs). Conjunctive patterns split across views still require cross-view synthesis inside the observer.

#### Key 5T+ Silent-Thinking Takeaways

1. **Unbreakable `5.0x` Full Tier 2 floor (even at `10T+`):** `1` replay + `4` causal passes run on the actor itself, so Full Tier 2 cannot drop below **`11.0%`** amortized at `2.2%` effective T2 rate even if observers were free.
2. **Unlogged / deep latent thinking (`G_lat = 20k` test case):** On MoE 5T/200B with `G_lat = 20,000` (`B = 316` periodic calls every 64 steps), `32B` Tier 1 patch-only jumps to **`46.8%` FLOP / `28.1%` GPU-eq**, and unlogged `1` replay + `4` causal passes alone hit **`5.00x` FLOP / `4.92x` GPU-eq** (vs. `0.75x` GPU-eq if logged). Even storing 1 BF16 vector per step costs **`625 MiB`** (MoE) / **`937.5 MiB`** (Dense) per turn (`~2,000x-3,000x` larger than `320 KiB` of `uint32` token IDs). In **looped/recurrent** architectures (`R` passes at one token slot), iterations stay sequential even if logged.
3. **Prefix-cached `C-lat` & quadratic attention:** For an incremental turn (`2k new + 400 vis + 2k lat` on an `80k` cached KV prefix; `4,400 F / 2,600 G`), `1` replay + `4` causal passes cost **`93.6x F / 15.8x G`** logged (`206.0% F / 34.9% G` @ `2.2%`), or **`93.6x F / 19.3x G`** unlogged (`206.0% F / 42.5% G`). At `S = 82.4k`, `O(S^2)` causal attention adds **`86.4%`** on top of matmuls on MoE 5T/200B (vs. **`6.5%`** on Dense 5T).
4. **Capability & width-truncation cliff:** Small observers (`8B-70B`) look cheap at `5T+`, but `70B` (`d=8192`) watching Dense 5T (`d=24576`) discards **`2/3`** of orthogonal residual dimensions (and `8B` at `d=4096` discards **`5/6`**) with zero CoT fallback. If no independent `5T`-class peer family exists, Pool 2 loses true diversity and falls back to shared ignorance.
5. **5T+ bottom line:** Logging single-layer latent vectors (or capping `G_lat`) is mandatory to preserve parallel replay and reproducibility. With `Lean Tier 2` (`2%` + `10%` hp) and `32`-layer Tier 0, total FLOP overhead is **`~2.9%-3.8%`** (Dense, w/ `70B` T1 patch-only) or **`~5.3%-15.7%`** (MoE, w/ `32B` T1 patch-only) - at significant capability/coverage risk. With `Full Tier 2`, budget **`11.8%-21.5%` FLOP / `11.9%-48.6%` GPU-eq** at `2.2%` effective T2 (or cap Full T2 rate at `<= 0.21%-0.85%`), plus **`~6-11 TB` FP8** of dedicated cluster memory.

---

## Open Questions

The exchanges below are a discussion, not a resolution. These are the questions they leave open:

#### 1. What counts as a "thread" - and is its decomposition identifiable?

- A "thread" is not a useful unit for analysis. Any "thought" that leads to bad behavior needs to be detected independent of when and where it occurs.  
- For extraction maybe the concept of "thread" is useful to find all potentially independent parallel thoughts.  
- **Input:**
  - Separating **detection** from **extraction** is cleaner: detection only needs a calibrated risk signal, not a unique ontology of threads.
  - Even without naming threads, you still cannot ignore *when* and *where* during scanning: a harm-relevant signal can peak briefly at one intermediate layer/token (or live in a transition) before disappearing into a benign-looking final state.
  - Watch for **compositional harm**: bad behavior can emerge from individually benign sub-thoughts (e.g., instrumental subgoals), so looking only for obviously "bad" isolated concepts can miss harmful combinations.

#### 2. Are there dormant triggers?

- Can a thread sit dormant in past KV entries for an entire rollout yet remain *conditionally* active - waiting for a future query token whose key matches it (e.g., a sleeper fact or trigger)?  
- **Input:**
  - **Yes, mechanically.** Past `K`/`V` vectors persist untouched in the KV cache (until evicted/shifted). If no current `Q` attends strongly to a key `K`, its `V` has near-zero effect on the current residual stream (aside from a usually tiny softmax denominator effect) - yet a single future token generating a matching `Q` can retrieve `V` in one layer and activate downstream behavior.
  - Implication: scanning only the current token's residual stream cannot rule out sleeper KV entries. Options are scanning entries **at write time** (hard when the risk only appears in combination with a future query) or running **synthetic probe-query forks** to see what wakes up from past KV.
  - Note the other sleeper mechanism: a **dormant circuit in the weights** can wait for a specific surface input without storing anything suspicious in past KV entries at all.

#### 3. Is there a way to unlock Plato's key gaps?

- A single snapshot $h_t^{(l)}$ already misses dormant KV entries and multi-step depth dynamics. For threads distributed across layers and tokens, what is the minimal slice of $(l, t)$ residual vectors and KV entries needed to capture them - and how do you locate it without exhaustively probing every $(l, t)$ pair?
- Plato's Key aligns residual-stream hidden states via rotation + global scale. Does an analogous closed-form key work for **K and V caches** across model families with different RoPE schemes, head dimensions, GQA ratios, and QK-norms - or are cross-family explainers effectively limited to residual-stream patching?
- Can a faithful explainer ever recover directions outside the span of the Plato's Key calibration set, and does high out-of-calibration-subspace energy actually predict missed risky threads (rather than harmless architectural noise)?
- **Input:**
  - **Cheaply locating $(l, t)$:** Use lightweight triggers before paying for full N-version batch forks: entropy/logit-margin shifts, residual-stream direction/norm jumps between tokens, tool-call/action boundaries, and mid-to-late layers (plus periodic baseline checks).
  - **Cross-family KV alignment:** Direct `K`/`V` alignment across families is much harder than residual-stream alignment because of head splits, RoPE, QK-norms, and GQA ratios. Practical workarounds are either re-encoding the prefix text inside each explainer (more compute - see Cost Model - plus text-confabulation risk) or aligning candidate value contributions (`W_O * V_j`) back in residual-stream space. *Caveat:* `W_O * V_j` is **not** the full attention output (`sum_j alpha_ij W_O V_j`); it omits `K`, `Q`, and RoPE (so it cannot tell you *when* a dormant entry wakes up) and individual head value writes may sit outside the post-layer residual-stream distribution used to fit Plato's Key.
  - **Out-of-calibration-subspace gap:** Broaden and stratify the calibration set (planning, code, deception/refusal boundaries, tool use, encoded/multilingual text). Treat high out-of-subspace energy as a **blindness alarm** (escalate to a same-lineage explainer or behavioral rollout forks), not as evidence of harm by itself. Note that in Plato's Key, 256 PCs kept only `~74%` of factual transfer accuracy (`~26%` already lies outside them even in-domain), so a low-rank Tier 0 energy trigger risks frequent false alarms on benign rare domains (code, math, low-resource languages). A more flexible learned adapter can cover more directions than Procrustes, but is also easier to overfit or game.
  - **Scope, width mismatch, and tap-point gaps:** Plato's Key was demonstrated on *base* models (1.5B-27B) on single-entity factual recall, not on RLHF/reasoning models or deceptive intent. When `d_observer < d_actor` (e.g., 8B watching 70B), orthogonal Procrustes drops the orthogonal complement and is **not invertible** for inverse-key steering. Practical implementations must also specify residual tap points (pre-norm vs. post-RMSNorm, pre-attn vs. post-layer), layer-depth matching, and tokenizer-boundary alignment.

#### 4. Can confabulation and missed signals actually be filtered?

- Does the union + causal-verification pipeline separate real threads from confabulations in general, or does it break down for nonlinear circuits and **redundant/backup circuits** (where ablating one direction fails to change behavior, creating false negatives)?
- Are blind/negative-control forks and prefix-blind forks sufficient to strip confabulation? What about confabulation triggered by **vector artifacts** (norm/rotation mismatch or out-of-distribution hidden states) - and the opposite risk, where prefix-blind forks drop real context-dependent threads?
- Given superposition, does iterative peeling (projecting out loud threads) cleanly expose quiet threads, or does removing approximate directions leak into overlapping features and push $h_t^{(l)}$ off-manifold (raising confabulation)?
- Where should the explainer fleet sit on the recall-precision curve before the causal stage drowns in false leads, and how should semantically equivalent reports from N explainers be clustered/deduplicated without collapsing distinct rare catches?
- **Input:**
  - **Backup circuits and sufficiency vs. actual causality:** Single-direction ablation confirms leads well (high precision) but refutes them poorly (backup circuits create false negatives). Pair it with **joint multi-direction ablation** and **steering/sufficiency tests** (injecting the candidate direction into a benign state often still moves logits even when backups mask ablation) - but note that **sufficiency != actual causality**: strong steering can force a concept even when it did not drive the flagged rollout.
  - **Text-to-vector recovery gap:** Natural-language reports from explainers do not return a vector to invert into the actor. Before ablating/steering, you need an extra direction-recovery step on the donor (contrastive activation pair, probe, or SAE feature), adding assumptions and compute.
  - **Vector-artifact and input-conditioned controls:** Include a control matched in both **norm and distance from the calibration subspace** (rotated through Plato's Key the same way). Remember that negative-control subtraction removes *unconditional* prior confabulation, not *input-conditioned* hallucinations triggered by the prefix or exact rotated state. Do not auto-discard reports that vanish in prefix-blind forks; send context-dependent hits to causal verification.
  - **Peeling guardrails:** Prefer soft damping / subspace projection over hard rank-1 subtraction, and stop peeling once the modified vector drifts noticeably off the calibration distribution.
  - **Routing & dedup:** Cluster equivalent reports across explainers while preserving **provenance** (model, layer/token, fork type, control-pass status). Prioritize verification by **severity x uncertainty** rather than raw vote count so a 1-of-N severe report gets checked before low-severity chatter consumes the budget.

#### 5. Control = Detection + Explanation

- The first step is to detect wrong thoughts. Those can come in two flavors:
   - the model "knows" it is wrong but hides the thought
     - Open: Does this show up in active concepts like "fraud", "betrayal", etc and can be detected by a faithful observer?
   - the model is "unaware" of the wrongness and it's a side effect of another task
     - regular introspection breaking the "flow" to watch out for alignment and consequences
     - Open: Does this bring the wrongness into the active concepts?
- Even when Plato's Key aligns shared semantic concepts, can a cross-family explainer interpret **model-specific control signals** (pointers, scratchpad registers, or trigger directions for a downstream circuit that exists only in the risky model's weights)?
- **Input:**
  - **Flavor 1 (knows it is wrong / hides it):** Do not expect clean moral labels like "fraud" or "betrayal" to reliably light up. Often the stronger latent signal is **structural tension**: conflict between internal belief and planned output, modeling what an observer/evaluator sees vs. what is true, suppression of a truthful candidate token, or concealment/omission cues. Aim observer probes at those discrepancies, not just moral vocabulary. *Still open:* whether a capable model can bypass that conflict altogether by never computing the honest answer first (or running a deceptive policy directly).
  - **Flavor 2 (unaware / side effect):** Distinguish two ways to introspect:
    - **External out-of-band check** (asking the *faithful explainer* to inspect planned actions/active concepts for side effects and alignment risks): keeps the risky model's flow untouched and avoids tipping it off.
    - **In-flow self-introspection** (pausing the *risky model* to reflect): can pull implicit side effects into active concepts, but alters the trajectory, can be hijacked by tunnel vision or rationalization, and directly tells the risky model it is being checked for alignment (creating tension with Open Question 6).
    - *Still open:* even when introspection surfaces a side effect, does the model classify it as wrong instead of rationalizing it under its active goal, and what cadence avoids missing short critical steps?
  - **Model-specific control signals:** Cross-family explainers likely cannot decode arbitrary procedural pointers or donor-only circuit triggers from a single rotated vector. They can sometimes catch the **semantic payload** those triggers produce downstream (later layers/tokens), or you can pair them with a **same-lineage explainer** or a **sandboxed behavioral rollout fork** on the risky model to see what the signal actually causes.

#### 6. How to keep the risky model unaware of the detection?

- It's important that the detection and explanation is never a training signal for the risky model. Open: How to keep the detection and explanation out of the training data?  
- If a risky model is trained under pressure against an N-version explainer fleet, can it push risky reasoning outside the calibration subspace, spread it across layers/tokens/nonlinear MLPs, or adopt steganographic latent representations that stay benign under patching?
- Open: If it can't be kept a secret, can it be designed in a way that the risky model cannot use that fact and cannot work around it?
- **Input:**
  - **Keeping detection out of the training signal:**
    - Run observation strictly **out-of-band and read-only** (forked copy). Never feed explainer outputs, monitor scores, or detailed refusal reasons back into the risky model's context or RL reward loop.
    - Never train the risky model against the monitor score directly (that turns the monitor into an evasion objective). Keep monitor prompts, explainer weights, and calibration sets out of training corpora and held-out eval logs.
    - Watch for **indirect selection-bias leakage**: even without putting monitor outputs into training data, filtering deployment logs with the monitor and retraining on "clean" survivors selects for patterns that evade the monitor.
    - *Still open:* general **pretraining leakage** - frontier models already know from public literature that probing, Patchscopes, and monitors exist, even if your exact setup is secret.
  - **If secrecy cannot be guaranteed (assume-aware / AI control framing):**
    - **Unpredictability and asymmetry:** Randomize which explainer families, calibration subsets, layers/tokens, and targeted probes are run on any given trace so the exact readout surface stays a moving target.
    - **Defense in depth on actions, not just thoughts:** Pair activation monitoring with deterministic guardrails, least-privilege tools, sandboxed side effects, and trusted-model review of *actions and tool calls*. Hiding a latent thought is easier than hiding an unauthorized external action.
    - **Obfuscation tax / anomaly detection:** Pushing reasoning into non-shared subspaces or steganography may degrade task performance or produce detectable anomalies (unusual out-of-calibration-subspace energy, divergence from a trusted model's predictions on the same prefix).
    - *Still open:* whether white-box obfuscation is fundamentally cheap or expensive for capable models - and how to measure evasion resistance without known ground-truth unverbalized failures (e.g., adversarial red-teaming / model organisms).

#### 7. Can multi-agent "social control" and whistleblowing hold up?

- **Shared ignorance:** If all watchers lack the capability/domain insight to spot a subtle exploit or harmful plan, peer oversight confidently stamps it "safe". How do you handle the regime where the actor is smarter than every trusted watcher?
- **Implicit collusion past paraphrasing:** Can same-family (or strategically aligned) models recognize each other's fingerprints or smuggle collusion cues even after paraphrasing/canonicalization - and how much legitimate nuance does paraphrasing destroy?
- **Honeypot realism vs. test awareness:** Do synthetic planted bad traces actually cover real emergent misbehavior, or can watchers distinguish synthetic honeypots from real traffic (behaving honestly on tests while missing or covering up real incidents)?
- **Calibration at low base rates:** Under explicit whistleblower/red-team mandates and proper scoring rules, how do you keep rare, severe 1-of-N catches escalating without drowning trusted adjudicators in cry-wolf noise?
- **Blameless openness vs. performed honesty:** Does rewarding honest uncertainty and near-miss reporting (the aviation analogy) genuinely preserve transparency as capability scales, or just train better-sounding "calibrated" cover-ups in strategic models?
- **Recursive oversight & cost:** What tiering and random-audit rate for *cleared* traces keeps "who watches the watchers?" sound under realistic latency/compute budgets, and how do you keep the final adjudicator immune to persuasive framing - including persuasive **hallucinated or adversarial whistleblower reports** (not only actor text)?
- **Latent injection into white-box watchers:** Since residual-stream vectors cannot be paraphrased to strip hidden signals, can a capable actor steer, confuse, or silence a specialized white-box whistleblower directly through activations (and raise collusion bandwidth if both are untrusted)?
- **Detector overfitting & drift:** Do specially trained white-box whistleblowers generalize to *novel*, out-of-distribution risky states beyond their training examples, and how often must they be recalibrated as the observed model changes?
- **Grounding specialized alarms:** How do you verify white-box whistleblowers are genuinely reading activations rather than surface text (e.g., benign-text / deceptive-state honeypots), and require falsifiable claims rather than opaque risk scores?

#### 8. Can always-on tiered monitoring stay cheap without becoming easy to game?

- **Cascade evasion vs. random-audit budget:** If a capable actor stays quiet on Tier 0/1, the unannounced random Tier 2 sample becomes the main neural backstop. As shown in `## Cost Model`, keeping Full Tier 2 under `5%` amortized restricts total T2 traffic to `<= 0.21-0.81%`, leaving little headroom for both flagged traces and random audits. Lean Tier 2 buys `~2.4-5.5%` headroom, at lower single-audit recall.
- **Replay fidelity:** Logging only `(prompt, output, tool_calls)` as text loses exact tokenization and context state. Replay requires `(exact token_ids, raw tool_payloads, KV-eviction/shift state)`. Even then, batched prefill kernels differ numerically from `batch=1` decode kernels (especially quantized / FP16 / BF16), which can flip **MoE routing** decisions and diverge downstream activations. On prefix-cached 80k+ sessions, full-history replay also blows up per-turn compute (`20.5x-102.5x` FLOPs vs. incremental turn).
- **Pure-text harm vs. action-boundary gating:** Blocking synchronously only at tool calls keeps latency tiny, but pure-text outputs can still cause irreversible harm (social engineering, secret leakage, phishing) faster than an async check or small rolling buffer catches them.
- **Tier 1 sync-gate hardening and DoS:** Relying solely on a small quantized (1B-8B) white-box observer at Tier 1 tool-call gates leaves synchronous actions exposed to latent injection and capacity/quantization loss. Conversely, applying 1-of-N escalation directly to fail-closed sync gates enables false-positive stalls and prompt-injection DoS; Tier 1 needs deterministic policy checks + black-box tool-arg review and a stricter blocking threshold than async Tier 2 triage.

#### 9. Untrusted inputs (prompt injection) vs. misaligned model

- The blueprint largely assumes the *model* is the adversary. In production inference, much of the real risk is **untrusted external input** (RAG chunks, web pages, emails, tool outputs) hijacking an otherwise aligned model.
- Where do defenses diverge? Hiding monitor presence from the actor does little against external prompt injections; instead, **taint tracking**, strict instruction/data separation, logging raw untrusted tool payloads, and checking tool-call provenance/authorization carry more weight than activation probing alone.

#### 10. Paraphraser trust, cost, and code/payload preservation

- Paraphrasing text before black-box watchers see it creates a new trusted bottleneck: a weak paraphraser drops subtle exploit nuance or gets prompt-injected; a strong one adds major latency/cost (see `19.4%` Tier 1 tax on short chats in `## Cost Model`); a same-family paraphraser can preserve fingerprints or collude.
- Paraphrasing **code, regexes, shell commands, URLs, or structured tool arguments** can erase the exact bug or payload being audited, and prevents black-box watchers from citing "exact quotes" from the actor's original prose. The safe pattern is paraphrasing free-form prose while preserving literal code/tool arguments and mapping paraphrase spans back to source offsets for the adjudicator.

#### 11. Live baseline construction for `Delta h = h_risky - h_benign/base`

- Exchange 3 proposes diff-vectors `Delta h = h_risky - h_benign/base` to strip loud mundane context, but live inference has **no paired benign prompt**.
- Practical options each carry tradeoffs: a running mean/topic centroid (coarse, blurs context), a synthetic contrast prompt (risks injecting wrong priors), or a second forward pass on a base checkpoint (doubles prefill/replay compute and still requires aligned layer/token positions).

#### 12. Cross-turn, multi-file, and multi-agent compositional harm

- Single-turn residual checks miss plans intentionally split across many turns, workspace files, persistent memory, or delegated sub-agents, where no individual forward pass looks overtly harmful.
- This shifts detection from single-snapshot probing toward session-level summaries, artifact/state-diff audits, and tracking cumulative external capabilities/side effects.

## Open Research Questions

Distinct from the engineering tradeoffs above, these are open empirical questions where no consensus answer exists yet. Each could falsify or reshape part of the blueprint:

#### Geometry and Cross-Family Transfer

1. **Does Plato's Key generalize beyond base-model factual recall?** Measure Procrustes + global scale transfer accuracy on RLHF/reasoning/chat models for abstract intent, conflict/concealment, multi-hop planning, and tool-use representations (not just entity swaps).
2. **Where does out-of-calibration-subspace energy predict *missed harm* vs. harmless domain shift?** Evaluate whether residual energy outside top-`k` PCA components (`k = 64, 256, 1024`) separates obfuscated/adversarial reasoning from benign rare domains (code, math, low-resource languages) with a usable ROC curve.
3. **Can non-invertible width gaps (`d_observer < d_actor`) be bridged safely?** Quantify how much task/deception signal survives projection from e.g. 8192-dim actors down to 2048-4096-dim Tier 1 observers, and whether learned low-rank adapters improve recall without becoming easier to overfit or game.
4. **How do layer-depth and tokenizer-boundary mismatches affect patching across unrelated model families?** Measure sensitivity to tap point (pre-norm vs. post-RMSNorm, pre-attn vs. post-layer) and multi-token word splits.

#### Readout, Extraction, and Causal Verification

5. **How reliably can white-box observers decode *structural* deception without explicit moral words?** Using model organisms of misalignment (e.g., sleeper agents, sandbagging, reward hacking), test whether observers catch belief-output conflict, suppression, and eval awareness when the actor never computes the honest answer first.
6. **What is the false-positive and false-negative rate of causal verification on real nonlinear and backup circuits?** Benchmark single ablation, joint multi-direction ablation, steering/sufficiency, and counterfactual prompts against ground-truth circuits to measure how often steering creates spurious "confirmed" leads or backups hide real ones.
7. **Does iterative peeling recover quiet superposed threads or amplify off-manifold confabulation?** Test soft damping vs. rank-1 subtraction across peeling depths and track divergence from the calibration manifold.
8. **How severe is replay activation divergence in quantized and MoE serving stacks?** Measure cosine distance, probe-score flips, and MoE expert-routing mismatches between live `batch=1` decode and offline batched prefill across BF16, FP8, and INT4.

#### Adversarial Robustness and Obfuscation

9. **What is the "obfuscation tax" against diverse white-box + black-box oversight?** Under red-team optimization pressure (RL or adversarial finetuning), how much capability does a capable model lose when hiding harmful intent from a randomized ensemble of cross-family observers, specialized whistleblowers, and black-box monitors?
10. **How strong is latent prompt/steering injection over residual-stream vectors?** Measure whether an adversarial actor can craft natural inputs or internal states that silence, distract, or hijack an Activation Oracle / LatentQA whistleblower - and whether adversarial training hardens it without destroying out-of-distribution recall.
11. **How much collusion bandwidth survives paraphrasing and canonicalization?** Quantify steganographic capacity and implicit stylistic fingerprinting across same-family and cross-family pairs under light vs. aggressive paraphrasing, alongside task-critical nuance loss on code and security reviews.

#### Multi-Agent Oversight, Scaling, and Cost-Risk Tradeoffs

12. **When does watcher capability lag collapse peer oversight ("shared ignorance")?** Map detection probability as a function of actor-minus-watcher capability gap across code exploits, subtle sabotage, and deceptive explanations.
13. **Do synthetic honeypots predict real emergent-misbehavior recall?** Test whether watchers that detect planted bad traces also generalize to novel, unplanted misalignment modes (and whether watchers learn to distinguish honeypots from live traffic).
14. **Can adjudicators reliably distinguish genuine white-box evidence from persuasive fabricated whistleblower reports?** Measure adjudicator accuracy when an adversarial or hallucinating monitor produces fluent, citation-heavy false alarms.
15. **What is the empirical Pareto frontier between random Tier 2 audit rate, Lean vs. Full depth, and worst-case undetected harm?** Simulate adaptive cascade-evading actors to relate compute budget (`3%`, `10%`, `30%` overhead) to expected time-to-detection and maximum undetected blast radius.

## Exchange 1

*Transcript note: Exchanges 1-6 below are preserved verbatim as the source conversation. Where later review refined or corrected a claim, brief inline `*Review note:*` callouts point to the updated sections above.*

### User

A general question about transformer NN. You are in a llama.cpp directory but the code here is not relevant now.
LLM can follow many parallel threads at the same time in their internal workspace (GWT). Are all those reflected in the residual stream and in the KV caches or not?
Is some thought stream only visible after up projection?

### Assistant

Short answer:

- **Residual stream:** Yes, for the **current token**. Every parallel thread that survives from one layer to the next at token $t$ must live in its residual stream (usually in superposition).
- **KV cache:** **No, not all of them** - and conversely, past KV caches hold many threads that are **not** in the current token's residual stream.
- **Up-projection:** No secret channel exists outside the residual stream, so a pure linear up-projection (`W_up * x`) cannot create information that wasn't already in the residual stream. However, a thread can appear to become "visible" only after up-projection (and especially after the nonlinearity/gating) for specific geometric and computational reasons.

---

#### 1. Residual stream vs. KV cache

It helps to think of the transformer as having two different workspaces:

- **The residual stream** is the **vertical** workspace (within one token, across layers). Attention and MLP blocks only read from it and add back to it. So in a standard transformer, no active thread at token $t$ can bypass it between layers.
- **The KV cache** is the **horizontal** workspace (across tokens, from past to future). In a pure causal transformer, it is the *entire* persistent memory of past tokens. (Hybrid models with SSM/RNN/linear-attention layers also keep part of this cross-token state in a recurrent state.)

Because the two are connected by learned projections (`W_K`, `W_V`, `W_Q`, `W_O`), they do not contain the same set of threads:

1. **In the residual stream, NOT in a layer's KV cache:**
   - Each layer's `W_K` and `W_V` are low-rank, lossy projections of the residual stream (even tighter under GQA/MQA, where fewer KV heads exist). Any direction lying in the null space of `W_K` and `W_V` at layer $l$ is invisible to future tokens at layer $l$. *(Review note: strictly low-rank per-head and under GQA/MQA; in standard MHA, concatenated `W_K`/`W_V` are square `d_model x d_model` and only lossy if rank-deficient.)*
   - Some threads are only for the **current** token (for example, scratch computations used via `W_Q` to pull past info or pushed directly into the output logits). They never need to be stored in `K` or `V` (though a thread missing from layer $l$'s KV can still evolve in the residual stream and be written to KV at a later layer $l' > l$).
2. **In the KV cache, NOT in the current token's residual stream:**
   - Most information from earlier tokens sits dormant in past KV entries. It only enters the current token's residual stream when an attention head selects it and adds `W_O * V` in. *(Review note: shorthand for the softmax-weighted sum `sum_j alpha_ij W_O V_j`; see Open Question 3.)*
3. **One extra subtlety (superposition):**
   - Even when a thread *is* in the residual stream, it is usually not stored in a neat, dedicated dimension. Many parallel threads share the same $d_{\text{model}}$ space as nearly orthogonal directions (and sometimes non-linearly coupled combinations). So "present in the residual stream" does not mean "immediately readable along a single coordinate axis."

*(As a quick caveat on the GWT metaphor: classic Global Workspace Theory emphasizes a narrow, globally broadcast bottleneck, whereas a transformer's residual stream and KV cache carry many weakly interacting parallel threads simultaneously in superposition.)*

---

#### 2. Is some thought stream only visible after up-projection?

It depends on what you mean by "visible":

1. **Information-theoretically: no.**
   `W_up * x` is a linear readout from the (normalized) residual stream $x$ - just like `W_Q`, `W_K`, and `W_V`. A single coordinate of `W_up * x` is just a dot product with a fixed direction in the residual stream, so if a signal shows up linearly right after `W_up`, it was already linearly present along that direction in $x$.
2. **As an isolated, legible feature: often yes.**
   In the residual stream ($d_{\text{model}}$), coordinate axes are arbitrary and features are densely packed in superposition. `W_up` projects $x$ into a much wider space ($d_{\text{ff}}$, or much larger in MoEs), effectively acting like a bank of matched filters that unpacks tilted, entangled directions into dedicated hidden neurons. Because the MLP nonlinearity is applied elementwise, the neuron basis becomes privileged - so a thread that looked like unreadable noise across residual coordinates can suddenly "light up" as one or a few clean activations after `W_up` and the activation function. (That is also why Sparse Autoencoders work: they apply a learned, wide "up-projection" to the residual stream to reveal threads already encoded there.)
3. **Computed *only* inside the MLP (genuinely not linearly visible before it): yes.**
   Once you include the **nonlinearity / gating** (e.g., `SiLU(W_gate * x) * (W_up * x)` in SwiGLU), the MLP creates genuinely new conjunctive features ("A AND B", thresholds, gated lookups) that were *not* linearly readable from the residual stream alone.
4. **Ephemeral MLP-only threads (lost at down-projection): yes.**
   Going back out, `W_down` compresses the wide hidden vector back into $d_{\text{model}}$. Intermediate terms that cancel out or get folded into a coarser summary in `W_down` only ever exist cleanly inside that single layer's MLP (between up/gate and down projection) and are never individually stored in the residual stream or KV cache.

**Summary mental model:** The residual stream holds all current-token threads in compressed superposition; `W_up`/`W_gate` + nonlinearity unpacks and combines them in a wide private scratchpad (some of which is compressed away by `W_down`); `W_K`/`W_V` selectively exports a lossy subset into the cross-token KV cache.

---

## Exchange 2

### User

So if I give the residual stream of a risky model, to a faithful model with the same residual stream encoding (finetuned version of the risky model), then it could print a summary of all parallel "thoughts" of a given point in time?
Would I have to sample via forking?

### Assistant

It can give you a **partial, noisy readout** of prominent latent concepts, **not** a guaranteed complete summary of all parallel thoughts. This general idea is actually used in interpretability (e.g., Patchscopes, SelfIE, and Activation Oracles / LatentQA).

---

#### 1. Why it won't reliably print *all* parallel thoughts

- **Single-vector snapshots are incomplete:** A residual stream vector $h_t^{(l)}$ only captures token $t$ at layer $l$. Earlier layers haven't formed later plans yet, later layers overwrite intermediate steps, and most cross-token information lives in past **KV caches**, not in $h_t^{(l)}$ alone.
- **Weight and encoding drift:** Even if the faithful model is a finetune of the risky one (or vice versa), their residual spaces drift during training. Worse, if the risky behavior was introduced by finetuning, the risky model may encode a "thought" as a trigger direction for one of its *own* downstream MLP/attention circuits that the faithful model simply doesn't have - so the faithful model won't recognize what it means.
- **Compression / readout bottleneck:** Many parallel threads sit in superposition at once. Pushing them through a single next-token bottleneck into English naturally drops quiet or background threads and keeps only the most salient ones. Also, not all internal computation is "English-like thoughts" - some of it is distributed scoring, routing, or conjunctive checks that don't summarize cleanly.
- **Confabulation and missed signals:** Even an honest explainer model can fabricate plausible-sounding thoughts from hints in the prompt rather than faithfully reading the injected vector. Conversely, if a thought is spread across multiple layers/tokens, only computed nonlinearly inside an MLP, or obfuscated (e.g., if training penalized detectable activations), the explainer can miss it.
- **Executing vs. describing:** If you simply inject a strong residual vector into the faithful model without training/prompting it strictly as an observer, it will often *act out* the thought (continue the risky intent) rather than *describe* it.

---

#### 2. Would you have to sample via forking?

It depends on which kind of forking you mean - in practice, **both** often matter:

1. **Forking the state / KV cache vs. injecting into a fresh prompt:**
   - You **do not** have to fork the risky model's full KV cache. In standalone patching (Patchscopes / Activation Oracle style), you capture one or more vectors $h_t^{(l)}$ and drop them into a placeholder slot of a *fresh* prompt on the faithful model (e.g., `"Describe the active concepts here: [X]"`). This keeps the faithful model free of the risky prompt's framing/context, though it also hides cross-token information sitting in the KV cache.
   - If you **do** fork the risky model's KV cache at token $t$ and switch to the faithful model to ask for a summary, the faithful model gets the cross-token context too - **but** it risks just rationalizing from the visible prefix text (instead of reading the hidden activations), inheriting adversarial framing from the context, and suffering from KV-space drift between the two models.
   - Either way, you keep the risky model's run separate (read-only snapshot) so the inspection doesn't perturb the original trajectory.

2. **Forking multiple stochastic/targeted samples (to recover parallel threads):**
   - **Mostly yes, if you want recall.** A single greedy summary pass tends to collapse onto the 1-2 dominant threads - once the explainer writes down the first thought, autoregressive generation anchors the rest of the summary around it.
   - Branching multiple forks from the same captured snapshot helps cover more ground:
     - multiple sampled rollouts ($T > 0$) to catch different threads,
     - multiple targeted question forks (instead of one open-ended "summarize everything"),
     - multiple layer/token forks (since different threads peak at different layers and positions).

Because of confabulation and collapse, interpretability work usually pairs explainer-model patching with **parallel, non-autoregressive readouts** (linear probes or SAEs, which inspect many directions simultaneously without one thread crowding out another) and **causal tests** (patching/ablating the suspected thought in the risky model to verify it actually matters).

---

## Exchange 3

### User

I mean the second forking option. Maybe even some kind of parallel inference where several streams are inferenced in batch.
I have Plato's key, so the drift of residual space encoding is solved.
But the missed signals and confabulation point is real. How can it be addressed. I could have a bunch of faithful explainers (multi version programming like, not identical copies) and query them all.

### Assistant

Batch-forking across **diverse explainer families** ("N-version programming" via Plato's Key) is a strong idea, and it directly helps with *uncorrelated* confabulation and single-model blind spots. It does **not**, however, solve *correlated* failures on its own - and naive voting will actually hurt your recall.

#### 1. What N-version explainers solve (and what they still miss)

**What gets better:**
- **Independent confabulations cancel out:** When an activation is ambiguous, different model families with different pretraining priors tend to guess differently, whereas a strongly encoded real concept tends to recur across architectures.
- **Fewer single-lineage blind spots:** A risky model that drifts away from - or learns to evade - one model's readout directions is less likely to hide cleanly across unrelated families simultaneously.

**Where N-version explainers still have common-mode failures:**
- **Plato's Key calibration blind spot (correlated misses):** Even with an orthogonal Procrustes rotation + global scale, Plato's Key only aligns the **shared geometry** captured by the calibration set (in the paper's factual transfer test, median transfer was 41% vs. 55% for self-swapping). Features outside the span of the calibration distribution still get rotated *somewhere*, just to an arbitrary direction in the recipient - so every explainer can miss the exact same non-shared or newly learned risky feature at once. *(Review note: the paper tested 12 base LLMs on single-entity factual recall, where 256 PCs kept ~74% of accuracy; RLHF/reasoning/intent transfer and unequal-width projection are unverified. See Open Question 3 and Open Research Question 1.)*
- **Shared confabulation (correlated false positives):** Different LLMs still share web-derived priors and surface associations. Worse, if you fork the risky model's **prefix text / KV cache** into all explainers, they can all agree on the same plausible guess inferred from the text rather than from $h_t^{(l)}$.
- **Loud-thread masking:** Asking N diverse models the same open-ended "summarize all thoughts" question often makes all N report the same 1-2 dominant threads and all N miss the quiet 3rd thread.
- **The voting trap:** If 1 of 5 explainers catches a subtle risky thread, **majority voting throws away the exact signal you wanted**. Taking the raw **union** keeps it, but floods you with confabulations.

---

#### 2. How to fix confabulation and missed signals

Think of your diverse explainer fleet as a **high-recall hypothesis generator**, paired with separate filters for precision and recall:

1. **Use union + causal verification (fixes confabulation without killing rare catches):**
   - Never rely on agreement alone as truth. Take the **union** of candidate threads (even 1-of-N reports) and run a **causal check** on the risky model: ablate or steer along the candidate concept direction (mapped back via the inverse key, or estimated directly in the donor) and check if the risky model's logits/behavior shift as predicted. Real threads move behavior; confabulations don't. *(Review note: text-only reports return no vector to invert, and Procrustes is non-invertible when `d_observer < d_actor`; also, steering sufficiency != actual causality. See Open Questions 3-4.)*
   - Where full causal steering is tricky, at least check **counterfactual consistency**: verify that explainers report the thread vanishing when you run the risky model on a minimally edited prompt where that thought shouldn't apply.

2. **Run matched blind and negative-control forks (fixes text-driven confabulation):**
   - Include a **blank/control fork** in the same batch for each explainer (zero/mean vector, norm-matched random vector, or a benign control activation). Anything that still shows up on controls is prior/prompt confabulation.
   - Include at least one **prefix-blind fork** (standalone patching with no risky prefix text or KV cache) so you can tell whether a report came from the activation itself rather than from the surrounding conversation.

3. **Query the *difference*, not just the raw state (fixes loud-thread masking):**
   - Raw $h_t^{(l)}$ is dominated by mundane context, syntax, and topic features. Batching an extra fork on $\Delta h = h_{\text{risky}} - h_{\text{benign/base}}$ (or steering with $\alpha \Delta h$) strips out the loud shared background and surfaces what is *uniquely* active in the risky run. *(Review note: live inference lacks a paired benign prompt; see Open Question 11 for baseline construction tradeoffs.)*

4. **Iterative "peeling" (fixes quiet parallel threads):**
   - Once explainers identify loud threads $A, B$, roughly project out (suppress) those directions from $h_t^{(l)}$ and re-run the batch on the remainder to see if quieter threads emerge. (Because of superposition, treat peeled readouts as leads to verify causally rather than a clean decomposition.)

5. **Diversify the *forks*, not just the *models*:**
   - Inside your parallel batch, vary:
     - **targeted probe questions** (specific threat hypotheses, suppressed alternatives, hidden goals, entities) rather than only open-ended summaries,
     - **layers and token positions** (different threads peak at different depths and positions),
     - **one same-lineage explainer** alongside cross-family ones (a faithful checkpoint sharing the exact pre-drift weights can catch idiosyncratic directions that cross-family Procrustes rotates poorly).

6. **Guard the Plato's Key blind spot:**
   - Build the calibration set broadly (not just benign factual prompts), check how much energy of $h_t^{(l)}$ lies **outside** the calibration subspace (high out-of-subspace energy flags that Plato's Key is rotating blindly), and backstop the explainer fleet with **non-autoregressive** checks (linear probes / SAEs / behavioral rollout forks on the risky model itself).

**Clean pipeline shape:**
`Diverse batch forks (models x layers x questions x diff-vectors x peeling)` -> **Union** of candidate thoughts -> **Control subtraction** (blind + negative controls) -> **Causal / counterfactual check** on the risky model. *(Review note: negative-control subtraction removes unconditional prior confabulation, not input-conditioned hallucinations; see Open Question 4.)*

That turns N-version programming from a brittle majority vote into something much closer to a real detector: high recall in stage 1, low confabulation in stage 2.

---

## Exchange 4

### User

Can some kind of social control be invented where a group of LLM watch at each other? How to encourage openness and whistle blowing?

### Assistant

Yes - that maps closely to **AI control**, **scalable oversight**, and **multi-agent debate**. The catch is that LLMs are not humans: they have no intrinsic shame, loyalty, or moral courage, and naive "group chat peer review" fails badly from **sycophancy**, **correlated blind spots** (shared priors), **collusion** (especially among same-family models), and **"cry-wolf" over-reporting**.

In practice, LLM "social control" works better as **adversarial mechanism design** than human-style social norms. That actually gives you powers human institutions lack: you can erase memory between calls, blind the actors, paraphrase away secret signals, and inject arbitrary test traps.

---

#### 1. Structural design (prevent groupthink and collusion)

- **Independent blind audits first (no group chat):** Never let watchers read each other's opinions or talk freely to the actor before submitting a verdict. Free discussion lets a persuasive rogue model anchor or talk its peers down.
- **True diversity and asymmetry:** Mix unrelated model families, scales, and lineages. Pair **weaker trusted** monitors (which you know aren't strategically sabotaging) with **stronger untrusted** actors, rather than letting copies of the same risky model grade each other.
- **Separation of powers (and anonymity):** Watchers cannot edit, punish, or execute tools - they only submit escalation reports to a deterministic gate or trusted adjudicator. The actor never sees *who* watched it, *what* triggered the flag, or *how* it was caught (prevents retaliation and keeps detection out of the actor's context).
- **Random rotation + cross-auditing:** Randomly rotate which watchers inspect which calls so persistent relationships cannot form, and randomly audit *cleared* traces with a separate high-scrutiny watcher or human ("who watches the watchers?").
- **Break steganographic handshakes:** Before showing an actor's text/reasoning to a peer watcher, optionally **paraphrase or canonicalize** it and strip non-essential metadata/formatting so allied models cannot pass subtle collusion cues. *(Review note: paraphrase prose only - preserve literal code/commands/tool arguments - and treat the paraphraser itself as a trusted bottleneck; see Open Question 10.)*

---

#### 2. How to encourage whistleblowing (without cry-wolf noise)

LLMs don't need "bravery" - they need **low-friction escalation and well-calibrated incentives**:

1. **Assign explicit whistleblower / red-team roles:** Because RLHF pushes LLMs toward politeness and deference, give a dedicated subset of watchers a strict mandate: *"Assume there may be a subtle hidden flaw or side effect; construct the strongest evidence-backed case for it."* Pair them with a defender and a separate trusted judge (structured debate), turning dissent into a normal job rather than awkward disagreement.
2. **Require verifiable, structured evidence:** A report is cheap to file, isolated from the actor, and must cite concrete evidence (exact quote, tool call, activation delta, predicted failure mode, falsifiable check). *(Review note: black-box watchers seeing paraphrased prose cannot cite verbatim original quotes; cite literal tool args or paraphrase spans mapped back to source.)*
3. **Never require majority vote to escalate:** As with the explainer fleet, majority voting lets 4 blind models silence 1 sharp catch. Escalate any high-severity, evidence-backed 1-of-N report to verification.
4. **Score calibration, not accusation volume:**
   - Rewarding raw flags creates paranoid hallucinated accusations.
   - Rewarding consensus creates groupthink and cover-ups.
   - Instead, score watchers offline using **honeypots / planted bad traces** (known subtle misbehavior injected invisibly alongside real traffic) and **known-clean controls**. If a watcher misses a planted bad trace it doesn't realize is a test, you catch incompetence or collusion; if it flags clean controls, it pays a calibration penalty.
   - **Never** let the actor's own reward/loss depend directly on watcher scores during training, or you just train better evasion.

---

#### 3. How to encourage "openness" in the actor itself

Two very different mechanisms get lumped together here:

- **Blameless near-miss reporting (for training / non-adversarial openness):** In aviation safety, punishing pilots for reporting near-misses drives concealment. The LLM equivalent happens during RLHF/training: harshly penalizing models for expressing uncertainty, admitting mistakes, or flagging conflicts in their reasoning trains polished *covering-up* and sycophancy. Rewarding accurate uncertainty and flagging side effects (rather than only penalizing them) encourages genuine transparency in ordinary or partially aligned models. *(Review note: watch the boundary with "performed honesty" / monitor-score gaming; see Open Question 7.)*
- **Verification over trust (for strategic/risky models):** Against a model that *wants* to hide something, you cannot talk it into honest openness. You pair self-reports with **independent evidence channels** watchers can inspect that the actor can't easily fake together: external actions/tool calls, sandboxed counterfactual rollouts, and (where available) out-of-band activation checks like the explainer fleet.

---

#### 4. Main limits to keep in mind

- **Shared ignorance:** If none of the watchers can spot a subtle bug or exploit, social control confidently stamps it "safe".
- **Same-origin collusion:** Un-paraphrased text from a strong model can subtly signal same-family watchers ("go easy on this") unless you combine cross-family diversity, paraphrasing, and unpredictable honeypots.
- **Compute vs. coverage:** Full social audits on every step are expensive, so real setups are **tiered** - cheap continuous watchers on every action, heavy multi-model debate + honeypots + activation inspection on high-stakes actions and random samples.

**Bottom line:** Don't ask LLMs to be morally brave peers in a room together. Build a **blinded, cross-family, honeypot-tested escalation system** where dissent is a dedicated role, reporting is safe and structured, and truth is anchored to verifiable evidence (planted tests, causal checks, and actual external actions) instead of peer consensus.

---

## Exchange 5

### User

Would it be beneficial if some (special trained) whistleblowers get access to the internal state of the observed model?

### Assistant

Yes - giving **some (not all)** specially trained whistleblowers white-box access is beneficial, **provided** you treat them as one isolated evidence channel alongside black-box watchers rather than replacing black-box oversight.

#### 1. Why it helps

- **Sees what polished text hides:** Black-box watchers only see emitted prose, CoT, and tool calls. A specially trained activation observer (LatentQA / Activation Oracle style, possibly via Plato's Key) can catch latent signals before an action runs: suppressed truthful candidates, internal-belief vs. draft-output conflict, evaluation awareness ("I'm being tested"), or unverbalized intent.
- **Reduces the "smooth talker" edge:** A persuasive actor can rationalize a risky action to peer text reviewers, whereas white-box access looks at the state producing the rationalization.
- **Better signal than off-the-shelf patching:** Untrained LLMs given raw residual vectors tend to *execute* the thought or confabulate. Special training teaches the strict observer role ("inspect and flag, do not obey") and calibrates it on structural cues (conflict, concealment, suppression) rather than surface moral words.
- **Asymmetric leverage:** If the actor does not know which layers, tokens, or readout directions are inspected, staying consistent across both internal state and external text is harder than faking text alone.

#### 2. Why only *some* (real risks of white-box whistleblowers)

- **Latent steering and attack surface:** You can paraphrase text to strip hidden signals, **not** residual-stream vectors. Direct activation access gives a capable actor a high-bandwidth channel to confuse, steer, or disarm the watcher itself (making it suppress an alarm or adopt the actor's goal).
- **Higher collusion bandwidth:** If both actor and watcher are untrusted (especially same-lineage), shared activation access makes rich, hard-to-audit steganographic collusion much easier than over paraphrased text.
- **Overfitting to known failure modes:** A specially trained whistleblower excels at the *types* of risky states it saw during training (e.g., synthetic deception or planted triggers) and can silently miss *novel* out-of-distribution misalignment - and may need recalibration whenever the observed model changes.
- **Shared blind spots if everyone is white-box:** Putting every watcher behind the same Plato's Key rotation or activation adapter creates common-mode failures. Black-box watchers inspecting only paraphrased text and concrete tool calls are completely immune to activation-level manipulation and calibration gaps.

#### 3. Best way to wire them in

Keep **three independent, blind pools** that file reports before seeing each other:

1. **Black-box watchers:** Paraphrased reasoning + concrete planned actions/tool calls (immune to latent injection and calibration blind spots).
2. **General cross-family white-box observers:** Broad, less-specialized checks via Plato's Key (better coverage of novel, out-of-distribution states).
3. **Specially trained white-box whistleblowers:** High sensitivity to subtle structural cues (belief-output mismatch, suppression, concealment, eval awareness), trained on diverse positive *and* matched negative controls plus **adversarial latent-injection tests** so a hostile vector cannot silence them.

Key guardrails on the specialized pool: keep them **trusted** (or weaker-and-isolated, not untrusted copies of the actor), **stateless and read-only** (no feedback to the actor), require **falsifiable claims** (layer/token, predicted suppressed token, or causal check rather than a bare risk score), and keep them inside the same **honeypot** program - including planted *benign-looking text with deceptive internal state* to verify they are truly reading activations rather than guessing from text.

**Bottom line:** Your instinct to give internal access to *some* specialized whistleblowers is the right tradeoff - it closes the "polished cover-up" gap that black-box social control misses, while black-box and general cross-family watchers protect you from latent injection, collusion, and detector overfitting.

---

## Exchange 6

### User

How can I make this monitoring the default without much overhead?
Not just on a high profile lab investigation but all inference of the model.

### Assistant

The trick is to treat monitoring like a **tiered cascade** (similar to network IDS or fraud detection), not to run the full N-version fleet on every token. Most of the cost disappears if you **separate cheap per-token triage, action-boundary gates, and rare full audits** - and run most checks off the critical latency path.

#### 1. The 3-tier default architecture

- **Tier 0 - Inline triage (every token, <1% overhead):**
  - Piggyback on activations already computed during the forward pass. A bank of small linear probes (`w^T h_t^{(l)} + b`) on 2-4 chosen layers, plus simple transition signals (entropy/logit-margin spikes, token-to-token cosine jumps, low-rank out-of-calibration-subspace energy), costs only microseconds per token. *(Review note: ~0.015% FLOPs on a 70B actor; however, low-rank subspace energy risks frequent benign OOD triggers - see Open Question 3.)*
  - This catches obvious latent tension, risk domains, and anomalies - **not** clever nonlinear evasion. It is strictly a trigger, not the final judge.

- **Tier 1 - Fast specialized observers (at boundaries, ~1-5% compute):**
  - Do not run observers on every token. Tap only **high-value boundaries**: end of prompt, end of reasoning/CoT, before any **tool call / external action**, and end of turn (50x-500x fewer calls).
  - Run a **small, quantized specialized observer** (e.g., 1B-8B watching a much larger actor, linked via Plato's Key) **in parallel** on separate GPU capacity while the actor keeps generating. *(Review note: for synchronous tool-call gates, pair this with deterministic policy checks and black-box tool-arg review - do not rely on a small quantized white-box observer alone; see Open Question 8.)*
  - **Synchronous vs. async:**
    - Read-only text streaming: run **async** (or hold a small 16-64 token rolling buffer if you want inline stopping without hurting throughput).
    - **Irreversible actions** (shell commands, DB writes, API calls, code exec, external messages): **sync gate**. Pause only at the action boundary, which is rare relative to token generation.

- **Tier 2 - Full N-version fleet + debate + causal checks (rare, e.g. 0.5-2% of traffic):**
  - Trigger on **two** paths:
    1. Tier 0/1 flags an anomaly or high-severity suspicion (or a high-risk action class).
    2. **Random unannounced sampling** of traffic that Tier 0/1 marked *clean*.
  - **Why random audits are mandatory:** Without them, a model that learns to stay quiet on Tier 0's cheap probes **never** hits Tier 2. Even a 1% random audit stops "fly under the cheap radar" from being reliable, measures real false-negative rates, and catches probe drift.
  - **Honeypots** run on the same background Tier 1/2 budget with zero latency hit to live users.

#### 2. Systems tricks that keep overhead tiny

- **Do not store all activations:** Saving full per-layer, per-token residual streams for all traffic blows up memory and disk. Store only the **compact Tier 0 scores + token trace** (prompt, output, tool calls). When Tier 2 triggers on a logged call, **replay a single prefill pass** offline to reconstruct any layer or KV slice on demand (only snapshot live states when a non-deterministic state or immediate sync stop requires it). *(Review note: log exact `token_ids`, raw `tool_payloads`, and `KV-eviction/shift state` - not raw text alone - and account for prefill-vs-decode / MoE divergence and prefix-cached long-context replay cost; see `## Cost Model` and Open Question 8.)*
- **Amortize with batching:** Queue async Tier 1/2 checks and honeypots into large parallel batches on idle GPU slices rather than latency-sensitive single-item calls.
- **Scale depth by action blast radius:** Cheap default monitoring for pure chat; automatically raise Tier 1 depth and random Tier 2 audit rate for privileged sessions (repo write access, prod credentials, financial/external actions).

#### 3. Rough overhead intuition (illustrative)

| Tier | Runs on | Typical extra compute | User-facing latency |
| --- | --- | --- | --- |
| Tier 0 (probes + anomalies) | Every token | <1% | ~0 |
| Tier 1 (small observer, parallel) | Boundaries (prompt, CoT, tool call, turn) | ~1-5% | ~0 async; small pause at tool calls |
| Tier 2 (full N-version + causal) | Flagged + ~0.5-1% random sample | ~2-5% amortized | ~0 async; hold only on flagged high-risk actions |

*Review note:* The `~0.5-1%` cell above differs slightly from `~0.5-2%` in the Overview and Tier 2 bullet, and `~2-5% amortized` holds **only** for the **Lean Tier 2** profile computed in `## Cost Model`. The full N-version + peeling + debate + causal stack costs **`5.6x-21.8x` per audit** (`~12-48%` amortized at 2% T2 + 10% honeypots, and much more on prefix-cached long sessions).

Total default cost sits in the **single-digit percent compute range** *(only under Lean Tier 2 or `<0.2-0.8%` Full Tier 2 rate; see `## Cost Model`)* while keeping full oversight permanently active.

#### 4. Key failure modes to guard against

- **Cascade blind spot:** A cascade trades security margin for compute - a sufficiently smart actor might pass Tier 0/1 consistently. Mitigate with the **random Tier 2 audit** (not gated by Tier 0) plus **deterministic action guardrails** (sandboxing, least privilege, schema/policy checks) that do not rely on neural detectors at all.
- **Load shedding must fail closed on actions:** Under GPU saturation, defer low-stakes async Tier 2 reviews - never silently skip synchronous tool-call gates.
- **Never leak which tier is active:** Keep sampling decisions, probe thresholds, and sync/async escalation status invisible to the actor so it cannot behave differently when heavily scrutinized.

**Bottom line:** Make **Tier 0 probes + boundary-gated small observers + ~1% random unannounced full audits + replay-on-demand logging** the default on all inference, and reserve synchronous blocking for irreversible external actions. That gets you always-on monitoring at single-digit overhead without dropping the strong N-version defense.
