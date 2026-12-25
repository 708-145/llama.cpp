# Weight and MoE Measurement

`--measure` reports the number of model weight elements processed during
inference. It is independent of `--dna`: without DNA it counts dense
projections, and with DNA it includes the reduced MLP work performed by the
active-neuron kernels.

This is an observation feature, not a timing benchmark. It adds callback and
routing-data inspection overhead, so do not use a measured run to compare
throughput.

## Usage

Enable it for `llama-cli`:

```bash
llama-cli -m model.gguf --measure -p "Hello" -n 128
```

Enable it for `llama-server`:

```bash
llama-server -m model.gguf --measure --parallel 1
```

`llama-cli` prints processed-weight counts after each completed response. On
exit it prints the accumulated MoE expert report if the model uses MoE. The
server includes measurement metadata in the completed response; streamed
responses put it on the terminal chunk.

The current server implementation requires `--parallel 1` and speculative
decoding disabled. It rejects other configurations rather than attribute
shared-context work to the wrong response. Prompt processing and generation
are included. Warmup/graph-probe work is excluded.

## Processed-weight counters

The reported values are **weight elements**, not matmul operations, MACs, or
FLOPs:

- **MLP up**: elements of the up-projection weights used.
- **MLP gate**: elements of the gate-projection weights used.
- **MLP down**: elements of the down-projection weights used.
- **Attention**: elements of the attention projection weights used, including
  the architecture's Q/K/V and output projections. Attention score and softmax
  work is not included.

For a dense projection with logical dimensions `[n_out, n_in]` evaluated for
`n_tokens`, the count is:

```text
n_tokens * n_out * n_in
```

Fused gate/up projections are split evenly between the up and gate counters.
Routed expert projections are included in their corresponding MLP counters.
Other operations, such as the output vocabulary projection and the MoE router
projection, are not included in these four buckets.

For DNA prediction, up/gate counts cover only active-neuron rows actually
executed; down counts cover only active-neuron columns. Calibration and dense
batch fallback are counted using the dense formula. Predictor and route
computation is excluded from the MLP totals.

The CLI formats values at or above one billion as `G` and at or above one
trillion as `T`, rounded to two decimal places. The API returns the exact
integer counters.

Example CLI output:

```text
processed weights:
  MLP up:     1.12T
  MLP gate:   1.12T
  MLP down:   0.79T
  Attention:  3.82T
```

## MoE expert report

When a model uses MoE, the measurement also collects statistics for each expert
in each routed layer:

- **Selections**: number of selected token slots for the expert.
- **Usage**: expert selections divided by all selection slots in that layer.
- **Average contribution**: mean router weight assigned to the expert when
  selected.
- **Total contribution**: sum of those router weights.

Experts that were not selected have zero selections, usage, and average
contribution. Usage is a fraction in JSON and a percentage in CLI output.
MoE statistics accumulate across prompt evaluation and responses for the
context/run. The CLI prints its latest cumulative report once when exiting. A
server completion response includes the cumulative snapshot so far in
`moe_expert_usage`.

Example:

```text
MoE expert usage:
  layer  0 expert  0: selections=1234 usage=12.34% avg_contribution=0.321
```

## Server response metadata

Non-streaming responses include:

```json
{
  "processed_weights": {
    "mlp_up": 123,
    "mlp_gate": 123,
    "mlp_down": 123,
    "attention": 456
  },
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

`processed_weights` is for that completed response. In streamed chat
completions, the same fields are attached to the terminal chunk. The
`moe_expert_usage` array is cumulative for the context and is repeated on
completed responses; it is not a per-response delta.

## C API

Set `measure` in the context parameters before creating the context:

```c
#include <stdbool.h>
#include "llama.h"

struct llama_context_params params = llama_context_default_params();
params.measure = true;
```

After inference, read the per-response counts and the accumulated MoE entries:

```c
struct llama_measure_stats stats = llama_measure_get_stats(ctx);
size_t count = llama_measure_get_moe_count(ctx);
for (size_t i = 0; i < count; ++i) {
    struct llama_measure_moe_stats expert = llama_measure_get_moe(ctx, i);
    /* use expert.il, expert.expert, expert.selections, expert.usage, ... */
}
```

`llama_measure_reset_response(ctx)` clears processed-weight counters (including
DNA active-neuron counters) while preserving accumulated MoE statistics.
`llama_measure_reset_run(ctx)` clears both. The server resets response counters
after collecting each final response.

## Limitations

- Measurement currently requires one server parallel slot and no speculative
  decoding.
- DNA does not currently support MoE. `--measure` can report MoE routing
  independently, but `--dna --measure` on an MoE model is not a supported
  combination.
- These values count processed weight elements, not physical memory traffic.
  Quantized block padding, cache behavior, and bandwidth are not measured.

## Ook smoke tests

The following short tests ran on Ook on 2026-12-25. Counts include prompt
evaluation and the generated response; they are rounded as displayed by the
CLI.

### Dense Gemma-4 and DNA prediction

Model: `gemma-4-E2B-it-UD-IQ3_XXS.gguf`; prompt `OK`; four generated tokens;
8 threads; context 512; batch and ubatch 128. The DNA run used
`LLAMA_DNA_CALIB=1 --dna`; the dense baseline omitted both.

| Mode | MLP up | MLP gate | MLP down | Attention |
|---|---:|---:|---:|---:|
| Dense + measure | 5.66G | 5.66G | 5.66G | 3.96G |
| DNA + measure | 4.11G | 4.11G | 4.10G | 3.96G |

The DNA log reported prediction on all 35 layers, 20 predicted tokens, and an
average active fraction of 65.0% (minimum 39.2%, maximum 75.7%). The lower MLP
counts and unchanged attention count are consistent with DNA skipping inactive
MLP neurons. Both runs exited successfully. This is an instrumentation smoke
test, not a performance or accuracy benchmark.

### MoE routing without DNA

Model: `granite-3.1-1b-a400m-instruct-IQ4_XS.gguf`; prompt `OK`; one generated
token; 8 threads; context 512; batch and ubatch 128; `--measure` enabled and
DNA disabled. The run exited successfully and reported nonzero expert
selections, including layer 23, expert 4 with 3 selections, 12.50% usage, and
0.049719 average contribution. This validates the generic MoE measurement path;
it does not imply DNA MoE support.
