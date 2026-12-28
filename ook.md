# ook — remote test machine

`ook` is the fast Linux test/benchmark host (SSH alias `ook`, hostname `Graf2`).
Use it for builds, `llama-cli` smoke tests, `llama-perplexity` sweeps and
`llama-bench` runs. Source is edited **locally** and copied over with `scp`;
do not edit the remote tree as the primary copy.

## Machine

- CPU: AMD Ryzen 9 5900X, 12 cores / 24 SMT threads (`nproc` = 24).
- RAM: 31 GiB (+ 19 GiB swap, normally unused).
- OS: Ubuntu, kernel `5.15.0-136-lowlatency`, x86_64.
- Locale is German: tool/log output may use decimal commas (`0,50`) and
  German messages. Grep patterns on numbers should tolerate that.
- No thermal constraints and **no cooldowns needed** (cooldowns are a
  local-laptop rule only — never add `sleep` between runs on `ook`).
  Total power is capped at about 170 W: with all cores busy the CPU clocks
  down. For peak inference the optimum thread count is unclear, probably
  **10–12** threads; for sweeps use `-t 4` (~200–250 % CPU) and run one
  heavy process at a time.

## Access

Key exchange is done for the default Windows user; from WSL/Windows simply:

```sh
ssh ook
scp <local-file> ook:<remote-path>
scp ook:<remote-path> <local-file>
```

`ssh ook` lands in the home directory `/home/tobiulla` (`$HOME`).
Use `ssh -o ConnectTimeout=15 ook '<cmd>'` for one-off remote commands and
redirect long output to a log file on the remote (tool output is truncated).

## Path map (local ↔ remote)

| Local (Windows/WSL) | Remote (`ook`) |
|---|---|
| `C:\Users\tobia\Desktop\tobifun\sandbox\forks\llama.cpp` (`/mnt/c/Users/tobia/Desktop/tobifun/sandbox/forks/llama.cpp` in WSL) | `/media/tobiulla/Ook1/forks/llama.cpp` (the DNA/DNP fork) |
| scratch copies | `~/dnp_sweep.sh`, `~/dnp-results/` (DNP sweep + logs) |
| — | `~/` = `/home/tobiulla` (persistent, root FS) |
| — | `/media/tobiulla/Ook1/` (big data drive, see warning below) |
| — | binaries: `/media/tobiulla/Ook1/forks/llama.cpp/build/bin/{llama-cli,llama-perplexity,llama-bench,...}` |

Also on Ook1 (not the build tree): `/media/tobiulla/Ook1/llama.cpp`,
`/media/tobiulla/Ook1/llama-modchip` — do not confuse with
`/media/tobiulla/Ook1/forks/llama.cpp`.

## Filesystems — read before placing models

```text
/dev/sda1   55G   mounted on /            (~12G free)   -> $HOME and /tmp live here
tmpfs       16G   mounted on /dev/shm
/dev/sdb   916G   mounted on /media/tobiulla/Ook1       (~34G free, 97% full!)
```

- **Ook1 is replaceable scratch.** Do not rely on it being present/mounted,
  and do not store anything there that must survive. It is also nearly full
  (97 %): check `df -h /media/tobiulla/Ook1` before copying large files.
- **Models that must be mmap'ed (DNA/DNP!) go in `$HOME`**, e.g.
  `~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf`. The same model also exists
  on Ook1, but the `~` copy is the one to use for mmap/DNP tests.
- `/tmp` is only partially reliable (partly tied to replaceable media) —
  never put models/results you care about in `/tmp`. Use `~/...` instead;
  `/dev/shm` (16G tmpfs) is fine for ephemeral buffers only.
- Home WikiText-2 test file currently used for perplexity:
  `/media/tobiulla/Ook1/wikitext_wikitext-2_test.txt` (1.3 MB). If Ook1 is
  remounted/replaced, re-copy it under `~/` first.

## Models currently on the machine

In `$HOME` (use these for mmap/DNP):

- `~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf` (695 MB, HQ for DNP tests)
- `~/granite-3.1-1b-a400m-instruct-Q2_K.gguf` (489 MB, LQ for DNP tests)

On Ook1 (`/media/tobiulla/Ook1/*.gguf`, large files — check free space first):

`gemma-3-1b-it-q4_0.gguf`, `gemma-4-E2B-it-UD-IQ3_XXS.gguf`,
`gemma-4-12b-it-UD-IQ3_XXS.gguf`, `granite-3.1-1b-a400m-instruct-{IQ4_XS,Q2_K}.gguf`
(mirror of the home copies), `granite-4.0-h-micro-UD-Q3_K_XL.gguf`,
`qwen2-1_5b-instruct-q4_0.gguf`, `Qwen3-0.6B-Q6_K.gguf`,
`Qwen3-4B-128K-UD-Q5_K_XL.gguf`, split `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`
(+ imatrix), split `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000{1,2}-of-00002.gguf`
(+ imatrix, + `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`).

## Local → remote workflow (scp + build)

1. Edit source **locally** in
   `C:\Users\tobia\Desktop\tobifun\sandbox\forks\llama.cpp` (WSL:
   `/mnt/c/Users/tobia/Desktop/tobifun/sandbox/forks/llama.cpp`).
   Mind the path trap: `/tmp` (WSL) ≠ `/mnt/c/tmp` (Windows). When staging a
   helper script with the file tools, write it under `/mnt/c/...` and `scp`
   that absolute path; a WSL `/tmp/...` copy may be stale/empty.
2. Copy changed files over:

   ```sh
   scp llama.cpp/src/llama-model.cpp llama.cpp/src/llama-dna.cpp llama.cpp/src/llama-dna.h \
       ook:/media/tobiulla/Ook1/forks/llama.cpp/src/
   ```

   (Adjust the file list to what changed. Scripts with CRLF endings get
   `sed -i 's/\r$//' <script>` after copying.)
3. Build on `ook` (existing `build/` is already configured — incremental
   rebuilds are enough; re-run the configure line only if CMakeCache is gone):

   ```sh
   ssh ook 'cd /media/tobiulla/Ook1/forks/llama.cpp && \
     cmake -B build -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF && \
     cmake --build build --config Release -j24'
   ```

   Binaries land in `/media/tobiulla/Ook1/forks/llama.cpp/build/bin/`.
   `-j24` is for the build only; run inference with fewer threads.
4. Verify copied content before building, e.g.
   `ssh ook 'grep -n "no_alloc probe" /media/tobiulla/Ook1/forks/llama.cpp/src/llama-model.cpp'`.

## Running binaries

Work from the fork dir so relative paths (`./build/bin/...`) work:

```sh
ssh ook 'cd /media/tobiulla/Ook1/forks/llama.cpp && ./build/bin/llama-cli -m ~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf -p "haha" -n 10 -t 4'
```

- Always pass `-t` explicitly (4 for sweeps/checks, ~10–12 for peak perf).
- Redirect verbose runs to a log in `~/dnp-results/` and grep it afterwards;
  DNP logs ~768 `DNP paired ...` lines at startup plus per-expert calibration
  lines — never dump them to the terminal:
  `... > ~/dnp-results/run.log 2>&1; grep -E "DNP|DNA on|PPL =" ~/dnp-results/run.log`.

## DNA/DNP on ook — essentials

- `--dnp-lq <lq.gguf>` implies `--dna`, forces `--load-mode=mmap` +
  `--no-repack`, loads the LQ model with `n_gpu_layers=0`, `use_mmap=true`,
  and sets `nodown=true`, `max_batch=1` (Stage 1: `n_tokens == 1` only;
  prefill/multi-token batches fall back to dense HQ).
- **mmap is instrumental for DNP**: cold (inactive) neurons must stay on disk
  and only the pages of touched rows fault in. That only works if the HQ and
  LQ models are mmap'ed — hence models in `$HOME`, never on replaceable media
  without mmap support. A non-allocating `--fit` probe
  (`no_alloc=true`, `load_mode=NONE`) must not trip the DNA mmap check;
  real loads still hard-require mmap
  (`src/llama-model.cpp`: `params.dna && !ml.use_mmap && !ml.no_alloc`).
- Tuning knobs are environment variables (see `llama_dna_params::from_env()`):
  `LLAMA_DNA_T` (threshold), `LLAMA_DNA_CALIB` (calibration tokens/phase),
  `LLAMA_DNA_MIN_ACTIVE`, `LLAMA_DNA_ZMODE`, `LLAMA_DNA_MAX_BATCH`,
  `LLAMA_DNA_VERBOSE`, `LLAMA_DNA_PRED`, `LLAMA_DNP_SKIP_UP_LQ`.
- Counters for DNP neuron usage (predict phase):
  per-expert `HQ = …, LQ = …, mu = …` in `print_stats()`, plus the aggregate
  `DNP use: … HQ evals …, … LQ evals …, … mu-skip …` line in
  `print_turn_stats()`. `LLAMA_DNA_VERBOSE=1` prints the per-expert stats at
  exit; without it only the per-turn summary shows.
- **Calibration trap (MoE):** a layer only routes via DNP when *every* expert
  is in `PREDICT` (`llama_dna::moe_is_predict`). Cold experts may never reach
  `CALIB` routed tokens within a short run, so the layer stays on the dense
  HQ path and perplexity stays bit-identical to dense — that does **not**
  mean DNP ran. Check `llama_dna_finalize_stats` (STATS) and
  `llama_dna_finalize_bias` (BIAS) counts and the `DNP use:` line before
  trusting a sweep. For quick perplexity sweeps use a small
  `LLAMA_DNA_CALIB` (e.g. 16); for quality work raise it (64–256) once
  routing is confirmed.
- Short CLI smoke tests (few prompt+generated tokens) usually never leave
  calibration, so coherent output from them only proves the dense fallback
  works — not that LQ neurons were used.

Example DNP smoke test:

```sh
ssh ook 'cd /media/tobiulla/Ook1/forks/llama.cpp && \
  LLAMA_DNA_CALIB=32 LLAMA_DNA_T=0.1 ./build/bin/llama-cli \
  -m ~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf \
  --dnp-lq ~/granite-3.1-1b-a400m-instruct-Q2_K.gguf \
  -p "haha" -n 10 --no-display-prompt -t 4'
```

## Perplexity sweeps on ook

Script: `~/dnp_sweep.sh`, logs: `~/dnp-results/perplexity-<label>.log`
(+ `~/dnp-results/sweep.log`). The script currently sweeps
dense / `T=0.0` / `0.1` / `0.25` / `0.5` / `1.0` on WikiText-2
(`/media/tobiulla/Ook1/wikitext_wikitext-2_test.txt`):

```sh
# dense
./build/bin/llama-perplexity -m ~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf \
  -f /media/tobiulla/Ook1/wikitext_wikitext-2_test.txt \
  -c 512 --chunks 4 -b 512 -t 4 --fit off -ub 1
# DNP at threshold T
LLAMA_DNA_T=$T LLAMA_DNA_CALIB=16 LLAMA_DNA_MAX_BATCH=1 LLAMA_DNA_VERBOSE=1 \
LLAMA_GRAPH_REUSE_DISABLE=1 ./build/bin/llama-perplexity \
  -m ~/granite-3.1-1b-a400m-instruct-IQ4_XS.gguf \
  --dnp-lq ~/granite-3.1-1b-a400m-instruct-Q2_K.gguf \
  -f /media/tobiulla/Ook1/wikitext_wikitext-2_test.txt \
  -c 512 --chunks 4 -b 512 -t 4 --fit off -ub 1
```

CLI gotchas:

- **`-ub 1`, not `--ubatch-size 1` / `--ub 1`**: the long forms error out
  (`invalid argument: --ub`). Use `-ub 1`.
- **`-b 512` with `-c 512`**: `llama-perplexity` derives the sequence count
  as `n_seq = n_batch / n_ctx`; a default `-b 2048` runs 4 parallel chunk
  sequences (`n_seq=4`), which changes batching/`n_tokens` behaviour and can
  keep DNP on the dense fallback. `-np` is not honoured by the perplexity
  path — pin it with `-b`.
- **`--fit off`**: avoids the no_alloc fit probe during sweeps (and any
  fit-related noise); keep the probe fix for interactive use.
- `LLAMA_GRAPH_REUSE_DISABLE=1` is required: DNA changes graph topology at
  phase boundaries, stale reused graphs otherwise corrupt results.
- **No cooldowns on `ook`** — run cases back-to-back. (The `sleep 120`
  between perplexity runs in `DNA.md` is a local-laptop thermal rule only;
  do not carry it over.) Still: one heavy process at a time, and kill
  leftovers by PID (`pkill -f llama-perplexity` matches the shell script
  too — check `/proc/<pid>/cmdline` first); never leave two sweeps running.

Run long sweeps detached (they outlive tool-call timeouts):

```sh
ssh ook 'mkdir -p ~/dnp-results && setsid bash ~/dnp_sweep.sh \
  > ~/dnp-results/sweep.log 2>&1 < /dev/null &'
ssh ook 'cat ~/dnp-results/sweep.log; grep -E "PPL =|DNP use:" ~/dnp-results/perplexity-*.log'
```

## Quick checks & operations

```sh
# machine / disk state
ssh ook 'hostname; nproc; free -h; df -h ~ /dev/shm /media/tobiulla/Ook1'

# is anything still running?
ssh ook 'ps -ef | grep -E "dnp_sweep|llama-perplexity|llama-cli" | grep -v grep'

# latest sweep progress/results
ssh ook 'cat ~/dnp-results/sweep.log; ls -lh ~/dnp-results/'

# copy an updated sweep script over (note /mnt/c vs /tmp trap above)
scp /mnt/c/tmp/dnp_sweep.sh ook:~/dnp_sweep.sh
ssh ook 'chmod +x ~/dnp_sweep.sh; sed -i "s/\r$//" ~/dnp_sweep.sh; bash -n ~/dnp_sweep.sh'

# stop a sweep cleanly (check /proc/<pid>/cmdline before killing)
ssh ook 'pkill -9 -f dnp_sweep.sh; pkill -9 -f llama-perplexity'
```

## Known state (2026-12-28)

- Remote fork `/media/tobiulla/Ook1/forks/llama.cpp` is built and current
  with the local DNP changes (fit-probe mmap fix + HQ/LQ/mu counters +
  MoE affine fix in the DNP route).
- DNP perplexity sweep (`~/dnp_sweep.sh`, detached) is the active tuning
  task; results land in `~/dnp-results/`. Baseline dense PPL on WikiText-2
  (4 chunks × 512, `-t 4`, `-ub 1`) is ≈ 9.04–9.09; interpret DNP numbers
  only together with the `DNP use:` counter line and the
  STATS/BIAS finalize counts (see calibration trap above).
- Ook1 is at 97 % capacity — free space or use `$HOME` for new large files.





