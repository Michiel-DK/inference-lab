# inference-lab

A lab that measures small-model inference on one laptop, and one hand-written Metal compute kernel from before the lab
(rung 1 of 4; the other rungs are not built). Apple silicon only (M1 Pro, 16 GB).

## The lab

**The question.** What does a small local model pass, and what does a held-out case cost, on a laptop? Three models (4-bit baselines,
then 8-bit and bf16 in lane 04) run under mlx-lm (in-process, temperature 0, cached models only) and sit wilco's three office exams:
email-triage, call-fields and recap, with wilco's own scorer. Each case is metered for tokens/s, peak memory and wall time;
Wh comes only from an operator-started `sudo powermetrics` capture (`lab/energy.py`) and is `null` without one.
The local runs make no hosted model call. Two lanes left the laptop, each on its own committed prediction and a go for that
lane only. In lane 09 three hosted Claude models sat the same 55 held-out cases as a comparison (`predictions/hosted-baseline.md`).
In lane 07 the same 83 cases sat on one rented GPU, an Nvidia L4 under vLLM (`predictions/rented-box.md`).

**The lab rule.** One question per lane. The prediction is committed before the run, the case set is fixed (wilco pinned in
`docs/CASES.md`), grading is deterministic, negatives stay in, `results/*.json` are committed evidence that is never
regenerated, and a number is posted only with the command that re-derives it.

**Default local pack (house rule, lanes 04 and 10).** Use 8-bit where its peak fits the box with the headroom (peak + 2.0 GB
≤ free RAM). Use 4-bit only when it does not, and then take the largest model whose 4-bit fits. bf16 never, on this box.
- Lane 04: 8-bit beat 4-bit on all three models, held-out e2b 23 → 32, e4b 36 → 41, Llama-3.1-8B 31 → 37 /55, 0 of
  83 unstable, for +2.3 to +3.9 GB peak and ≤ ×1.16 wall.
- Lane 10: re-sat e4b-8bit: 41/55 again, 0 of 83 flips, peak 9.18 GB (`results/champion-e4b-8bit.json`).
- Scope: measured for mlx packs on the wilco exams. It is not shown to carry over to Ollama on the flow sentences. In
  private-flow-repo experiment 15-local-8bit (10 Nov, PR #50 there, merged 11 Nov), one pass of Q8_0 e4b at 16k scored
  99/155, against 105 for the stock 4-bit `gemma4:e4b` (three passes). That one pass does not separate precision from
  runtime and task. Those two numbers live in that repo and cannot be re-derived from this one. See SHOWCASE lane 10.
- The local champion is `mlx-community/gemma-4-e4b-it-8bit`. The rule is measured on mlx-community affine packs under mlx-lm only, not on Ollama GGUF (SHOWCASE lane 10).
- Open (lane calibrated-4bit, 16–17 Nov): the QAT pack as mlx-community ships it (4-bit attention, 8-bit MLP) sat 43/55 at
  7.10 GB peak, and the same QAT weights at pure 4-bit sat 40/55 at 5.45 GB, against 41/55 at 9.18 GB for the 8-bit. Both
  are within the lab's ±4 floor of the 8-bit, so neither is shown to differ from it. The rule stands and the choice is open
  (SHOWCASE "Lane calibrated-4bit").
- Re-derive: `python3 -m lab check results/quant-*.json results/champion-e4b-8bit.json results/dense-*.json results/calib4-gemma-*.json` (exits 0); flip ids and
  wall ratios from `scripts/lane04_rows.py` (commands in SHOWCASE lanes 04 and 10).

**OS of the committed results (27 Nov 2026, lane 21).** Every local result file measured up to 17 Nov 2026 is stamped
macOS 14.3.1 (`machine.macos` in each file). After the upgrade to macOS 27.2.1 (same pins: mlx 0.32.2, mlx-lm 0.31.3), the
e4b-8bit champion re-sat on one load: 83 of 83 verdicts and 83 of 83 per-call token counts were identical to lane 10's load 0
(`results/macos15-resit.json`, `scripts/lane21_compare.py --check`). Every result file measured from 27 Nov on is stamped
macOS 27.2.1, whatever its lane number (lane 18 ran on 1 Dec).

**Headline (lane 02, the 4-bit baselines).** Held-out passes over 55 cases: e4b 36 · Llama-3.1-8B 31 · e2b 23, with 0 of
83 cases unstable on any model. Re-derive it (no model, no GPU, no wilco checkout needed):

```sh
python3 -m lab check results/dense-gemma-4-e2b-it-4bit.json \
  results/dense-gemma-4-e4b-it-4bit.json results/dense-llama-3.1-8b-instruct-4bit.json
```

`lab check` re-derives every posted aggregate from the committed rows and exits 1 on drift. `SHOWCASE.md` is the post,
`LESSONS.md` has prediction-to-result rows.

**What "stable" covers.** One request at a time, in-process, at the pinned versions. In a shared batch of 4 or 8 the 4-bit
e4b changed its verdict on 4 to 9 of 60 cases (lane 16). Behind a vLLM server 4 of 83 verdicts moved against plain mlx-lm at
the same versions, and plain mlx-lm at those newer versions (mlx 0.32.4) moved 3 of 83 against lane 02's load 0 (lane 22).

**Later lanes, one line each** (the section is in `SHOWCASE.md`, the row in `LESSONS.md`; each command re-derives its lane's posted numbers):
- Lane 16, batch-invariance (1 Dec): in a batch, 49 to 56 of 60 answers stayed byte-identical to the answer given alone and
  4 to 9 verdicts changed. `python3 scripts/lane16_rows.py`
- Lane 18, early-exit-settle (1 Dec): on the 8-bit e2b a perfect per-token exit would skip 16.2 % of layers, and no token
  settles before layer 19. `python3 scripts/lane18_rows.py`
- Lane 22, vllm-metal (4 Dec): vLLM on this laptop ran at ×0.61 of plain mlx-lm's single-stream rate and gave ×1.84
  throughput at 4 requests at once; verdicts not equal (4 of 83 moved). LESSONS row only.
  `python3 scripts/lane22_rows.py --check`
- Lane 07, rented-box (8 Dec): one rented L4 sat 36/55 (fp8) and 42/55 (bf16) against the laptop's 41/55, with 7 of 83
  verdicts moved on each arm, at $4.48 and $6.78 per 1,000 cases. Verdicts not equal, so nothing is called faster or
  cheaper. `python3 scripts/lane07_rows.py --check`
- Lane 24, divergence-vs-exam (10 Dec): mean divergence from the bf16 e2b is 0.00226 for the 8-bit and 0.173 for the 4-bit,
  but per case it does not tell which verdicts differ (AUC 0.419 to 0.521, every interval contains 0.5).
  `python3 scripts/lane24_rows.py --check`
- Lane 23, ngram-spec (10 Dec): n-gram speculative decoding under vLLM is exact (83 of 83 answers byte-identical) and
  ×0.939 of the plain server's speed. `python3 scripts/lane23_rows.py --check`

```sh
P=python3          # mlx 0.32.2, mlx-lm 0.31.3 (requirements.txt pins)
$P -m pytest -q                                  # lab gate, no GPU, no model (see the note on wilco below)
$P -m lab diff <a> <b>                           # difference of two results files
$P -m lab run <model> --name <run> --smoke       # refuses without a committed predictions/<run>.md
```

The gate reads a wilco checkout: set `LAB_WILCO_DIR` to one held at the pin (`docs/CASES.md`). With a checkout past the pin
one test fails; with no checkout the tests that read it are skipped.

| path | what |
|---|---|
| `lab/` | `cli.py` (the subcommands), `cases.py` (pin + hashes), `run.py` (wilco `run_exam` per case, mlx-lm in-process), `metering.py`, `context.py` (lane 05: padding + KV settings, `lab context`), `spec.py` (lane 06, `lab spec`), `hosted.py` (lane 09, `lab hosted`), `energy.py`, `results.py` (derive + check) |
| `predictions/` | one file per run, or one for several runs of a lane, committed before it (format in `predictions/README.md`) |
| `results/` | committed evidence, never regenerated |
| `scripts/` | per lane: the driver that ran it and the rows script that re-derives its posted numbers (`laneNN_*`, `calib4_*`) |
| `docs/` | `CASES.md` (the pin), `probes/` (per-lane rows and logs), the literature reads, `inbox/` |
| `tests/lab/` | the lab gate (pytest) |
| `LESSONS.md` · `SHOWCASE.md` · `LITERATURE.md` | prediction → result rows · the post · only what a lane ran against |

---

# Metal kernels

**Why this repo exists.** An on-device inference posting (2026-10-28) asked for Metal Shading Language, mobile
GPU kernels and measured latency / memory wins. The portfolio's serving story lives in [wilco](https://github.com/Michiel-DK/wilco)
(quantisation, KV-cache type, an MLX-served adapter), all of it
*measurement* through an exam runner; none of it is kernel code. This repo is where the kernel craft was
started: rung 1 is built and ends in a number, the other rungs are not built (the ladder below).
`docs/posting-gap-2026-10-28.md` has the honest gap and the sentence each rung would earn.

**Why it is not inside wilco.** That repo owns an instrument (registered predictions, three-load
snapshots, a Linux CI gate where MLX does not exist, a curated public cut). A kernel is engine code,
Mac-only, iterated dozens of times a day. wilco treats engines as runtimes it stamps and measures
(Ollama, `mlx_lm.server`); this repo is one more such runtime. `docs/projects.md` §"How a kernel reaches
wilco" has the three-step hand-off.

### Layout

```
mk/          one module per kernel: the MSL source, a Python wrapper, a patch_<model>() that swaps it in
tests/       test_geglu.py: correctness vs the stock op, several shapes/dtypes, run with PYTHONPATH=. python3 tests/<t>.py
bench/       microbenchmarks (naive · mx.compile'd stock · ours) and RESULTS.md with the numbers taken here
scripts/     smoke_gemma.py: an end-to-end smoke run on a cached mlx-lm model (one run, never evidence)
docs/        projects.md (the ladder, the six projects) and the posting gap
```

The lab's files in `tests/lab/`, `scripts/` and `docs/` are in the table above.

### The ladder (from `docs/projects.md`)

| rung | what | status |
|---|---|---|
| 1 | elementwise fusion (GEGLU in Gemma 4's MLP) | **done** — `mk/geglu.py`, `bench/RESULTS.md` |
| 2 | reductions with threadgroup shared memory (RMSNorm, MaxSim) | not planned (8 Nov 2026: only if an on-device application needs it) |
| 3 | tiled matmul with dequantisation inside (what every 4-bit engine is made of) | not built |
| 4 | attention as one kernel (flash-attention prefill) | not built |

MLX ships fused `rms_norm`, `rope`, `scaled_dot_product_attention` and quantised matmuls already. A first
kernel at rungs 2–4 would lose to them; its table would have to show by how much, then close the gap.

### Run

```
PYTHONPATH=. python3 tests/test_geglu.py        # correctness, six shapes
PYTHONPATH=. python3 bench/bench_geglu.py       # three arms, µs and GB/s
PYTHONPATH=. python3 scripts/smoke_gemma.py 48  # patched vs stock Gemma 4 e2b 4-bit, text compared
```

Pins in `requirements.txt` are the versions the first numbers were taken on (M1 Pro, 16 GB, macOS 14.3.1).
No Xcode needed: Command Line Tools only; MLX compiles the MSL body itself.

### Rules

- A kernel is not done until it has a test against the stock op, a benchmark row, and a patch function.
- Benchmark against what mlx-lm *actually runs* (usually `mx.compile`d), never only against separate ops.
- Wall times here are microbenchmarks on a shared laptop. An exam-level claim for a kernel (tok/s, verdict
  flips, peak memory on a champion) is taken in wilco under its rules, with this repo's commit hash stamped.
  The lab above measures stock mlx-lm and loads no kernel from `mk/`.
