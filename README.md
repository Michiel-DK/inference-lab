# inference-lab

A lab that measures small-model inference on one laptop, and one hand-written Metal compute kernel from before the lab
(rung 1 of 4; the other rungs are not built). Apple silicon only (M1 Pro, 16 GB).

## The lab

**The question.** What does a small local model pass, and what does a held-out case cost, on a laptop? Three models (4-bit baselines,
then 8-bit and bf16 in lane 04) run under mlx-lm (in-process, temperature 0, cached models only) and sit wilco's three office exams:
email-triage, call-fields and recap, with wilco's own scorer. Each case is metered for tokens/s, peak memory and wall time;
Wh comes only from an operator-started `sudo powermetrics` capture (`lab/energy.py`) and is `null` without one.
The local runs make no hosted model call. Lane 09 is the one exception to that rule: three hosted Claude models sat the same 55
held-out cases as a comparison, on its own prediction (`predictions/hosted-baseline.md`) and the operator's go for that lane only.

**The lab rule.** One question per lane. The prediction is committed before the run, the case set is fixed (wilco pinned in
`docs/CASES.md`), grading is deterministic, negatives stay in, `results/*.json` are committed evidence that is never
regenerated, and a number is posted only with the command that re-derives it.

**Default local pack (house rule, lanes 04 and 10).** Use 8-bit where its peak fits the box with the headroom (peak + 2.0 GB
≤ free RAM). Use 4-bit only when it does not, and then take the largest model whose 4-bit fits. bf16 never, on this box.
- Lane 04: 8-bit beat 4-bit on all three models, held-out e2b 23 → 32, e4b 36 → 41, Llama-3.1-8B 31 → 37 /55, 0 of
  83 unstable, for +2.3 to +3.9 GB peak and ≤ ×1.16 wall.
- Lane 10: re-sat e4b-8bit: 41/55 again, 0 of 83 flips, peak 9.18 GB (`results/champion-e4b-8bit.json`).
- Scope: measured for mlx packs on the wilco exams. It is not shown to carry over to Ollama on the flow sentences. In
  private-flow-repo experiment 15-local-8bit (10 Nov, draft PR #50 there), one pass of Q8_0 e4b at 16k scored
  99/155, against 105 for the stock 4-bit `gemma4:e4b` (three passes). That one pass does not separate precision from
  runtime and task. See SHOWCASE lane 10.

**OS of the committed results (27 Nov 2026, lane 21).** Every committed result up to lane 20 was measured on macOS 14.3.1.
After the upgrade to macOS 27.2.1 (same pins: mlx 0.32.2, mlx-lm 0.31.3), the e4b-8bit champion re-sat on one load: 83 of
83 verdicts and 83 of 83 per-call token counts were identical to lane 10's load 0 (`results/macos15-resit.json`,
`scripts/lane21_compare.py --check`). Results from lane 21 on are measured on macOS 27.2.1.
- The local champion is `mlx-community/gemma-4-e4b-it-8bit`. The rule is measured on mlx-community affine packs under mlx-lm only, not on Ollama GGUF (SHOWCASE lane 10).
- Re-derive: `python3 -m lab check results/quant-*.json results/champion-e4b-8bit.json results/dense-*.json` (exits 0); flip ids and
  wall ratios from `scripts/lane04_rows.py` (commands in SHOWCASE lanes 04 and 10).

**Headline (lane 02, the 4-bit baselines).** Held-out passes over 55 cases: e4b 36 · Llama-3.1-8B 31 · e2b 23, with 0 of
83 cases unstable on any model. Re-derive it (no model, no GPU, no wilco checkout needed):

```sh
python3 -m lab check results/dense-gemma-4-e2b-it-4bit.json \
  results/dense-gemma-4-e4b-it-4bit.json results/dense-llama-3.1-8b-instruct-4bit.json
```

`lab check` re-derives every posted aggregate from the committed rows and exits 1 on drift. `SHOWCASE.md` is the post,
`LESSONS.md` has prediction-to-result rows.

```sh
P=python3          # mlx 0.32.2, mlx-lm 0.31.3 (requirements.txt pins)
$P -m pytest -q                                  # lab gate, no GPU, no model (needs wilco at the pin, else one test fails)
$P -m lab diff <a> <b>                           # difference of two results files
$P -m lab run <model> --name <run> --smoke       # refuses without a committed predictions/<run>.md
```

| path | what |
|---|---|
| `lab/` | `cases.py` (pin + hashes), `run.py` (wilco `run_exam` per case, mlx-lm in-process), `metering.py`, `context.py` (lane 05: padding + KV settings, `lab context`), `energy.py`, `results.py` (derive + check) |
| `predictions/` | one file per run, committed before it (format in `predictions/README.md`) |
| `results/` | committed evidence, never regenerated |
| `LESSONS.md` · `SHOWCASE.md` · `LITERATURE.md` | prediction → result rows · the post · only what a lane ran against |

---

# Metal kernels

**Why this repo exists.** An on-device inference posting (2026-10-28) asked for Metal Shading Language, mobile
GPU kernels and measured latency / memory wins. The portfolio's serving story lives in [wilco](https://github.com/Michiel-DK/wilco)
(quantisation, KV-cache type, prefix cache, a 27B paged on 16 GB, an MLX-served adapter), all of it
*measurement* through an exam runner; none of it is kernel code. This repo is where the kernel craft is
learned, one rung at a time, each rung ending in a number. `docs/posting-gap-2026-10-28.md` has the
honest gap and the sentence each rung earns.

**Why it is not inside wilco.** That repo owns an instrument (registered predictions, three-load
snapshots, a Linux CI gate where MLX does not exist, a curated public cut). A kernel is engine code,
Mac-only, iterated dozens of times a day. wilco treats engines as runtimes it stamps and measures
(Ollama, `mlx_lm.server`); this repo is one more such runtime. `docs/projects.md` §"How a kernel reaches
wilco" has the three-step hand-off.

### Layout

```
mk/          one module per kernel: the MSL source, a Python wrapper, a patch_<model>() that swaps it in
tests/       correctness vs the stock op, several shapes/dtypes, run with PYTHONPATH=. python3 tests/<t>.py
bench/       microbenchmarks (naive · mx.compile'd stock · ours) and RESULTS.md with the numbers taken here
scripts/     end-to-end smoke runs on a cached mlx-lm model (one run, never evidence)
docs/        the ladder, the six projects, the posting gap
```

### The ladder (from `docs/projects.md`)

| rung | what | status |
|---|---|---|
| 1 | elementwise fusion (GEGLU in Gemma 4's MLP) | **done** — `mk/geglu.py`, `bench/RESULTS.md` |
| 2 | reductions with threadgroup shared memory (RMSNorm, MaxSim) | not planned (8 Nov 2026: only if an on-device application needs it) |
| 3 | tiled matmul with dequantisation inside (what every 4-bit engine is made of) | not built |
| 4 | attention as one kernel (flash-attention prefill) | not built |

MLX ships fused `rms_norm`, `rope`, `scaled_dot_product_attention` and quantised matmuls already. A first
kernel at rungs 2–4 will lose to them; the table must show by how much, then close the gap.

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
- Wall times here are microbenchmarks on a shared laptop. An exam-level claim (tok/s, verdict flips, peak
  memory on a champion) is taken in wilco under its rules, with this repo's commit hash stamped.
