# vllm-metal

Lane 22 (`lab-inf-22-vllm-metal`), reader question C2: vLLM on this laptop through vllm-metal, on the exams the lab measured with
mlx-lm. Same verdicts? And what does a paged, batching server buy at 1, 2, 4 and 8 requests at once?

origin: {"kind": "repo", "url": "https://github.com/vllm-project/vllm-metal", "label": "vllm-metal README (read 25 Nov 2026): 'enables vLLM to run on Apple Silicon Macs using MLX as the primary compute backend'; 'Upstream vLLM supplies the API server, scheduler, and paged block manager; mlx_lm supplies the token-wise model layers'; requires macOS 15; pyproject v0.34.0 pins mlx==0.32.4 exactly"}

## Note of 4 Dec 2026, written before anything was installed or loaded (amendment of 27 Nov, operator decision `lab-inf-20-lit-serving-reanchor`, A)

The stub below is unchanged. This note re-anchors its load ranges on the one comparable row in
`docs/literature-2026-11-26.md` (lane 20, section 4) and adds an arm. Where this note and the stub differ, the note is the
prediction this lane is judged on. Where lane 20's read and the brief's amendment paragraph differ, the read wins. One such
difference: the brief puts the new `mlx_lm.server` arm "beside the in-venv mlx-lm control", but the read puts it "at the lab's
versions" (mlx 0.32.2 / mlx-lm 0.31.3, the lab env, no install). It is sat in the lab env, so its gap from the vLLM arm mixes the
server path with the MLX version (0.32.2 vs 0.32.4, mlx-lm 0.31.3 vs `4cfc647`). The report says this beside every L-mlx number.

**The anchor.** vLLM blog, 22 Sep 2026, M1 Pro 32 GB, Gemma 4 E4B 4-bit, vllm-metal v0.29.0, `vllm bench serve`, about 1,024 input and
128 output tokens per request: output throughput 18.9 → 23.8 tok/s from concurrency 1 to 8 (x1.26), mean TTFT 2.50 → 12.35 s (one
run, chart labels). What carries over: the chip (M1 Pro, the same memory bandwidth) and the engine family. What does not: the model
(E4B there, E2B here: fewer weight bytes per decode step), the memory (32 GB there, 16 GB here), the release (v0.29.0 there, v0.34.0
here) and the workload. Email-triage here is decode-heavy (lane 02 load 0: median 214 prompt tokens, median 284 generated, max 412),
the blog's is prefill-heavy (8:1). Batching shares the weight read of a decode step, not prefill compute, so I expect this workload to gain more
than the blog's x1.26. But the one M1 Pro row says this chip saturates early, so the stub's x1.8 to x3.5 at c=4 is lowered.

**Definitions (fixed now).**
- Closed loop, not Poisson: at concurrency c, c workers each take the next case from the 20 email-triage held-out cases until
  none are left (one round). Three rounds per level, so n = 60 requests per level. Before each level, one warm-up request, not counted.
- Throughput of a round = total completion tokens of its 20 requests / wall time from the first send to the last response. The
  level's throughput = the median of its three rounds (all three are kept). "c4/c1" = level throughput at 4 / level throughput at 1.
- Latency = end-to-end seconds per request (send to last byte), client-side; p50 and p95 by nearest rank over the level's 60
  requests (p95 = the 57th of 60 sorted values). TTFT = client-side time to the first streamed chunk that carries text (thinking
  included). The load client streams (`stream_options.include_usage`), so completion tokens come from the server's usage block.
- Requests are byte-identical to what wilco assembles for each case (system prompt and messages captured from wilco at the pin),
  temperature 0, wilco's `max_tokens` for email-triage (2048). vLLM prefix caching off. `mlx_lm.server`'s prompt cache: recorded as it
  is (it cannot be turned off by a flag I know of; the report says what the log shows).
- S1 vs C "single-stream rate": wilco's adapter does not stream, so both arms are compared on the same quantity: end-to-end tok/s
  = completion tokens of all calls / sum of call wall seconds (prefill and, for S1, HTTP included). C also posts mlx's own gen tok/s.
- Memory of a server arm = the server process's peak resident footprint (macOS `footprint`/RSS) plus the pool line from its log. It
  is not the same quantity as the lab's `mx.get_peak_memory()` and is never set beside it as if it were.

**Arms.** S1, C and L as in the stub, plus **L-mlx**: `mlx_lm.server` (mlx-lm 0.31.3, lab env, `BatchGenerator`, defaults) on the same
load table, so that "what does a paged, batching server buy" is measured against a server that already batches, not only against
one request at a time. L-mlx sits no verdicts.

**Re-anchored numbers (unsure; these replace the stub's load line).**
- vLLM L: throughput c2/c1 x1.1 to x1.7; **c4/c1 x1.2 to x2.2, point x1.6, P(≥ x2.0) = 0.25**; c8/c4 under x1.30 (the stub's
  "c=8 gains under 30% over 4" kept). p95 latency c4/c1 x1.6 to x3.5 (in a closed loop, latency grows about as c / (throughput ratio):
  4 / 1.6 = 2.5). TTFT p95 at c8 above 3× c1's.
- **So I predict the decider's flip (1) does not fire**: it needs c4/c1 ≥ x2 AND p95 c4/c1 < x2 together, and in a closed loop at
  c=4 the second needs the first well above x2. P(flip 1 fires) = 0.1.
- L-mlx: c1 throughput within ±20% of vLLM's c1; c4/c1 x1.2 to x2.5; vLLM c4 throughput / L-mlx c4 throughput 0.75 to 1.33 (no
  clear win at short, similar-length prompts; the blog's +143% `mlx_lm` penalty came from one long prompt in the batch, which this
  set does not have).
- Bytes under load (not verdicts; lane 16's row): at c4, 15 to 60 of 60 vLLM responses differ in content bytes from the same case's
  c1 response (hash per request recorded; unsure).
- S1 vs C, C vs lane 02 load 0, S1 single-stream rate: as the stub, unchanged (verdicts ≥ 80 of 83 equal; C within ±4 held-out of
  lane 02's 23/55; S1/C rate 0.7 to 1.1). Lane 21 found the OS upgrade moved no token count on the default path, so lane 02's rows are
  the comparison for C.
- Thinking: whether vLLM returns Gemma's thought in a separate field or strips it is unsure. The gate decides how the S1 adapter
  applies `split_thinking`, before any of the 83 cases is sat. A gate that shows S1 and C prompt-token counts differ on the same
  case stops the lane before S1 (the template path differs; a verdict diff would be confounded).
- Model B (`gemma-4-e4b-it-8bit`): gated as the stub says, with the read's rule: set `--kv-cache-memory-bytes` explicitly and sit B
  only if weights + pool + sidecar stay under 11.45 GB planned and its gate grows swap by under 2 GB. Unsure. If Model A's arms
  leave no time in the window, B is not sat and the report says so.

**Flip (2)** (vLLM named as used): fires if the gate passes and one full arm (S1, 83 cases) is sat end to end. P = 0.7.

> # vllm-metal
> Written 25 Nov 2026 by the scope job, before the upgrade, before anything was installed. Reader question C2. Origin: the object in
> the brief.
> ## Prediction
> **Arms.** Model A `mlx-community/gemma-4-e2b-it-4bit` (vllm-metal's listed Gemma 4 checkpoint; lab lane 02:
> `results/dense-gemma-4-e2b-it-4bit.json`, held-out 14 · 7 · 2 = 23/55, 69.2 gen tok/s, peak 3.71 GB). Model B
> `mlx-community/gemma-4-e4b-it-8bit` (the champion, 41/55, 29.3 tok/s, peak 9.18 GB) only if the memory gate passes with the KV pool.
> (S1) the vLLM OpenAI server at concurrency 1 over the 83 cases, temperature 0, the lab's prompts, graded by wilco as the lab grades.
> (C) control: plain mlx-lm in the same venv, same cases. (L) load: the 20 email-triage held-out cases sent at concurrency 1, 2, 4
> and 8, three rounds each, recording per request time to first token, end-to-end latency and tokens, and the run's total output
> tokens per second.
> **Numbers (unsure).** S1 vs C: verdicts identical on at least 80 of 83 (temperature 0, but a paged attention kernel is not the plain
> path's arithmetic: LESSONS "spec" row). C vs lane 02 / lane 21: within the ±4 floor (another MLX version). S1 single-stream gen tok/s
> 0.7 to 1.1 times C's. Load: throughput at concurrency 4 is 1.8 to 3.5 times concurrency 1; p95 latency at 4 is 1.2 to 2.5 times
> concurrency 1's; concurrency 8 gains under 30% over 4 (one M1 Pro GPU saturates). Model B: the memory gate fails with any useful KV
> pool on 16 GB (unsure).
> **Kills.** (1) vllm-metal does not serve Model A to one request after install: the post is the failure with its log, nothing else.
> (2) S1 and C differ on more than 3 of 83 verdicts: no throughput number is posted as "the same exam faster"; the post is the moved
> cases and the load table labelled "verdicts not equal".
> **What this cannot say.** Anything about vLLM on CUDA or ROCm (lab-inf-07-rented-box, held by the operator on 16 Nov), SGLang, a
> larger Mac, or Ollama, which the studio flows run on. One laptop, one vllm-metal release.
> ## Mechanism
> Continuous batching shares each decode step's weight reads across requests, so on a bandwidth-bound laptop GPU several streams cost
> little more than one until compute or the KV pool runs out; the paged pool is what lets the batch grow without copying caches.

## Prediction

The note and the quoted stub above, together. Kills as the stub: (1) no Model A answer to one request after install; (2) S1 and C
differ on more than 3 of 83 verdicts.

## Mechanism

As the stub. Added by the note: on a decode-heavy workload with short prompts, a batch shares weight reads, so the gain is
bounded by how early the M1 Pro's GPU turns compute- or scheduling-bound. The one M1 Pro row (x1.26 at c=8, prefill-heavy) says
early. A server that already batches (`mlx_lm.server`) gets most of that gain without paging. The paged pool matters when
caches must grow without copying, which 20 short requests on a 2B model barely exercise.
