# Literature, full-text read: GGUF Q4_0 against MLX 4-bit and 8-bit on GSM8K, behind lane gsm8k-quant (16 Dec 2026)

For the operator, who reads `their number | ours` for the inference track; used by the GPU night `lab-inf-gsm8k-quant-2-night`.
Nobody outside asked for this page: it is the Step 0 read of `lab-inf-gsm8k-quant-1-prep`, done before its prediction was
committed. Three papers, the three the brief names, no more.

**Rank rule** (as 16 Nov). [F] = body read: setup, n, metric as written, the table the number comes from. The PDFs were fetched
into `/tmp/lab-inf-gsm8k-quant-1-prep/papers/` (`curl -sL https://arxiv.org/pdf/<id>`, `pdftotext -layout`) and are not
committed. 2601.14277 was read line by line by the lane itself; 2610.31479 and 2604.18566 were read line by line by two
sub-agents of the lane (whole text files, every quote below re-matched in the text copy by line number). Every number below was
matched in the fetched text this session.

## 1. Sources and final rank

| # | source | rank | why |
|---|---|---|---|
| 1 | Kurt, "Which Quantization Should I Use? A Unified Evaluation of llama.cpp Quantization on Llama-3.1-8B-Instruct", arXiv 2601.14277v1, 11 Jan 2026 | **[F]** (whole text: §1–5, Tables 1–6, App. A, B) | the anchor: its Q4_0 GSM8K cell is what arm G reproduces |
| 2 | Yemets et al. (MacPaw), "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon", arXiv 2610.31479v1, 22 Oct 2026 | **[F]** (whole text, 2,065 lines; §2.4 and Table 18 in detail) | the closest published GGUF-against-MLX quality comparison found by the scope |
| 3 | Leitch (Ruxton AI), "Benchmarking System Dynamics AI Assistants: Cloud Versus Local Large Language Models on CLD Extraction and Discussion", arXiv 2604.18566v2, 21 Apr 2026 | **[F]** (whole text, 1,293 lines) | the only other arXiv hit for `abs:MLX AND abs:GGUF AND abs:quantization`; abstract-only before today |

## 2. Source table

| field | 2601.14277 (Kurt) | 2610.31479 (Yemets et al.) | 2604.18566 (Leitch) |
|---|---|---|---|
| setup | Llama-3.1-8B-Instruct converted to GGUF F16, 13 llama.cpp quantisations of that one file (`./llama-quantize <f16.gguf> <out.gguf> <SCHEME>`, §3.2). "a dual-socket CPU server with two Intel Xeon Platinum 8488C processors" (§3.1); "llama.cpp (commit b7600)" for quantisation, perplexity and throughput; "the EleutherAI evaluation harness lm_eval (v0.4.9.2) for downstream benchmark scoring"; "We used the default evaluation harness and llama.cpp configurations" (§3.1). "prompts were formatted using the default Llama-3.1-8B-Instruct chat template" (§3.1) | LFM2.5-8B-A1B (an MoE) only, in the quantisation section: "We evaluate weight-only post-training quantization of LFM2.5-8B-A1B" (l.1284). M2 Pro and M3 Ultra (and an RTX 4090 for GGUF); "llama.cpp for GGUF and MLX for both MLX-native and RTN/QuaRot configurations" (l.1295–1296). No llama.cpp, MLX or mlx-lm version; no RAM size; where the GGUF and MLX packs came from is not stated | Cloud models against local 397B–671B MoE packs (plus one "∼9B") on an "Apple Mac Studio (M3 Ultra, 512 GB unified memory, 2025)" (l.216), served by "LM Studio (v1.x) or mlx lm.server" (l.215). Levels: GGUF Q3, Q4_K_M, Q4_K_S, Q6_K, IQ4NL; MLX 3-, 4-, 6-bit. No versions; MLX pack source and group size not stated |
| n | GSM8K test, **not printed**; 1,319 from the dataset card (`openai/gsm8k`, config `main`, test). The printed standard error fits it: √(0.7566 × 0.2434 / 1,319) = 1.18 points | MMLU and IFBench, n not stated (the sub-agent's inference from the ±: about the full MMLU, about 300 IFBench items; unverified) | own CLD set, n = 53; the Discussion set's n not stated |
| metric as written | App. B: "EM (Exact Match), i.e. the percentage of problems where the model's final answer exactly matches the gold answer after extraction; FE (Flexible Extract) and SM (Strict Match) specify the extraction filter". Table 2 note: "GSM8K: flexible-extract". Table 6: "Scores are reported in percentage points (mean ± standard error)" | "All MMLU scores carry a 95% confidence interval of ±0.8 points, and all IFBench scores a 95% confidence interval of ±5.6 points" (l.1549); method not stated | "scored pass if and only if the extracted JSON matches the ground-truth on all required fields" (l.162); "no statistically meaningful confidence intervals can be derived" (l.472) |
| headline numbers (table) | Table 6, GSM8K FE / SM: **Q4_0 75.66 ± 1.18 / 18.95 ± 1.08**; F16 77.63 ± 1.15 / 24.64 ± 1.19; Q8_0 77.48 ± 1.15 / 23.50 ± 1.17; Q4_K_M 77.41 ± 1.15 / 14.48 ± 0.97; Q5_0 79.08 / 37.68; Q5_K_S 75.66 / 17.13 (Table 2 and Table 6) | Table 18, MMLU: GGUF BF16 55.9, Q8_0 55.7, Q4_K_M 54.2, Q4_0 54.0; MLX BF16 55.68, MLX-W8 55.71, MLX-W4 53.48, W4-affine 53.20 | Table 3: DeepSeek V3.2 Q4_K_M 70% and MLX-4bit 70% (at different decoding settings, Table 4); Qwen 3.5 397B Q4_K_M 64% vs MLX-6bit 62% |
| method details we would need to match | Task `gsm8k` v3, 5-shot (App. B: "GSM8K v3 (5-shot)"), chat template on. **Not in the paper:** which `lm_eval` model backend reached the GGUF, seeds, repeats, whether the five shots were one user turn or multi-turn, the context size, the llama.cpp sampling settings. One inference (ours, not the paper's): the same run scored HellaSwag and MMLU, which `lm_eval` scores by log-likelihood, and v0.4.9.2's `local-chat-completions` raises "Loglikelihood is not supported for chat completions" (`openai_completions.py`, read in the lane's venv), so at least those tasks went through a completions-style backend, not the chat endpoint arm G uses | Shots, prompt format, harness, temperature, max tokens and seeds: not stated (the sub-agent's grep for "lm-eval", "few-shot", "zero-shot" found only citations). The speed runs: "greedy (T = 0), with a 512-token limit, one warmup, and three measured repetitions" (l.1814) | seed 4242, one run per configuration (l.822); decoding sweep t ∈ {0, 0.1, 0.3}, best variation reported per model; mlx_lm.server "defaults to max tokens=512" (l.666) |
| released | The 14 GGUF files (`huggingface.co/uygarkurt/Llama-3.1-8B-Instruct-GGUF`); no per-question outputs, no evaluation log, no code (the repository holds model files and a README) | no code, no data, no per-item outputs | code branch on GitHub (l.880); CLD tests |
| comparable to our gsm8k-quant: | **yes for arm G**: same file (sha256 `f7ebc346…d153` checked this session), same task, harness version, shots, filter and metric; not the same machine, runtime or (unknown) backend. **no for M4 and M8**: the paper ran no MLX build | **no**: another model (MoE), other tasks (MMLU, IFBench), unknown pack source and settings; it shows only that on one model GGUF and MLX 4-bit land within about 1 MMLU point of each other and of their own BF16 | **no**: other models (397B+), its own 53-item task, single runs at different decoding settings per backend |

## 3. Comparison (the lane has no run yet; this is the frame the night reads)

| our arm (planned) | closest [F] number and n | how the setups differ | what we can claim / what we cannot |
|---|---|---|---|
| G: Kurt's Q4_0 file through Ollama 0.40.22 | Kurt Table 6, Q4_0 GSM8K FE 75.66 ± 1.18, n = 1,319 (card) | Xeon CPU and llama.cpp b7600 against an M1 Pro and Ollama 0.40.22's runner; an unnamed `lm_eval` backend against `local-chat-completions`; the paper's chat rendering unknown in detail, ours the packs' default template forced into Ollama by a Modelfile (the GGUF's own embedded template has the same sha256 `e10ca381…4b65` as the packs') | Can claim: whether the author's own file lands inside ±3.28 of 75.66 on this laptop under the source's grader. Cannot claim: that a miss is the runtime, the backend or the prompt; any one of them could be it |
| M4, M8: mlx-community packs through mlx-lm 0.31.3 | none at [F]. 2610.31479 Table 18 is the nearest shape (GGUF Q4_0 54.0, MLX-W4 53.48, MLX-W8 55.71 MMLU on LFM2.5-8B-A1B) | other model, other task, unknown settings | Can claim: our own paired M8 − M4 and G − M4 on 1,319 public questions. Cannot claim: that a published GSM8K number exists for either pack, or that Table 18's ordering predicts ours |

## 4. Open-question check

- **Does a published [F] result already answer this lane?** No. None of the three reports GGUF Q4_0 against MLX 4-bit and 8-bit packs
  of Llama-3.1-8B on GSM8K, per question or otherwise. 2610.31479 has no GSM8K result (its one GSM8K mention is a cited speed
  figure, l.378); 2604.18566 has no GSM8K and no Llama-3.1 (grep "gsm" and "llama.?3": no hit). So the prediction does not say
  `published (...)`; what the night adds is this model, a generation task, an 8-bit MLX row, per-question pairs and two sits.
- **Does the lane's design fall below what the [F] papers do?** On n and grader, no: it uses Kurt's n and grader. On the backend,
  the paper is silent and the brief fixes `local-chat-completions`; that choice is listed as a difference, not hidden. On repeats,
  the lane does more than all three (two byte-compared sits, a third where they differ).
- **Other open lanes of this lab** (`queues/labs.json` items with this cwd were not re-read for this file; the brief scopes this
  read to the three papers): not checked here.

## 5. What our pages may and may not claim

- **May:** set our G beside Kurt's 75.66 (Table 6, [F]) with both n, as "same file, same grader, another runtime and backend".
- **May:** quote 2610.31479 Table 18 as "on another model and task, GGUF and MLX 4-bit landed within about a point of each
  other", only as context, never as an expected value for ours.
- **May not:** call M4 or M8 "a reproduction" of anything: no paper ran them. Their rows are ours alone.
- **May not:** put 2604.18566's backend pairs beside ours: different models, a 53-item own task, one run each at different settings.
- **May not:** state which `lm_eval` backend Kurt used: the paper does not say. Our inference from the log-likelihood tasks is an
  inference and is labelled so wherever it appears.
