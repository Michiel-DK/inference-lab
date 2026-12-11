# Literature, full-text read: speculative decoding with no draft model, behind lane 23 (9 Dec 2026)

For the inference lab's speculative-decoding card and reader question C5. Nobody outside asked for this page; it is the Step 0
read of lane 23 (`lab-inf-23-ngram-spec`), done before its prediction was committed. Companion to
[`literature-2026-11-26.md`](literature-2026-11-26.md) (lane 20, the serving sources), which it does not change. One paper.

**Rank rule** (as 16 Nov). [F] = body read: setup, n, metric as written, the table the number comes from. The PDF was fetched
into `/tmp/lab-inf-23-ngram-spec/` (`curl -sL https://arxiv.org/pdf/2612.01605`, `pdftotext`) and is not committed. Every number
below was matched in the fetched text this session.

## 1. Source and final rank

| # | source | rank | why |
|---|---|---|---|
| 1 | Staruch and Graliński, "Prompt-Based Speculative Decoding for Grammatical Error Correction", arXiv 2612.01605v1, 1 Dec 2026 (Adam Mickiewicz University) | **[F]** (body, Tables 1–7, Appendix A read) | the origin object of lane 23; the only paper the brief names |

## 2. Source table

| field | 2612.01605 |
|---|---|
| setup | One NVIDIA A100 80GB, vLLM 0.24.0 (`vllm serve` + `vllm bench serve`, §4.1, App. A), greedy decoding, thinking disabled. Targets: fine-tuned `gemma-4-12b-it` and fine-tuned `Qwen3-8B`; draft-model baseline: fine-tuned `Qwen3-0.6B` drafting for Qwen3-8B (§4.3). Task: document-level grammatical error correction (the output is the corrected input, nothing else) |
| n | Three MultiGEC-2025 dev sets: UA-GEC 1000 docs (uk), Falko-MERLIN 530 (de), Write & Improve 2024 1000 (en) (Table 1). Mean source length 172–387 tokens (Gemma tokenizer) |
| metric as written | "throughput, i.e. the number of output tokens generated per second, as the main metric, and the acceptance rate as supplementary information" (§4.1); speedup = "the output-token throughput ratio, mean over runs" (Table 3 caption); every configuration run twice, std "below 1% in most cases (never higher than 2%)". Batch size = "the maximum number of examples processed at once (the concurrency cap)" |
| sweep | k (speculative tokens) 5 to 30; minimum n-gram length 1 to 3; batch 1 to 128 (§4.1) |
| headline numbers | Best speedup at batch 1: 12.24× (Qwen3-8B, UA-GEC), 8.95× (Gemma4-12B, UA-GEC); mean over the six model/dataset pairs 6.46× at b=1, 1.52× at b=128 (Table 3). N-gram (vLLM's built-in, earliest match) acceptance 42.6 / 54.7 / 60.2 % at min n = 1 / 2 / 3, speedup at b=1 4.70 / 4.14 / 3.56× (Table 4, averaged over both models, all datasets, all k). PAN-SD 49.7 / 59.3 / 63.1 %, 5.10 / 4.21 / 3.59× (Table 4). Draft model: "slower than autoregressive decoding in 53" of 60 configurations, "never exceeds it by more than 9%" (§5.3, Table 5); at b=1, k=5 the draft model's speedup is 0.87 (UA-GEC), 0.72 (Falko-MERLIN), 0.78 (W&I) against PAN-SD's 4.12 / 2.19 / 2.97 (Table 5). Speedup tracks the model's edit rate: largest on UA-GEC (2.5–4.3 % of tokens rewritten), smallest on Falko-MERLIN (21.5–24.3 %) (§5.1, Table 2) |
| mechanism the authors give | "Each decoding step requires k sequential draft-model forward passes, and at batch size 1 these are dominated by fixed per-step overhead rather than by draft-model size" (§5.3). Mean accepted length is bounded by the break spacing 1/e (output tokens per token the model writes itself): Falko-MERLIN 1/e 5.9–6.9, accepted length 3.4–5.7 at k 5–30; UA-GEC 1/e 29–50, accepted 5.3–19.3 (Table 7) |
| method details we would need to match | vLLM's n-gram searches "both input and output, s = x∥o" and selects the earliest of the longest matches (§3.2, eq. 3). PAN-SD (§3.3) searches the input only and breaks ties among equally long matches by nearness to an estimated source position p̂ = c + min(t, n − c) (c = instruction-prefix length, t = tokens generated, n = input length), i.e. it assumes the output walks through the source text monotonically. Fine-tuned models; prompts in App. A |
| comparable to our lane 23: no, because | A100 (compute-rich, HBM) not a 16 GB M1 Pro under MLX; 8–12B fine-tuned models, not a 2B 4-bit instruct model; GEC (output ≈ input) not the lab's exams (JSON extraction, triage labels, prose recaps); thinking off there, on here (lane 22's setting); k up to 30 there, 3 and 5 here; vLLM 0.24.0 CUDA kernels there, vllm-metal 0.34.0's own copy of the matcher here |

## 3. What PAN-SD does that vLLM's proposer (and so this lane) does not

The installed proposer is `vllm_metal/v1/ngram_proposer.py` over `vllm_metal/v1/ngram_matcher.py` ("Adapted from vLLM v0.33.0
`vllm/v1/spec_decode/ngram_proposer.py` ... The KMP kernel is unchanged"). It matches the longest suffix n-gram (length in
`[prompt_lookup_min, prompt_lookup_max]`) over the request's whole committed history (prompt and output so far, thinking tokens
included) and keeps "the target n-gram of the earliest position in the original tokens". That is the paper's N-gram arm (§3.2), not
PAN-SD: there is no source-position estimate, no input-only search, no nearest-match tie-break. vllm-metal adds one thing the paper
does not describe: a per-request miss streak; after 8 consecutive misses the request is not drafted for 8 steps
(`_MAX_CONSECUTIVE_MISSES = 8`, `_COOLDOWN_STEPS = 8`). So the lane's prediction may not claim anything about PAN-SD, and the
paper's PAN-SD rows (Tables 5–7) are not a bar for our number; its N-gram row (Table 4) is the closer one, and only in kind.

## 4. Comparison with our finished runs

| our run | our number, n | closest [F] number, n | how the setups differ | may claim / may not claim |
|---|---|---|---|---|
| lane 06 `spec-gemma-4-e4b-it-4bit-e2b-k3` (draft-model speculation, mlx-lm, e2b drafting for e4b, k=3) | ×0.494 tok/s vs control, acceptance 0.625, 83 cases (LESSONS "spec" row) | draft model slower than autoregressive in 53 of 60 configurations, ×0.72–0.87 at b=1, k=5 (Table 5) | A100 vs M1 Pro; fine-tuned Qwen3 0.6B→8B vs stock Gemma e2b→e4b; GEC vs the lab's exams; vLLM vs mlx-lm | May say: a draft model lost at batch 1 both there and here, and both name per-step overhead rather than draft quality. May not say: our ×0.49 "matches" their figure (different hardware, task, model, engine) |
| lane 22 `vllm-metal-s1-gemma-4-e2b-it-4bit` (no speculation) | 42.6 gen tok/s end to end, 83 cases | none (the paper reports ratios to its own autoregressive run, not absolute tok/s on comparable hardware) | — | Nothing beside it |

## 5. Open-question check

- **Lane 23 (`lab-inf-23-ngram-spec`, queued, this read).** Does an [F] result already answer it? No: the paper measures n-gram
  speculation on an A100 with an output that copies its input; nothing on Apple silicon, on MLX, or on outputs that copy only
  spans (names, fields, amounts) of the input. Its design against the paper: the paper sweeps k from 5 to 30 and min n from 1 to 3
  and runs each configuration twice; the lane sits k=3 (and k=5) with min n=2, once. That is below the paper's sweep, but the lane's
  question is the verdict-preserving end-to-end ratio on the lab's exams at the default-sized setting, not the best k; Table 7's
  bound (accepted length ≤ 1/e) says a larger k pays only where copy runs are long, which on these exams (short JSON fields
  between free text) the lane's own acceptance counter will show. No change proposed to the brief.
- Draft-model speculation (lane 06): answered here already (killed); the paper's Table 5 is consistent with it in kind.

## 6. What our pages may and may not claim

- May: "a 2026 GEC study on an A100 found n-gram drafting up to 12.24× at batch 1 and a draft model slower than plain decoding in
  53 of 60 configurations; its outputs copy the input almost whole" (2612.01605 [F], Tables 3 and 5).
- May not: any speedup of ours "in line with" 12.24×, or with Table 4's ×3.6–4.7 (task and hardware differ); anything about PAN-SD
  (not run); "lossless" for our path without our own verdict comparison (the paper itself notes F0.5 moved by up to 0.15 points
  under batch-dependent non-determinism, footnote 2; lane 06 found the 4-wide verify is not the single-token path's arithmetic).

## 7. Not verified

The paper's released code (github.com/richardxoldman/gec-speculative-decoding) was not opened. Liu et al. (2026), which the paper
cites for "the benefit of SD is fragile, diminishing as serving batch size grows", was not read; the lane's prediction cites JS²
(2611.38629) for the same point only from the brief, at [A].
