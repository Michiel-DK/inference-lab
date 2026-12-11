# Showcase

The post: one headline number with its spread, what was refused, the reopen threshold, and how to re-derive it
(`python3 -m lab check <results file>`).

## Lane 24 divergence-vs-exam: does Fireworks' divergence measure see what the exam sees? (10 Dec 2026)

**What this is, and is not.** A laptop version of Fireworks' way to judge a quantised pack ("How Fireworks evaluates quantization
precisely and interpretably", 1 Aug 2024, read in full in `docs/literature-2026-11-24.md`, source 6). The 16-bit pack generates, and
each quantised pack is then forced along the 16-bit pack's own tokens. Here that is done on `gemma-4-e2b-it` (bf16 as the reference,
then the 8-bit and 4-bit mlx-community packs) over the lab's 83 cases, and set against the exam verdicts already committed for those
packs. It covers generated positions only (no prefill), one model family and one machine. The log-probabilities are bfloat16, as
mlx-lm returns them on these packs (`gate.json`), and the divergence is computed on those exact values. About 91 % of the positions
are not answer tokens, mostly thinking (answer 5,388 of 57,639), so a mean set beside Fireworks' line covers a different mix of positions from theirs. It does not say which pack is better: a
distance has no direction, and the exam puts the 8-bit above its own reference. Prediction committed first:
`predictions/divergence-vs-exam.md` (`603302c`).

**Names.** *Divergence* is KL(reference ‖ pack) in nats at a generated position, over the reference's top 16 tokens with both sides
renormalised. Fireworks do not state the direction; this one is ours. *Rejection* means the pack's top token is not the reference's
token. *Verdict differs* means the exam's pass or fail for a case differs between two packs in the committed results, load 0. It is
not Dutta et al.'s "flips", which count correct → incorrect only.

**Headline.** Per pack, the measure orders the packs as the bit widths say. Mean divergence over 57,639 generated positions is
**0.00226** for the 8-bit and **0.173** for the 4-bit, 76.5 times as far. Fireworks' line, in their words: "we generally see that KL
divergence of < 0.007 results in high-quality deployments". That is a rule of thumb with no table behind it, and it is not a pass
mark here. The 8-bit sits under it, yet **7 of 83 verdicts differ** between it and its 16-bit reference. Per case, the measure does
not tell which cases' verdicts differ. Each AUC below is the per-case mean divergence used as a score for "verdict differs", with a
95 % bootstrap interval (10,000 resamples of cases, seed 24):

| comparison (along the 16-bit path) | verdicts differ | mean divergence | rejection rate | AUC, all positions | AUC, answer positions only | AUC, count of rejections |
|---|---|---|---|---|---|---|
| 8-bit against 16-bit | 7 (6 fail → pass, 1 pass → fail) | 0.00226 | 1.01 % | **0.419** [0.225, 0.607] | 0.314 [0.156, 0.484] | 0.531 [0.314, 0.747] |
| 4-bit against 16-bit | 11 (1 fail → pass, 10 pass → fail) | 0.173 | 8.59 % | **0.513** [0.318, 0.703] | 0.583 [0.429, 0.735] | 0.574 [0.411, 0.732] |
| 4-bit against 8-bit (the 8-bit's top 16) | 16 (15 fail → pass, 1 pass → fail) | 0.174 | 8.64 % | **0.521** [0.348, 0.692] | 0.441 [0.280, 0.611] | 0.552 [0.404, 0.695] |

Every interval in the main column contains 0.5. The 7 cases where the 8-bit's verdict differs from the 16-bit's rank 17, 40, 43, 46,
50, 61 and 80 of 83 by divergence. The answer-only interval for the 8-bit (upper end 0.484) is one of nine secondary intervals,
chosen with no prior reason, and is not a finding. The median position is near zero for every pack (8-bit 5e-9, 4-bit 1.7e-6
nats), so a pack's mean comes from a minority of positions. Only one case (8-bit, `email-triage/newsletter-substack`) has no
rejection at all; its verdict does not differ, as it cannot. For the 4-bit, no case is free of rejections.

**Checks.** Arm R (the bf16 load with the top 16 recorded) reproduced lane 04 exactly: 0 of 83 verdicts moved, per-call token counts
identical on 83 of 83, held-out 28/55. Gate (a): the bf16 pack forced over its own tokens returned the generation-time
log-probability vector bit for bit at 231 of 231 positions (`mx.array_equal`) on the smoke train case (one prefill chunk, every
position under 512). After the arms, the same check on the longest call (8,935 prompt tokens, 5 prefill chunks, 934 positions, all
past 512; `scripts/lane24_longcheck.py`, `longcheck.json`) matched argmax, top-16 ids and top-16 bits on 934 of 934. Kill 2's floor
is therefore 0. The forced arms run the library's own step-by-step generation loop with a fixed sampler, not lane 18's chunked
teacher-forced pass, which mismatched at 0.56 % of positions. Every forced call yielded exactly R's tokens.
Gate (b): peak 10.40 GB on the longest case. No kill fired. The 4-bit is the farther pack, so kill 3 did not fire either.

**Decider (admission of a new local pack).** It flips only on AUC ≥ 0.80 with a lower bound above 0.60 for the 4-bit against both
the 16-bit and the 8-bit, with the 8-bit's AUC above 0.5. All three conditions fail, so **it does not flip**. A new pack still sits
the exam. Divergence is posted beside the exam as a description, never as a gate. Read for a pack, the number ranked the 4-bit far
from the reference and the 8-bit near it. It did not say which answers move, and an 8-bit under Fireworks' line still changed 7 of
83 verdicts on these exams.

**Prediction against result.** Held: R's verdicts and token counts, both packs' mean divergence (8-bit 0.0005 to 0.006, 4-bit 0.03
to 0.25), the ratio of at least 10, the 8-bit under the line and the 4-bit over it, both rejection rates (0.5 to 3 %, 6 to 20 %),
cases with no rejection (8-bit 1, band 0 to 10; 4-bit 0, band 0 to 2), and no decider flip. Refuted: all three per-case AUCs fall
below their bands (0.513 and 0.521 against 0.55 to 0.75; 0.419 against 0.45 to 0.70). The "loose" link the mechanism expected is not
seen at all at this n.

**What was not run.** Prefill positions. A 16-bit reference for the e4b, which does not fit this machine. GGUF packs under Ollama.
Fireworks' own quantisation levels. No re-sit of the quantised packs: their verdicts are the committed ones, which lanes 10 and 18
showed are reproducible on this path.

Re-derive (every number in this section and the LESSONS row):
```sh
python3 scripts/lane24_rows.py --check                                       # stdlib; rows + committed results -> posted.json; exit 1 on drift
python3 -m lab check results/divergence-vs-exam-ref-bf16.json   # arm R: held-out 28/55
```

## Lane 23 ngram-spec: speculative decoding with no draft model, under vllm-metal (10 Dec 2026)

**Who this is for.** The inference lab's speculative-decoding card and reader question C5 ("does the trick everyone talks
about hold?"). Lane 06 turned speculation off on this laptop for a draft model. This lane covers the case with no draft
model: vLLM's built-in `ngram` proposer drafts from the prompt and the output so far, and reads no extra weights. Origin:
arXiv 2612.01605 (prompt-based speculative decoding for GEC, 12.24× at batch 1 on an A100; read at [F] in
`docs/literature-2026-12-09.md`). Its PAN-SD tie-break is not in vLLM's proposer, so nothing here is about PAN-SD.

**Protocol.**
- **Prediction first.** `predictions/ngram-spec.md` was committed (`b815a37`) before any model was loaded.
- **Arm N.** Model A `mlx-community/gemma-4-e2b-it-4bit` on lane 22's server. Setup:
  - vllm-metal 0.34.0 and mlx 0.32.4, in `~/.venvs/lab-inf-22`, with nothing installed;
  - `--speculative-config {"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}`;
  - concurrency 1, temperature 0, all 83 cases, graded by wilco at pin `62fcd449`.
- **Baseline.** Lane 22's committed S1: the same server, the same command, speculation off.
- **Bracket.** The same 6 train cases with speculation off, sat before N (b0) and after it (b1), to show the server's
  state and today's machine.
- **N5 was not sat.** The prediction sits it only if N does not kill, and kill 3 fired.

**Headline.**
- **Kill 3 fired. On this laptop, n-gram drafting is exact but not faster.**
- **Speed.** N runs at **39.97 gen tok/s against S1's 42.57 (×0.939)**, and it is below 1.0 on all three exams.
- **Verdicts and bytes.** 0 of 83 verdicts moved, and every answer is byte-identical to S1 (83 of 83).
- **Drafting.** Acceptance is 0.503: 16,525 of 32,850 drafted tokens were kept, with a mean acceptance length of 2.51.
- **Memory.** Peak server-group RSS was 4846.4 MB (×0.968 of S1), with swap +0.

| exam | N/S1 gen tok/s | verdicts moved vs S1 |
|---|---|---|
| call-fields | ×0.964 | 0 |
| email-triage | ×0.969 | 0 |
| recap | ×0.886 | 0 |
| **all 83** | **×0.939** | **0** (bytes equal on 83) |

**What the bracket says.**
- **The machine.** b0 ran at ×0.962 of S1 and b1 at ×0.972, and b1/b0 is ×1.01 with 0 moves. So the laptop was a few
  percent slower than on lane 22's day, and the server did not drift across N.
- **Against the same-day control.** On the bracket's 6 cases, N is ×0.991 of b0, so it stays below 1.0.

**Where the speed goes (post-hoc, not pre-registered).**
- **The scheduling switch.** vllm-metal forces synchronous scheduling whenever speculation is on ("Speculative decoding on
  Metal requires synchronous scheduling; disabled async_scheduling"). S1 ran async.
- **The probe.** bs is the same 6 cases with speculation off and `--no-async-scheduling`. It ran at ×0.859 of S1.
- **What it shows.** On those cases, N is ×1.11 of bs. Drafting gains about 11% over plain synchronous decoding, and the
  forced switch costs about as much. The N/S1 ratio is the pre-registered number, and it is what an operator gets by
  turning n-gram on.

**What this cannot say.**
- It says nothing about a draft model (lane 06), the paper's GEC task or PAN-SD, or mlx-lm's own prompt lookup.
- It covers concurrency 1 only, one laptop, one vllm-metal release and one model.
- The KV commit probe refused three starts on 9 Dec and two on 10 Dec, before any request. Machine memory caused it,
  with speculation on and off alike. The logs are under `docs/probes/ngram-spec/*-kv-probe.log`.

**Re-derive.**
```sh
python3 -m lab check results/ngram-spec-gate-n-gemma-4-e2b-it-4bit.json
python3 -m lab check results/ngram-spec-n-gemma-4-e2b-it-4bit.json
python3 scripts/lane23_rows.py --check      # every number above, the bracket and the post-hoc bs included
```

**Reopen threshold.**
- **Async scheduling.** A vllm-metal release that keeps async scheduling with speculation on: the post-hoc ×1.11 would
  then be the gain to test.
- **The proposer.** A proposer that searches the input only and breaks ties by position, as PAN-SD does.
- **The workload.** A flow whose answers copy far more of the prompt than these exams do (acceptance well above 0.503).

## Lane 07 rented-box: one rented GPU against the laptop, the same three exams (8 Dec 2026)

**Who this is for.** The operator, deciding whether the offer's "local first" text names one rented GPU as the step up for a
client who outgrows a laptop-class machine, or keeps "local only" and states what the box cost (reader question B5). Private
level: it lands in this working repo only. Prediction committed first: `predictions/rented-box.md`, amendment of 8 Dec
(`f625d3d`), written before any paid call.

**The box.** Modal, one Nvidia L4 (24 GB), `cpu=4`, 16 GiB memory, vLLM `0.34.0` behind Modal's web endpoint (`@modal.web_server`,
proxy auth). This replaces "Terraform or the provider's CLI" from the 16 Nov brief. The day's rates (`modal billing rates`, 8 Dec)
give **$1.0572 per container-hour** (the L4 plus 4 cores and 16 GiB). Euros at the ECB reference rate of 8 Dec, 1 EUR = 1.0846 USD.
The model is `google/gemma-4-E4B-it@fee6332c`, the revision the laptop's mlx packs were converted from. The tokenizer and chat
template are byte-identical to the laptop pack's, and all 83 prompts tokenise identically on both (83 of 83 first-call
prompt-token counts equal on each arm). vLLM cannot load the mlx 8-bit pack, so there are two arms, each counted apart:
- **F**, fp8: vLLM online W8A8 FP8, the nearest build to the laptop's 8-bit champion;
- **B**, bf16: the unquantised source.

The laptop row is `results/champion-e4b-8bit.json`, load 0: held-out 41/55, p95 56.73 s per task, mean 22.882 s per case.
Timing is one warm container at concurrency 1, with warm-up requests sent before the clock starts. Case walls are the client's
clock and include the network round trip, 0.41–0.6 s per call to Modal's us-east endpoint.

**Headline: local only, as predicted.** None of the decider's three conditions holds on either arm:

| at concurrency 1, 83 cases, one sitting | laptop champion (mlx 8-bit) | F (fp8) | B (bf16) |
|---|---|---|---|
| held-out email · call · recap = /55 | 16 · 13 · 12 = 41 | 16 · 9 · 11 = 36 | 16 · 14 · 12 = 42 |
| verdicts moved vs laptop (of 83; decider bound ≤ 3) | — | 7 (6 pass→fail, 1 fail→pass) | 7 (4 fail→pass, 3 pass→fail) |
| p95 per task, s (decider: ≤ half the laptop's) | 56.73 | 39.23 (0.692×) | 59.53 (1.049×) |
| p50 · mean per case, s | 18.11 · 22.882 | 12.93 · 15.243 | 19.02 · 23.076 |
| end-to-end gen tok/s (gen tokens / call wall, the same quantity on all three) | 25.2 | 36.51 | 24.61 |
| cost per 1,000 cases (decider: < €1) | lane 19's row | $4.48 = €4.13 | $6.78 = €6.25 |
| wilco error-bucket rows | 0 | 0 | 0 |

Kill 4 applies: **verdicts not equal**, so no row is called faster or cheaper than the laptop. F and B differ from each other on
6 of 83 cases, every one a case that B passes and F fails (fail→pass from F to B: 6), mostly call-fields. The timing ratios
below are measured quantities under that label, not a claim that either build is the faster way to sit these exams.

**Ceiling first (protocol rule 1).** Memory bandwidth was measured on the card before vLLM loaded: a 1 GiB device-to-device
copy, median 233.2 GB/s over 11 container starts. Bytes per decode token come from the safetensors header
(`docs/probes/rented-box/bytes-per-token.json`): 9.40 GB in bf16, 5.40 GB in fp8. The ceilings are therefore **43.2 tok/s for
fp8 and 24.8 for bf16**. **Bracket (rule 2):** 6 samples each of one fixed request, recap `long-day-train-3`. fp8 control 37.83,
bf16 candidate 25.33, fp8 control 37.99 decode tok/s (medians). The controls' spread is 0.16, so the difference is shown: bf16 is
0.668× fp8. As a share of the ceiling: fp8 0.876 and 0.879, **bf16 1.021**. A share above 1 means the ceiling is too low, not
that bf16 beats physics. A copy test moves read and write bytes, and a decode stream mostly reads, so the copy figure understates
the read bandwidth decode can use. The shares are an upper bound, and the method needs a read-only probe next time.

**Added arm: Superfluid (servers under load, from the radar's list of 3 Dec).** fp8 only, after both exams were graded. The 8 email-triage
held-out cases first by id, closed loop, 6 rounds per level, with a c = 1 control before and after. This is timing only, not
graded.

| level | c = 1 (before) | c = 2 | c = 4 | c = 8 | c = 1 (after) |
|---|---|---|---|---|---|
| throughput, tok/s (median of 6 rounds) | 35.2 | 69.0 | 110.3 | 212.1 | 35.4 |
| e2e p95 per request, s | 10.8 | | | 10.4 | 10.78 |
| $ per 1,000 email-triage cases | 2.499 | | 0.724 (€0.67) | 0.381 (€0.35) | |
| answers differing from c = 1 round 0 (of 48) | 0 | 5 | 2 | 0 | 0 |

c8/c1 is **6.01×**. The two c = 1 controls are 0.2 tok/s apart. Per-request latency did not grow up to c = 8, so the card is far
from busy at one stream. **Only batching takes the €1 line**, and only on one exam: email-triage on fp8 at c = 4 or 8. That is the
arm whose verdicts are not equal to the laptop's. The decider names concurrency 1, so this does not flip it. It is a question for
the operator.

**What the lane cost.** Metered **$2.38**, billed **$0.00**: inside Modal's included $30, and under the $4.00 stop of the $5 cap.
The last read is in `docs/probes/rented-box/billing-after.txt`. Its report rows sum to $2.37; a first read a minute after the
last stop said $2.46. The ledger's conservative client tally was $2.655. The card was started 11 times
(`docs/probes/rented-box/starts.json`, one bandwidth probe per start). 4 starts served, 3 failed in vLLM, and 4 were restarts
Modal made for queued health polls, which I stopped (`start-failures.md`):
- one fp8 failure: flashinfer's sampler JIT-build failed against the pip nvcc;
- two bf16 failures: no KV room on 24 GB, first at vLLM's defaults, then with 8 sequences.

Cold starts measured: 275.2, 148.0 and 179.6 s (container, bandwidth probe, weights from a Volume, torch.compile). Control 2 and
the load arm ran on a fresh fp8 container: the one from the third cold start scaled down after its idle window, and the
bracket's uncounted first request absorbed the new start. Teardown:
apps stopped, no container, the Volume and the proxy token deleted (`docs/probes/rented-box/teardown.txt`).

**What was refused or not shown.**
- No bf16 row under load, so the arm whose verdicts beat the laptop has no batched cost line. Estimating one would be a
  modelled number.
- No 4-bit build on the card (no AWQ/GPTQ e4b checked) and no Qwen3-14B: both are void under the cap.
- No energy: there is no package meter on a rented card.
- B started with `--max-num-seqs 8 --kv-cache-memory-bytes 2147483648`; F kept vLLM's defaults. That changes nothing at
  concurrency 1, but it is not byte-for-byte the same server command.
- One sitting per arm: wilco's majority-of-three was not sat on the card.
- The laptop's network-free in-process walls are set beside client walls that include 0.41–0.6 s per call of internet.
- The 5.40 GB fp8 byte count assumes vLLM leaves the tied embedding / LM head in bf16 (the weight size vLLM logged at load is consistent with
  it, not proof). The laptop's mlx decode rate, 29.3 tok/s, is a different quantity from the end-to-end rates in the table.

**Reopen when** a provider price change moves the cost per 1,000 cases by a quarter (the brief's threshold), or the operator
names a batched decider.

**Re-derive.** `python3 -m lab check results/rented-box-fp8.json` and `results/rented-box-bf16.json` (exit 0), and
`python3 scripts/lane07_rows.py --check`. The second re-derives every number in this section from the committed results, probe
files, rates and ECB file, and requires each posted number to appear here.

## Lane 19 cost-per-correct: at what review cost per miss does a hosted model cost less than the laptop, and is the gap real? (30 Nov 2026)

**Who this is for.** The operator, choosing which model a flow-studio quote names for a triage or field-extraction step (reader
question B5). No model was loaded or called and no key was used: the lane reads the committed hosted and local results and a
committed table of public list prices (`docs/probes/cost-per-correct/prices.tsv`). Prediction committed first: `predictions/cost-per-correct.md` (`1bf2048`), with the 27 and 30 Nov amendments
from the full literature read (`docs/literature-2026-11-26-early-exit-cost.md`, section 4).

**The quantity.** r* = the review cost per miss above which the hosted model costs less **in total** (local cost left unpriced). It
is `hosted dollars for the exam / Δpass`, an upper bound on the true crossover because the laptop's electricity is not metered here.
It is not a cost per correct answer; that crossover is `r* · P_local / N`, lower, and shown in the table. The €30 an hour review rate
(€0.50 per miss = one minute) is our assumption, not a client figure; dollars and euros are compared at parity (the live rate is not checked).

<!-- lane19:table.json begin -->
**Headline.** The price never decides: every r* that exists is at most **$0.44** (Opus against the champion, call-fields), and **$0.02 or less on email** (decided by construction by the metered prices). The gap does.
Against the best local row (the calib4 QAT pack, 17 · 14 · 12), **no hosted email or call gap clears zero** on a paired 95% case bootstrap.
At €0.50 per miss **local stays the default on all three exams**.
Against the pre-registered champion (16 · 13 · 12), these clear zero: Sonnet email-triage +4 (4/0) [1, 8], against calib4 +3 (3/0) [0, 6]; Opus email-triage +4 (4/0) [1, 8], against calib4 +3 (3/0) [0, 6].

| hosted vs local, Δpass (won/lost) [95% CI] | email-triage /20 | call-fields /19 | recap /16 |
|---|---|---|---|
| Haiku (3 sits, majority) vs champion (comparator) | +3 (3/0) [0, 6] | +2 (4/2) [−3, 7] | −6 [−10, −2] |
| Sonnet (single sit) vs champion (comparator) | +4 (4/0) **[1, 8]** | +4 (5/1) [0, 8] | −5 [−9, −2] |
| Opus (single sit) vs champion (comparator) | +4 (4/0) **[1, 8]** | +1 (3/2) [−3, 5] | −6 [−10, −2] |
| Haiku (3 sits, majority) vs calib4 (decider's row) | +2 (3/1) [−2, 6] | +1 (3/2) [−3, 5] | −6 [−10, −2] |
| Sonnet (single sit) vs calib4 (decider's row) | +3 (3/0) [0, 6] | +3 (3/0) [0, 6] | −5 [−9, −2] |
| Opus (single sit) vs calib4 (decider's row) | +3 (3/0) [0, 6] | 0 (3/3) [−5, 5] | −6 [−10, −2] |
| r* $ (metered 9 Nov) vs champion: Haiku · Sonnet · Opus | 0.0004 · 0.0056 · 0.0137 | 0.0064 · 0.0562 · 0.4368 | none · none · none |
| r* $ (metered 9 Nov) vs calib4: Haiku · Sonnet · Opus | 0.0005 · 0.0075 · 0.0183 | 0.0129 · 0.0749 · none | none · none · none |
| **€0.50 line (decider)** | **local** | **local** | **local** (by construction) |

Accuracy against dollars per case (held-out /55, tokens per case per sitting): Haiku 40 (sits 38–40) at $0.00037, 2,194 in / 297 out; Sonnet 44 (single sit) at $0.00615, 2,194 in / 176 out; Opus 40 (single sit) at $0.01324, 2,194 in / 223 out; champion 41 (3 loads), unpriced, 1,500 in / 568 out; calib4 43 (3 loads), unpriced, 1,500 in / 606 out. The ledger column (ledger 2026-11-30) carries the same rates as the metered ones, so its column moves no r*.

Haiku's Δpass across its sits spans 1 on email-triage, 2 on call-fields (predicted ≥ 2 on both). 2 of 6 email and call pairs against the champion exclude zero (predicted 0 to 2); 0 of 6 against calib4.
<!-- lane19:table.json end -->

**What was refused or not shown.** The numbers between the markers above are rendered from `table.json` by
`scripts/lane19_cost.py`, and `--check` requires them verbatim. The bootstrap is over cases only: Sonnet and Opus are single sits, and one hosted sit moves ±2–4 cases (lane 09), which the interval does
not include, so even the two email intervals that clear zero against the champion overstate how settled they are. A cheap-first
cascade (FrugalGPT; the escalation baseline of AI Agents That Matter) is **not tested** here. Not said: the cost of a miss in a
client's business, the laptop's cost per case, anything beyond these 55 cases, flows.

**Reopen when** a second Sonnet or Opus sit exists (the single-sit marks go), the laptop's Wh per case is metered (r* stops being a
bound), or a local row changes on email.

**Re-derive.** `python3 scripts/lane19_cost.py --check` (exit 0; re-derives `docs/probes/cost-per-correct/table.json`
and `table.md` from the five committed results files and the price rows recorded in the table (`prices.tsv`), and requires this section's
marked block and the LESSONS row to equal their rendering; exit 2 if a pair's cases or grader differ).
## Lane 18 early-exit-settle: where a 2B Gemma's tokens settle, and what TIDE's label would do (1 Dec 2026)

**What this is, and is not.** An upper bound, read off the full-depth run, on the share of **layers** a perfect per-token exit
rule could skip on `mlx-community/gemma-4-e2b-it-8bit` (the lab's MLX 2B, not wilco's Ollama champion `gemma4:e2b-it-qat`, of
which no MLX build exists here) over the 83 cases of the three exams. Every layer ran on every token. Nothing here measures speed,
compute (layers 15–34 have a double-width MLP, so a layer is not an equal share of FLOPs) or an answer after a real exit. The lens
is the plain logit lens through the model's own head (`embed_tokens.as_linear(norm(h_l))`). A model not trained for exit is
biased at intermediate layers, so these settle layers are an upper bound on lateness; the size of that bias on a Gemma is not
published and none is claimed. Origin: TIDE (`2603.21365`, RightNow AI). Its "98–99 % of tokens exit early" counts exits at its
last layer and is not set beside anything here (lane 17's read, `docs/literature-2026-11-26-early-exit-cost.md`). Prediction
committed first: `predictions/early-exit-settle.md` (`0fae6b1`), with the 27 and 30 Nov amendments above the scope job's stub.

**Headline.** On thinking and answer tokens together (55,436 of 55,768 generated tokens), a perfect exit at each token's
**prediction depth** (the layer from which the lens top-1 stays equal to the final top-1) would skip **16.2 %** of layers. At
**first-agree** (CALM's oracle: first layer that agrees, whatever comes after) the figure is 19.3 %. Answer tokens: 14.6 %. No
token settles before layer **19**, so 100 % settle past the KV boundary (layer 14). By the code read of mlx-lm 0.31.3, an oracle
exit at layer 14 or later leaves no KV entry missing; no real exit was run. **TIDE's
convergence label (`cos(h_l, h_34) > 0.98`) never fires** at any checkpoint 3, 7, ..., 31: the cosine is ≈ 0 up to layer 19
(median −0.01 to 0.003), steps to 0.654 at layer 23 and reaches a median of 0.909 (max 0.975) at layer 31 (why it steps is
not tested). Load (1) reproduced lane 04 exactly: 0 of 83
verdicts moved, per-call token counts identical on 83 of 83, held-out 32/55. No kill fired.

| tokens (prediction depth) | n | median | first-agree median | layer saving (depth) | (first-agree) | settle at 34 (no saving) |
|---|---|---|---|---|---|---|
| thinking | 50,050 | 29 | 26 | 16.4 % | 19.5 % | 12.6 % |
| answer | 5,386 | 29 | 29 | 14.6 % | 17.5 % | 8.3 % |
| · answer content (not JSON punctuation) | 3,326 | 29 | 29 | 14.1 % | 17.5 % | 11.5 % |
| JSON punctuation and whitespace (thinking ∪ answer) | 10,675 | 27 | 25 | 20.6 % | 23.3 % | 3.9 % |
| thinking ∪ answer (the decider's pool) | 55,436 | 29 | 27 | **16.2 %** | 19.3 % | 12.2 % |
| all generated (+ 249 channel markers, 83 stop tokens) | 55,768 | 29 | 27 | 16.3 % | 19.3 % | 12.1 % |

Settle histogram (prediction depth, % of the channel's tokens; counts per layer in `posted.json` `hist_depth`):

| layers | ≤ 18 | 19–21 | 22–24 | 25–27 | 28–30 | 31–33 | 34 |
|---|---|---|---|---|---|---|---|
| thinking | 0.0 | 1.1 | 27.7 | 14.0 | 24.4 | 20.1 | 12.6 |
| answer | 0.0 | 1.0 | 18.6 | 10.0 | 32.2 | 30.0 | 8.3 |
| JSON punctuation | 0.0 | 0.8 | 37.4 | 20.8 | 26.2 | 11.1 | 3.9 |

**The reference.** Teacher-forced layer-34 top-1 differs from the generated id at 314 of 55,768 positions (0.56 %): 49 of 7,617
below sequence position 512 and 265 of 48,151 past it (no sliding-window jump). 307 sit at margins ≤ 0.375 nats, 7 above, 6 at
≥ 0.5 (max 1.5). Answer tokens: 13 mismatches, none above 0.375. Median final margin 14.8 nats; near-ties (≤ 0.375) are 3.8 % of
tokens, and the median depth without them is unchanged (29).

**The CALM-style arm (added by the amendment, no band).** Cosine to the previous layer > 0.98 at the live checkpoints fires on
65.5 % of tokens, almost all at layer 31 (34,324) and 2,226 at layer 27. 30.9 % of its firings disagree with the final top-1
(59.3 % of the layer-27 ones); its layer saving is 6.1 %.

**Prediction against result.** Held (8 of 10 bands): answer median 29 (27–33), thinking median 29 (24–32), saving on all tokens
16.3 % (12–30 %), on answer tokens 14.6 % (5–20 %), settled at ≥ 15: 100 % (≥ 85 %), the label fires before 31 on 0 % (0–20 %;
the mis-exit band is met vacuously), reference mismatches 0.56 % (0–3 %). Refuted: JSON punctuation settles at ≤ 20 on **0.07 %**
of those tokens, not ≥ 60 % (median 27 across thinking ∪ answer; in the answer channel their median is 29, the same as content's); and 6 reference mismatches sit at
margins ≥ 0.5 nats (predicted: all under 0.5).

**Decider (operator, as briefed).** Queue needs saving ≥ 25 % AND ≥ 90 % past the boundary AND label mis-exits < 1 % of answer
tokens. Close needs saving < 10 %. Here: saving 16.2 % (fails the first clause), 100 % past 15 and past 14 (holds as written and as
amended), label mis-exits 0 % of answer tokens (holds, but only because the label never fires). **Neither flip fires**; the
operator decides. A real exit lane would need a rule other than TIDE's label, which on this model would exit nothing at 0.98.

**What was not run.** No arm on the 4-bit e2b, the e4b or Ollama; no tuned lens (it would move settle layers earlier, by an
unknown amount); no real exit (a skipped layer changes later tokens' context). These are the follow-ups the result would open.

Re-derive (every number in this section and the LESSONS row):
```sh
python3 scripts/lane18_rows.py                                         # rows.jsonl.gz -> posted.json; exit 1 on drift
python3 -m lab check results/early-exit-settle.json   # load (1): held-out 32/55
```
## Lane 16 batch-invariance: does an answer change with the batch it shares? (MLX, temperature 0, 1 Dec 2026)

**Headline.** On this laptop, under mlx-lm 0.31.3 with `gemma-4-e4b-it-4bit` at temperature 0, wilco's 60 email-triage and
call-fields prompts were answered alone and then again started in batches of 4 and of 8 (two fixed shuffles each; a batch of 8
sitting is 7 batches of 8 and one of 4). Against the answer given alone:

- b4-sh0 49/60 bytes, 4 verdicts (2 pass→fail, 2 fail→pass)
- b4-sh1 52/60 bytes, 4 verdicts (0 pass→fail, 4 fail→pass)
- b8-sh0 56/60 bytes, 9 verdicts (4 pass→fail, 5 fail→pass)
- b8-sh1 56/60 bytes, 6 verdicts (1 pass→fail, 5 fail→pass)

So 9 cases moved in at least one sitting, in both directions: pass 39 solo; 39 · 43 · 40 · 43 batched. Through the batch code
with no mates, batch-of-1 0/60 bytes. Answered alone, the solo sitting matched `results/dense-gemma-4-e4b-it-4bit.json` load 0
exactly: floor 0 apart of 60 verdicts, and per-call `gen_tokens` equal on 60 of 60.

**Their test at laptop size.** "Tell me about Richard Feynman", 200 tokens, 60 completions (4 alone, 56 in batches of 2, 4 and
8 with copies of itself or with other prompts): 7 distinct of 60. That is one completion per batch size and mate set, the same in
every slot and in both fresh processes, and each one differs from the solo answer. Every batched completion leaves the solo one at
the same place, first departure at token 53 (0-based). Copies of the same prompt (equal length, so no padding) differ from solo
too. The batch's shape (its size and its mates) moves the answer. The batch code path does not. For a fixed batch the answer
repeats.

**What was refused.** The scope job's ranges were 2–15 of 60 differing in bytes per sitting (we got 49–56) and 0–2 verdicts (we
got 4–9). "More distinct with other-length mates than with copies" was also refused: 4 and 4. Arm 1 held: 7 sits inside 3–15, and
the departure came after token 20. Neither kill fired. The 8-bit champion was not sat: it fell back to 4-bit at gate (b) on 26 Nov.

**What it means for the lab's cards.** "Re-running gives the same verdicts" holds for one request at a time: 0 of 83 unstable in
lanes 02, 04 and 10. It does not hold when a request shares a batch. There, the same request gives a different verdict on 4 to 9
of 60 cases. Not tested: a server under load, Ollama or llama.cpp, the 8-bit pack, other machines. Reopen: a batch-invariant MLX
kernel, or the 8-bit pack sat in batches.

Re-derive: `python3 scripts/lane16_rows.py`. It reads `docs/probes/batch-invariance/rows.jsonl`,
compares the result with `posted.json`, the LESSONS row and this section, and exits 1 on drift.

## Lane 15 cold-start-worker: where a cold start goes on a laptop, behind Runpod's worker interface (26–27 Nov 2026)

**Question.** Runpod took a vLLM worker's `delayTime` from a median of 324 s to ~91 s (3 against 2 trials, Qwen3-32B-FP8 on
2× H200, "Treat the 3.5× ratio as directional"). Here, the same question at laptop size: a real Runpod serverless handler
(`runpod` 2.4.0, local mode `--rp_serve_api`, no key, no account, no network) around an MLX model loaded at module level,
started fresh 10 times per pack. Where does the time go, and what does pausing a ready worker save? This is **not** a
reproduction: GPU allocation, image pull and vLLM compilation, which their post says make up most of the 324 s, do not
exist here, and `delayTime` has no laptop equivalent. Prediction committed first: `predictions/cold-start-worker.md`
(`22e969c`), with lane 14's corrections in its pre-run notes. Fixed prompt: email-triage TRAIN case `overdue-invoice`,
211 prompt tokens, 64 new tokens at temperature 0, nothing graded. 16 GB M1 Pro, mlx 0.32.2, mlx-lm 0.31.3, warm file cache
(the weight files read with `cat` before every worker).

**Headline.** Fresh start to first token: **4.34 s** on the 4-bit e4b and **6.18 s** on the 8-bit champion (median of 10,
slowest/fastest 1.04 on both). Of that, the cold start in Runpod's sense (process start to accepting a job) is 3.53 / 4.80 s.
The weights are the largest stage (43 % / 51 %). A worker stopped with `SIGSTOP` for 60 s and continued gives its first token
**0.72 / 0.79 s** after `SIGCONT`: **6.1× / 7.9×** faster than a fresh start. No kill fired.

| stage, s (median [min, max], n = 10 fresh workers each) | A: gemma-4-e4b-it-4bit (5.15 GB) | B: gemma-4-e4b-it-8bit (8.88 GB) |
|---|---|---|
| 1 imports (spawn → `runpod` and `mlx_lm` imported) | 1.30 (runpod 0.06, mlx_lm 1.23) | 1.29 (0.06, 1.23) |
| 2 weights (`mlx_lm.load`, eager evaluation) | 1.87 | 3.15 |
| 3 server accepting (load returned → first `GET /` answers, 20 ms poll) | 0.37 | 0.36 |
| **cold start, Runpod's definition (1–3)** | **3.53** [3.50, 3.70] | **4.80** [4.73, 4.92] |
| 4 first request → first token | 0.81 | 1.38 |
| **fresh start to first token (1–4)** | **4.34** [4.31, 4.49] | **6.18** [6.07, 6.31] |
| 5 first → 64th token | 1.42 | 2.18 |
| driver: spawn → first response received | 5.76 | 8.36 |
| request 2, same worker: sent → first token | 0.64 | 0.66 |
| **C: `SIGCONT` after 60 s stopped → request 3's first token** | **0.72** | **0.79** |
| peak memory (mlx, process) | 4.59 GB | 8.29 GB |

Re-derive (every number in this section, the LESSONS row and the lane's article):
```sh
python3 scripts/lane15_rows.py    # reads docs/probes/cold-start-worker/rows.jsonl; exit 1 on drift
```
Rows were written by `scripts/lane15_drive.py --phase trial` (worker: `scripts/lane15_worker.py`, venv in
`docs/probes/cold-start-worker/env.txt`). They are committed and are never regenerated: the driver refuses to run when trial rows exist.

**What the numbers say.**
- **The weights stage scales with bytes.** B/A = 1.68 against a byte ratio of 1.73: about 2.8 GB/s from a warm page cache on both
  packs. The imports (1.3 s, almost all `mlx_lm` and what it pulls in) and the server start (0.36 s) are the same for both packs.
- **The first request is the warmup.** Prefill ran at 378 / 187 tok/s on request 1 against 464 / 451 on request 2. So request 1
  waits 1.25× (A) and 2.10× (B) as long for its first token. `load()` already evaluates the weights (`lazy=False`), so this is not
  weight loading. Why the 8-bit pays twice the 4-bit's warmup is ⚠️ not established here.
- **Pause and resume is not free, but close.** Request 3, after a 60 s stop, waits 0.07 / 0.13 s longer than request 2. Most of C
  is the request itself (211-token prefill + first token), not the resume.
- **Deterministic.** 1 distinct output text in 30 requests per pack.
- **The very first start in a new venv was slower** (gate row, n = 1, not counted): A0 8.10 s to first token, with the server stage
  at 2.75 s and the first request at 2.46 s (prefill 95 tok/s). This matches a first-run compile and cache fill; that cause is
  ⚠️ not shown here.

**Prediction vs result** (scope job's bands, written before the SDK was installed).

| claim | predicted | result | |
|---|---|---|---|
| A fresh start to first token | 5–12 s | 4.34 | refuted (faster) |
| A imports · weights · first request | 1.5–5 · 2.5–4 · 0.5–3 s | 1.30 · 1.87 · 0.81 | refuted · refuted · held |
| B weights / A weights | 1.3–1.6× | 1.68× | refuted (scales with bytes, as the mechanism said) |
| B weights | 4–5.5 s | 3.15 | refuted (faster) |
| B − A fresh start to first token | +1 to +4 s | +1.84 | held |
| C-A first token | ≤ 1.0 s | 0.72 | held |
| A fresh start / C-A | ≥ 5× | 6.1× | held |
| first / second request time to first token (unsure) | ≥ 1.5× | A 1.25×, B 2.10× | refuted on A, held on B |
| spread, slowest / fastest of 10 | ≤ 1.5 | 1.04 · 1.04 | held |
| kill 1: stages 1–5 vs driver end-to-end, median trial | within 10 % | 0.01 % · 0.02 % | not fired |
| kill 2: spread > 2× in both | — | 1.04 · 1.04 | not fired |

Kill 1 checks that the two processes' clocks join up. It is not an independent measure of hidden work: the stages tile the
interval by design, and the two gaps (ready → sent, last token → response) were measured separately at ≤ 2 ms.

**Decider (operator).** It flips if the 8-bit's fresh start to first token is above 15 s at the median, or if resume is less than
5× faster than a fresh start. Result: 6.18 s and 7.9×, so **it does not flip**. A scheduled flow that loads the 8-bit per run pays
about 6.2 s before its first token; a worker kept loaded pays ~0.66 s and holds 8.29 GB. Which one the cards recommend is the
operator's call; this lane changes no card.

**What this does not show.** Nothing about GPU allocation, image pull, vLLM compilation and CUDA graph capture, or a network
volume, which Runpod says make up most of their 324 s. Nothing about `delayTime`. The arm C stand-in is the Flash post's
"container pausing" only, not FlashBoot in general; their "about 200ms" has no n or method, and our 0.72 s includes a full
request. One laptop, one runtime version, one model family, a warm file cache only. 2511.05502's "MLX in ∼31s" (M2 Ultra, Qwen-2.5,
no stages, no n) is a different setup and quantity, and is not contradicted or confirmed by this.

**Not run.** D, a cold file cache: `sudo -n purge` needs a password here, and the lane did not ask for one. By hand:
`sudo purge`, then one worker started as in `scripts/lane15_drive.py` without its `cat` step. There was no Ollama arm and no
Docker arm (lab rule: mlx-lm only). Those are the follow-ups: the same worker behind a GGUF runtime, and inside a container on
this machine.

**Reopen** if a cold-cache run (D) puts B's fresh start to first token above 15 s, or on a runtime upgrade (mlx, mlx-lm, runpod).

## Lane calibrated-4bit: does a properly made (QAT) 4-bit pack close the e4b's 4 → 8-bit gap? (16–17 Nov 2026)

origin: {"kind": "lane", "url": null, "label": "inference literature: calibration-free 4-bit vs calibrated INT4"}

**Question.** Lane 04 measured the e4b at 36 → 41 held-out /55 going from mlx-community's affine 4-bit to 8-bit. Those
packs are round-to-nearest with no calibration data. Does a properly made 4-bit pack of the same model close half or more
of that gap (≥ 39/55)? The decider is the operator: do the inference cards keep the 8-bit house rule? Local GPTQ/AWQ does
not fit 16 GB (it needs the 15.88 GB bf16 model), so the properly made arm is Google's **quantisation-aware-trained (QAT)**
checkpoint, as packed by mlx-community. QAT is not post-hoc calibration. It is a stronger 4-bit than calibration: if QAT
does not close the gap, GPTQ/AWQ is unlikely to. The prediction was committed first: `predictions/calibrated-4bit.md`
(`d4ca681`).

**Protocol.**
- e4b only, all 83 cases, three fresh loads per arm, wilco pin `62fcd449`, mlx 0.32.2 / mlx-lm 0.31.3, temperature 0.
  Wh not metered (no operator `powermetrics` capture).
- Packs and group sizes. All five are affine, group 64:

| arm | weights | bits | group | GB |
|---|---|---|---|---|
| plain 4-bit (lane 02, not re-sat) | stock | 4 everywhere | 64 | 5.18 |
| plain 8-bit (lane 04, not re-sat) | stock | 8 everywhere | 64 | 8.91 |
| A. `mlx-community/gemma-4-E4B-it-qat-4bit@0f35c6f6` | QAT | 4 attention, 8 on all 126 MLP weights | 64 | 6.80 |
| B. A re-quantised to pure 4-bit (`scripts/calib4_build.py`) | QAT | 4 everywhere | 64 | ~5.2 |
| C. splice control: plain 4-bit with the 8-bit pack's MLPs | stock | 4 attention, 8 MLP | 64 | ~6.8 |

- Confounds, stated in the prediction before any load:
  - "QAT 4-bit" on mlx-community is **not** a 4-bit pack. About 85 % of its linear-layer bytes are 8-bit. B is the arm
    that asks the decider's question.
  - Google's QAT targets **Q4_0** (symmetric, block 32). Every pack here is affine group 64, so none is on the grid QAT
    trained for. B's MLPs are rounded twice (QAT → 8-bit → 4-bit).
  - Base checkpoint ⚠️ unverified. The mlx-community card names none. Google's unquantised QAT card names
    `google/gemma-4-E4B-it`, the instruct model lane 04 used.
  - The chat template differs from the plain packs by one tool-response media block. The rendered prompt ids on the
    smoke cases are identical (`docs/probes/calib4/prov.txt` [4]).

**Headline.**
- **B (QAT weights at the baseline's exact format) sits 40/55: +4 over plain 4-bit (36), −1 under plain 8-bit (41).**
  It costs what plain 4-bit costs: 41.0 tok/s and 5.45 GB peak, against plain 4-bit's 41.9 tok/s and 5.45 GB.
  - Two readings, posted at equal weight (the prediction committed to both). The operator decides:
    - **The operator's flip condition is met.** B closes 4 of lane 04's 5 cases, which is "half or more".
    - **The pre-registered floor is not cleared.** +4 equals the ±4 floor, on one model. The prediction says the
      rule changes only if B ≥ 41. On this reading the cards keep 8-bit, and may name a QAT 4-bit (QAT weights,
      mx affine 4-bit g64) as an alternative inside the floor.
- **A (the mlx-community QAT pack as shipped) sits 43/55**, at 31.4 tok/s and 7.10 GB.
  - A is above 8-bit's 41, but that is inside the floor. This lane does not show that A beats 8-bit.
  - C was not sat, so A cannot be split into "QAT weights" and "8-bit MLPs".
- Every arm had 0 of 83 unstable cases. Flips vs plain 4-bit (distinct case ids, majority verdict, all 83): A 17, B 13.
  Vs plain 8-bit: A 11, B 9. The ids are in `docs/probes/calib4/flips.txt`.

**The table** (`python3 scripts/lane04_rows.py dense-gemma-4-e4b-it-4bit calib4-gemma-4-e4b-it-qat-mixed calib4-gemma-4-e4b-it-qat-4bit-requant quant-gemma-4-e4b-it-8bit`):

| arm | email /20 | call /19 | recap /16 | **total /55** | unstable /83 | gen tok/s | peak GB | gen tok / sitting | wall 3 × 83 min |
|---|---|---|---|---|---|---|---|---|---|
| plain 4-bit | 16 | 10 | 10 | **36** | 0 | 41.9 | 5.45 | 686 | 81.5 |
| **B. QAT, pure 4-bit g64** | 16 | 13 | 11 | **40** | 0 | 41.0 † | 5.45 | 627 | 79.2 † |
| A. QAT pack (4 attn / 8 MLP) | 17 | 14 | 12 | **43** | 0 | 31.4 | 7.10 | 614 | 94.6 |
| plain 8-bit | 16 | 13 | 12 | **41** | 0 | 29.3 | 9.18 | 577 | 94.5 |
| C. splice control | not sat (time gate, reading contaminated: see below) | | | | | | | | |

† B's load 2 ran under contention (see "What went wrong"). Per load, gen tok/s was 43.7 · 42.8 · **37.3** and wall
1446 · 1480 · **1826** s. The aggregate includes the contended load. These are in `docs/probes/calib4/contention.txt`
(`python3 scripts/calib4_contention.py`).

**Why 4-bit is 1.4× faster, not 2× (effective bandwidth, added 17 Nov 2026 from the numbers above; no new run).** Decode reads the
weights once per token, so bytes read per token × tok/s is the bandwidth each pack actually gets (`python3 scripts/calib4_bandwidth.py`;
bytes from the safetensors headers of the snapshots in `docs/probes/calib4/packs.json`: the text model, with the tied embedding matrix
counted once for the output head, the per-layer embedding table and the vision/audio towers left out):

| arm | weight GB read / token | gen tok/s | effective GB/s | ms / token |
|---|---|---|---|---|
| plain 4-bit | 2.61 | 41.9 | 109 | 23.9 |
| B. QAT, pure 4-bit g64 | 2.61 | 41.0 † | 107 | 24.4 |
| A. QAT pack (4 attn / 8 MLP) | 4.26 | 31.4 | 134 | 31.9 |
| plain 8-bit | 4.94 | 29.3 | 145 | 34.1 |

8-bit reads 1.89× the bytes of 4-bit but takes only 1.43× the time per token. 8-bit gets 145 GB/s, close to the ~150 GB/s the dense
lane read for the 8B and above the ~130 GB/s of the fused kernel bench; the 4-bit packs get ~108. So at 4-bit a larger share of each
token is not weight reading: unpacking the 4-bit values, KV-cache reads, the per-layer embedding rows and fixed per-token work. Fitting
"time = bytes / bandwidth + a fixed part" to plain 4-bit and 8-bit gives about 12 ms of the 4-bit's 24 ms as the fixed part, but at an
implied 227 GB/s, above the M1 Pro's nominal 200, so the fixed part is not constant across packs (likely the unpacking cost per byte
differs). ⚠️ The split is an estimate from two points, not a measurement; the bytes exclude the KV cache, which this lane did not log.

**What went wrong, kept in.**
- **B was scored against its pre-registered stop.** The swap watcher fired at 02:46:37 (swap 3.49 → 10.70 GB, +7.2 GB;
  cause ⚠️ unknown; `docs/probes/calib4/drive-excerpt.log`). The drive's `kill $pid` stopped the `lab run` parent but not its `lab sit` child, and the following
  `pkill -P` found nothing once the parent had died. So load 2 ran to completion at 03:16:04.
  - The operator decided on 17 Nov to score B from its three complete loads and not re-sit it.
  - The verdicts did not move. On 83 of 83 cases, B's verdicts and its per-call `gen_tokens` are identical across loads
    0, 1 and 2. The contention changed speed only.
- **C's time gate read ×62 slower, but that reading was taken under contention.** The C smoke started at 02:46:45,
  alongside the orphaned B load. Its first case ran 2,268.5 s at 0.14 tok/s, and it ended at 03:24:34, after the orphan
  had exited. The gate then projected 5,074 min against 109 min left, and C was not sat (`python3 scripts/lane04_gate.py calib4-gate-splice-mlp8-smoke calib4-gate-splice-mlp8-call dense-gemma-4-e4b-it-4bit --minutes-left 109`).
  Peak was 6.80 GB. Swap was not
  logged during the gate; the last reading was 10.70 GB at 02:46:37.
  - C's next case, sat once the box was quiet, ran at 31.24 tok/s; arm A ran the same case at 31.47.
  - C's call smoke ran at 24.98 tok/s, against A's 29.89.
  - These per-case numbers are in `docs/probes/calib4/contention.txt`.
  - C and A have the same tensor dtypes and shapes (`docs/probes/calib4/prov.txt` [1]).
  - So the suspected cause, a spliced 8-bit MLP missing the fast quantized kernel, is ⚠️ unverified, and the uncontended
    cases argue against it. Contention is the likelier cause, also ⚠️ unverified.
  - Follow-up: re-gate C alone on a quiet box. That is the arm that would tell QAT from bits in A.

**Refused.** A "calibration closes the gap" claim: nothing here was calibrated. A "QAT 4-bit beats 8-bit" claim: A's
+2 is inside the floor. Any comparison with published GPTQ/AWQ recovery percentages: they measure perplexity and
benchmarks on other models, not pass counts on these 55 cases. Wh: `null`.

**Reopen.** B ≥ 41 on a re-sit with a second model family, or a pack on QAT's own grid (Q4_0, block 32), would move the
house rule. C sat on a quiet box splits A.

**Re-derive.** `python3 -m lab check results/calib4-gemma-4-e4b-it-qat-4bit-requant.json` and
`python3 -m lab check results/calib4-gemma-4-e4b-it-qat-mixed.json` both exit 0.

## Lane 13: `max_kv_size` on a class with no `make_cache` (Qwen3-4B-4bit, 11 Nov 2026)

origin: {"kind": "lane", "url": "https://github.com/Michiel-DK/inference-lab/pull/9", "label": "lab-inf-05-context-kv"}

**Question.** Lane 05 could not reach a truncating `max_kv_size`, because both of its models define `make_cache` and mlx-lm
ignores the setting on them. On a model whose mlx-lm class has no `make_cache`, does `max_kv_size` below the prompt
reproduce the num_ctx failure? The prediction was committed first: `predictions/context-kv-truncation.md` (`b1df658`). It
includes the step-0 readings and the counting rule for "format failure", both fixed before any sitting.

**Protocol.**
- Model: `mlx-community/Qwen3-4B-4bit@4dcb3d10`, fetched once with a pinned revision, then `HF_HUB_OFFLINE=1`. mlx-lm
  0.31.3: `models/qwen3.py` has 0 `def make_cache` (`llama.py`, `gemma4.py` and `lfm2.py` have 1 each). So
  `make_prompt_cache` builds `RotatingKVCache(max_size, keep=4)` per layer when `max_kv_size` is given.
- Thinking stayed on, as the pack ships; wilco grades `content` only.
- Cases: the 55 held-out cases at wilco pin `62fcd449`, padded to 8,192 tokens with lane 05's rule (`lab/context.py`).
  First-call prompts ran 8,192–8,485 tokens; 54 of 55 were padded.
- Arms, one fresh load each, after two train smokes:
  - arm 1, the control: default `KVCache`;
  - arm 2: `--max-kv-size 4096`, below every prompt;
  - arm 3: arm 2 again, the repeat that is the stability gate.
- Driver: `scripts/lane13_drive.sh`, which applies the time, memory and kill-(i) gates before each arm. All arms sat;
  there were no runtime faults.

**Headline.**
- **The setting is applied, and the exams do not survive it: held-out 27 → 0 of 55.**
  - Arm 2's stamp reads `{"RotatingKVCache": 36}`; arm 1's reads `{"KVCache": 36}`.
  - All 27 control passes go (+0 / −27), on every exam: email 16 → 0, call-fields 6 → 0, recap 5 → 0.
- **Every truncated sitting is a format failure, not a wrong answer.**
  - All 55 end in wilco's `no JSON object found in model output` (`{"bucket": "quality", "check": "error"}`). That is
    39 of 39 email + call sittings against the predicted ≥ 25.
  - wilco re-asked all 55, and the re-ask failed too, although it sits at the tail inside the window (110 calls).
  - The model writes prose replies to the case's message: "**Subject:** Re: …", "Dear [Name]", "**Root Cause Analysis:**",
    a French reply to the French tax letter. It never writes the JSON contract, which lived in the evicted system prompt.
  - The thinking structure also breaks. Only 26 of 55 sittings produced reasoning (control: 55). 29 stored answers open
    with stray `</think>` tokens.
  - Generated tokens rose from 565 to 1,439 per sitting.
- **The repeat is identical.** It moved 0 of 55 verdicts, and per-call `gen_tokens` and wilco's error string match on
  55 of 55 rows. This is not load noise.
- **Cost of the setting:** peak memory −0.56 GB (4.59 → 4.03), the one thing `max_kv_size` is for. Decode is ×1.378
  faster. But p50 wall per sitting doubles (41.4 → 84.8 s), because the model writes 2.5× more and every sitting is
  re-asked.

**The table** (`python3 scripts/lane13_rows.py`, which runs `lab check` on all 7 files first and exits 1 on drift):

| arm | email /20 | call /19 | recap /16 | **total /55** | applied cache | format-fail sittings e·c·r | reasoning > 0 /55 | gen tok / sitting | prompt tok/s p50 | gen tok/s | p50 s | p95 s | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 control (8k, default) | 16 | 6 | 5 | **27** | `KVCache` × 36 | 0 · 0 · 0 | 55 | 565 | 286 | 32.2 | 41.4 | 59.7 | 4.59 |
| 2 `max_kv_size` 4096 | 0 | 0 | 0 | **0** | `RotatingKVCache` × 36 | 20 · 19 · 16 | 26 | 1439 | 292 | 44.3 | 84.8 | 125.9 | 4.03 |
| 3 repeat of 2 | 0 | 0 | 0 | **0** | `RotatingKVCache` × 36 | 20 · 19 · 16 | 26 | 1439 | 292 | 45.0 | 84.6 | 125.8 | 4.02 |
| lane 05 e4b 8k (scale) | 17 | 11 | 10 | **38** | `KVCache` 4, `RotatingKVCache` 20 | 0 · 0 · 0 | 55 | 616 | 529 | 37.8 | 31.5 | 50.7 | 5.45 |
| lane 05 LFM2.5 8k (scale) | 13 | 1 | 0 | **14** | `ArraysCache` 18, `KVCache` 6 | 0 · 0 · 1 | 55 | 1395 | 809 | 85.3 | 25.7 | 53.3 | 5.90 |

How to read the table:
- "Format-fail" counts sittings whose `failed_checks` hold bucket `format` or check `error`; the rule was fixed in the
  addendum before any sitting.
- Termination (no answer): 1 control sitting (call-fields, a length-capped call), 0 in arms 2 and 3.
- Length-capped calls (e·c·r): control 0 · 1 · 0; arms 2 and 3 0 · 2 · 2.
- The moved ids, per-exam walls and the kill reading are in the script's output.

**Prediction vs result** (`predictions/context-kv-truncation.md`):

| predicted | result | verdict |
|---|---|---|
| arm 2 stamps `RotatingKVCache` on 36 layers, arm 1 `KVCache` on 36 | `{"RotatingKVCache": 36}` / `{"KVCache": 36}` | **held** |
| control held-out 28–40 | 27 | **refuted** (one below) |
| control thinking: reasoning on ≥ 50 sittings, 300–1,500 gen tok per sitting, 0–5 recap length-capped | 55; 565; 0 | **held** |
| control prompt 400–700 tok/s, gen 35–55 tok/s | 286; 32.2 | **refuted** (slower on both) |
| control p50 35–60 s, peak 4.0–4.8 GB | 41.4 s; 4.59 GB | **held** |
| arm 2 total ≤ 19, ≥ 15 below control; email ≤ 10, call ≤ 5, recap ≤ 4 | 0, 27 below; 0 · 0 · 0 | **held** |
| format/schema fail on ≥ 25 of 39 email + call sittings | 39 of 39 | **held** |
| peak 0.5–0.9 GB below control | −0.56 GB | **held** |
| gen tok/s ×1.05–1.3; prompt tok/s ±15 % | ×1.378; ×1.023 | **refuted** on gen (faster); **held** on prompt |
| repeat identical on ≥ 52 of 55 | 55 of 55 | **held** |
| kill (i) no `RotatingKVCache` · (ii) > 5 faults · (iii) repeat moves > 3 | none fired | – |
| Wh | null (no powermetrics capture) | – |

**What this changes.** Lane 05's lesson was "on mlx-lm the num_ctx failure is the safe direction (no truncation) on the
two models run". Two parts, with different evidence:
- **Applied silently, by source, for every class without `make_cache`.** `make_prompt_cache` is class-agnostic: any such
  class in mlx-lm 0.31.3 gets `RotatingKVCache(keep=4)` from `max_kv_size`, with no warning and no error. Run here on
  Qwen3 only, where the stamp confirms it.
- **The eviction effect, on Qwen3-4B-4bit only.** A 4096 window under 8.2–8.5k prompts evicted wilco's system prompt,
  and every held-out answer lost the output contract. That is Ollama's `num_ctx` failure reproduced on mlx-lm, shown on
  one model.

As in lane 05, the requested kwargs do not tell you the outcome; the stamp has to carry the cache classes *built*.

**What was refused or voided.**
- Wh: no powermetrics capture, so it is null.
- The smokes are committed and not posted: `results/ctx-gate-qwen3-4b-4bit-*.json`. Default 2/3 in 162 s, peak 4.12 GB;
  `max_kv_size` 4096 0/3 in 379 s, peak 4.02 GB.
- No `max_kv_size` 2048 or 6144 arm, so the shape of the drop is unmeasured. One model, one class.
- Not shown: whether a window that keeps the system prompt (a larger `keep`) would hold. mlx-lm's API fixes `keep=4`.

**Re-derive.**
```sh
python3 -m lab check results/ctx-qwen3-4b-4bit-*.json results/ctx-gate-qwen3-4b-4bit-*.json
python3 scripts/lane13_rows.py
```

**Reopen threshold.** Re-sit lane 13 when any of these holds:
- a second no-`make_cache` class (`qwen2`, `mistral3`, `phi3`), to show it is the class and not Qwen3;
- `max_kv_size` 2048 and 6144, for the shape of the drop;
- the 8B pack;
- an mlx-lm whose `make_cache` models honour `max_kv_size`, or one that changes `keep`;
- a wilco pin move;
- a re-sit that flips > 3 of 55.

## Lane 10: the 8-bit e4b as the local champion (10 Nov 2026)

**Question.** Is the 8-bit e4b the lab's default local pack? Lane 04 measured it once. This lane checks that the
measurement repeats before the rule goes into the docs. It is a **reproduction, not a first measurement**, and the
prediction says so: `predictions/8bit-champion.md` (`b9c802f`), committed before the run, written after lane 04's
numbers were read.

**Protocol.** As lane 04:
- pack `mlx-community/gemma-4-e4b-it-8bit@4255b21b`, cached;
- all 83 cases, three fresh loads, wilco pin `62fcd449`, wilco's `run_exam`, majority/stable rule;
- mlx 0.32.2, mlx-lm 0.31.3, `lab_commit` `b9c802f` (lane 04 ran at `410d9c3`).

What did not move: wilco's remote moved to `2585a34`, and `git diff --quiet 62fcd449 2585a34 -- sandbox/runner.py
sandbox/router.py evals agents` exits 0. The run used the pin clone (`LAB_WILCO_DIR`) with `HF_HUB_OFFLINE=1`.

Memory rule (scheduler rule 7): `ram_free_gb()` read 13.6 GB against 9.18 + 2.0 GB needed, so the pack ran. n8n was not
running and no Ollama model was resident.

**Headline.** **41/55 held-out again: email-triage 16/20 · call-fields 13/19 · recap 12/16. 0 of 83 verdicts flip
against lane 04, and 0 of 83 cases are unstable.**
- All 249 rows have identical per-call `gen_tokens`.
- Peak 9.18 GB (+0.00), 29.3 tok/s, wall 95.1 min per 3 × 83 (lane 04: 94.5).

Against the 4-bit e4b (lane 02's file, not re-sat), the re-sit is 36 → 41, so the kill clause (re-sat total < 36) did not
fire.

| e4b | email-triage | call-fields | recap | total | gen tok/s | peak GB | wall 3 × 83 min | Wh |
|---|---|---|---|---|---|---|---|---|
| 4-bit (lane 02) | 16/20 | 10/19 | 10/16 | 36/55 | 41.9 | 5.45 | 81.5 | not metered |
| 8-bit (lane 04) | 16/20 | 13/19 | 12/16 | 41/55 | 29.3 | 9.18 | 94.5 | not metered |
| **8-bit (lane 10 re-sit)** | **16/20** | **13/19** | **12/16** | **41/55** | 29.3 | 9.18 | 95.1 | not metered |

Re-derive:
```sh
P=python3
$P -m lab check results/champion-e4b-8bit.json results/quant-gemma-4-e4b-it-8bit.json results/dense-gemma-4-e4b-it-4bit.json
$P scripts/lane04_rows.py quant-gemma-4-e4b-it-8bit champion-e4b-8bit     # 0 of 83 flipped; wall 94.5 -> 95.1
$P scripts/lane04_rows.py dense-gemma-4-e4b-it-4bit champion-e4b-8bit     # 36 -> 41, 16 ids, the same ids as lane 04
$P scripts/lane10_tokens.py quant-gemma-4-e4b-it-8bit champion-e4b-8bit   # 249 of 249 rows, identical per-call gen_tokens
```

**Prediction vs result.**

| claim | predicted | result | |
|---|---|---|---|
| held-out email · call · recap | 16 · 13 · 12 (±1 each), total 40–42 | 16 · 13 · 12 = 41 | **held** |
| flips vs lane 04 / unstable | 0 / 0 of 83 | 0 / 0 | **held** |
| gen tok/s | 27–32 | 29.3 | held |
| peak GB | 9.1–9.3 | 9.18 | held |
| wall 3 × 83 | 85–105 min | 95.1 | held |
| kill: re-sat total < 36 (4-bit e4b) | | 41 | did not fire |
| Wh | `null` | not metered | void |

**The house rule (now in README.md).** The default local pack is 8-bit where its peak fits the box with the headroom
(peak + 2.0 GB ≤ free). Use 4-bit only when it does not fit. Even then, take the largest model whose 4-bit fits, not a
smaller model at 8-bit. bf16 never, on this box. The basis:
- lane 04 (+9 / +5 / +6 held-out across e2b / e4b / Llama, 0 unstable);
- this lane: the e4b gain repeats with identical verdicts and identical per-call token counts (249/249). Lane 04 kept no
  raw text, so byte identity is not shown.

On this 16 GB box the e4b-8bit peak (9.18 GB) fits with the headroom when ≥ 11.2 GB is free; it read 13.6 GB tonight.

**Not run: the flow arm (b).** private-flow-repo's 155 flow sentences run on Ollama. `ollama show` reads every gemma4 tag
as Q4_0 or Q4_K_M. The manifests hold only `gemma4/{e2b, e2b-it-qat, e4b, e4b-it-qat}`, so no Q8_0 gemma4 base is on disk
to build a 16k tag from. The only 16k Q8_0 tag is qwen3-8b, a different model, which would confound model and
precision. For context: private-exam-repo's e31 probe killed a qwen3 Q8_0 arm at 16k at about 14× the 4k wall. So the local
flow arm stays `gemma4-e2b-ctx16k`, at 76/155 on all three passes (private-flow-repo
`experiments/RESULTS.md:133,143,153`, read-only), and this rule does not reach it. The mlx pack has no Ollama equivalent here.

**Update, 10 Nov evening: the flow arm ran, and the rule does not carry over to it.** The operator pulled
`gemma4:e4b-it-q8_0` at 11:14, which met the first reopen threshold below. This job built `gemma4-e4b-ctx16k-q8` from
it (`num_ctx 16384`, digest `0f992909c10f…`). It ran private-flow-repo experiment 15-local-8bit once, with the
prediction committed first. That repo's draft PR #50 holds the files, and its `node experiments/check.js` exits 0. The
three totals are table rows in `experiments/RESULTS.md` at `de60f16`: 99 at :193, 105 at :163, 76 at :133.
- **Pass count: 99/155.** The prediction was 107, band 102–112.
- **Against 76** (the e2b-ctx16k arm): +23.
- **Against 105** (stock `gemma4:e4b` with Q4_K/Q6_K blocks and a BF16 per-layer embedding, three passes): −6. The
  prediction's kill "below 100" fired.
- **Attribution:** the gain over 76 is size (+29 at 4-bit). 8-bit gets no credit for it.
- **Where it loses:** recruitment-monthly-report, 20 → 9. The Q8_0 sentences there run 9 to 11 words against the
  12-word floor (8 to 11 words). The other eight flows net +5. The per-flow figures come from
  `python3 experiments/probes/15-local-8bit/per_check.py` there.
- **Memory:** the `llama-server` footprint peaked at 16.99 GB, and swap grew by 2.9 GB during the run (raw samples in
  `experiments/probes/15-local-8bit/memory-2026-11-10.txt` there). Under the peak + 2.0 GB rule that aborts the pass 2
  the prediction called for, so 99 is one unconfirmed pass. The 4-bit tag's peak was never measured, and it is the
  larger file (9.61 GB, with a 5.64 GB BF16 embedding), so memory does not separate the two tags.
- **Conclusion:** on score alone (105 over three passes against 99 over one), the better local e4b for the flows is the
  4-bit one. The local flow arm stays `gemma4-e2b-ctx16k`. Whether the 8-bit rule carries over to Ollama is not shown
  either way: this one pass changes runtime and task together.
- **Reopen threshold (flow arm):** a pass 2 of `gemma4-e4b-ctx16k-q8` at ≥ 102 on a box with room, or a Q8_0 e2b tag at
  16k (precision at the champion's own size). The first reopen line below ("a Q8_0 gemma4 base lands") has fired and
  is spent.

**What this does not show.**
- That the rule transfers to Ollama GGUF Q8_0 (the e31 probe saw no 8-bit gain for qwen3 on task-intake).
- That 8-bit beats a 5- or 6-bit pack (lane 04's gap, still open).
- Whether the result survives a different wilco pin or runtime.

**Reopen threshold.**
- A Q8_0 gemma4 base lands in the Ollama store; that unblocks the flow arm.
- mlx or mlx-lm moves off 0.32.2 / 0.31.3, or the wilco pin moves.
- A re-sit flips any of the 83 cases.
- A 5- or 6-bit pack recovers ≥ 4 of the e4b's 4 → 8 gain under 9.18 GB peak; that would move the rule.

## Lane 06: speculative decoding (10 Nov 2026)

**Later (lane 23, 10 Dec 2026):** with no draft model (vLLM's `ngram` proposer under vllm-metal, k = 3) speculation is
exact here (83 of 83 answers byte-identical, 0 verdicts moved) but ×0.939 of the plain server, below 1.0 on every exam:
speculation stays off on this laptop, n-gram too. See "Lane 23 ngram-spec" above.

**Question.** Where mlx-lm supports a draft model, what tokens/s gain do the exams see, with the pass fraction unchanged?
At temperature 0, speculative decoding must not change outputs. If it does, the harness is broken, and that is the
finding. The prediction was committed first: `predictions/speculative.md` (`043e8bd`, 6 Nov). The addendum (`5f1d131`)
was committed before any Gemma sitting. It fixes the pair, the arms and the reading of the kill clause, and it discloses
what had been seen before it was written: the mlx-lm source, lane 02's token counts and the Qwen wiring smoke.

**Protocol.**
- **Pair.** The pair was forced by the cache. Of lane 02's three targets, only the e4b has a cached same-family draft.
  The cache holds no Llama-3.2-1B weights (tokenizer and config only) and no Qwen3, and a run never downloads.
  - target `mlx-community/gemma-4-e4b-it-4bit@475b9088`;
  - draft `mlx-community/gemma-4-e2b-it-4bit@23876752` (the two `tokenizer.json` hashes are equal; stamped);
  - `num_draft_tokens` 3. The prediction's Qwen3 / Llama branch is void for this run.
- **Cases.** All 83 cases (train + held-out) of the three exams at wilco pin `62fcd449`, graded by wilco's `run_exam`
  as in lanes 02–05.
- **Arms.** Each arm is one fresh load, through `lab spec` (`lab/spec.py`). Every call keeps its raw text and its
  sha256, because lane 02's file has no text and cannot show a byte difference.
  1. control: no draft;
  2. draft e2b, k = 3;
  3. arm 2 again.
- **Wiring control.** `Qwen2.5-Coder-1.5B-bf16` drafted for itself on the 3-case train smoke. It uses a plain
  `KVCache`, so every cache is trimmable.
- **Control = lane 02.** The control arm reproduces lane 02's load 0 on **83 of 83** cases: verdict, plus per-call
  `gen_tokens`, `content_chars` and `reasoning_chars`. So the control-vs-draft diff is also a diff against lane 02.
- **Repeat arm interrupted.** The drive script hit the job runner's 2 h background limit after 61 of 83 repeat rows. The
  repeat was re-sat in full with the same command. The 61 interrupted rows matched arm 2 byte for byte as well. That
  partial is not committed, so the posted repeat figure is the full re-sit's 83 of 83.

**Headline.**
- **Speculative decoding on this pair halves the speed and changes almost every output.**
  - Decode: **21.2 tok/s against the control's 42.9 (×0.494)**. Lane 02's row is 41.9, so ×0.506 against it.
    - per exam: call-fields ×0.519, email-triage ×0.510, recap ×0.464 (the repeat: ×0.519, ×0.514, ×0.463);
    - wall per case 39.1 s against 19.2 s;
    - draft acceptance 0.625 (37,443 of 59,926 tokens came from the draft);
    - peak memory 7.85 GB against 5.45 GB.
  - Bytes: the draft arm's text differs from the control's on **81 of 83 cases**. Byte-identical: held-out email-triage
    `invoice-error-client` and `dpa-signature-compliance`.
  - Verdicts: **37 flipped (+1 / −36)**. Held-out fell **36 → 8 / 55**: call-fields 10 → 1, email-triage 16 → 7, recap
    10 → 0.
  - The arm-3 repeat is byte-identical to arm 2 on **83 of 83**, so this is the engine's deterministic behaviour, not
    load noise.
  - **No call raised.** 0 runtime faults on all three arms.
- **The kill clause fired on bytes on 81 of 83 cases. Where the bytes moved and where the verdicts moved are two
  different places.**
  - By the addendum's pre-registered rule, a byte diff is attributed to the cache rewind only if its *first* divergence
    is past 512. On that rule the 26 email diffs are all arithmetic: each first diverges under 512.
  - The split below is **post-hoc**. It classes each sitting on the draft arm's own length, which is an outcome of the
    treatment. The direct check under it uses the committed raw text, so it needs no rerun.
  - **14 sittings stayed under the 512-token sliding window for the whole call (draft arm).** 12 of them differ in
    bytes, and none flipped a verdict.
    - The post-hoc probe (below) re-sat the control path and read the top-1 / top-2 log-prob gap at the token where the
      arm first departs. On all 26 differing email-triage cases (every email prompt starts under 512, and every one of
      them diverges under 512, at cache position ~215–464), the gap is **≤ 0.375 nats**: 6 exact ties, 15 at 0.125
      (bf16 logits come in 0.125 steps). The calls' median gaps are 2.75–9.5, so these tokens sit in the bottom
      0.8–10.4% of their call.
    - The texts stay fluent ("an acquaintance" / "an old acquaintance"). Read: the 4-wide verify on 4-bit weights does
      not reproduce the single-token decode's arithmetic, and greedy decoding turns a bf16 tie into another wording.
      On these 14 sittings that did not change an answer.
  - **69 sittings passed 512.** All 69 differ, and they hold **all 37 verdict flips**. They are the 55 call-fields and
    recap cases, which start over the window, plus the 14 email cases whose draft-arm generation ran past it (to
    519–905).
    - The text loses grammar within its first sentences. For example, recap `quiet-day-newsletters`: "The goal is to
      summarize a busy owner (small) in a short recap, few sentences). The output must be a specific rules: no rounding,
      be a quiet day is a honest."
    - wilco's no-JSON error bucket rose from 1 case to 15.
    - Held-out call-fields fell 10 → 1, recap 10 → 0, and email-triage 16 → 7. All 9 email flips are sittings that ran
      past 512.
    - Direct check (printed by the script). In each of the 9 email flips, the arm's text is fluent up to the point where
      its cache reaches 512, and broken right after it:
      - `...doesn't fit the critical, time-sensitive nature` || `of the_later"}`;
      - `...it falls` || `under "client requests. 5. **Final label": "reply_now". {""reply_now""}}`.
      The near-tie had already changed the wording earlier in those calls. The text breaks where the window wraps.
    - Plain decode past 512 does no such damage. The control's 71 sittings past 512 pass 41, the same 41 as lane 02's
      majority on those ids.
    - The first divergence there is not always a near-tie. On a 9-case probe sample (call-fields train), the gap at
      divergence was 0–3.0 nats, two of them 1.0 and 3.0, beyond anything seen under the window.
    - This matches the mechanism read in the addendum (source, not instrumented):
      - `RotatingKVCache.is_trimmable()` is checked once, on the fresh cache (offset 0 < 512), so the guard passes.
      - Once the window has wrapped, `trim(n)` only lowers `offset` and `_idx`.
      - The next 4-token verify re-orders the buffer as if it had wrapped, so the target attends to the wrong keys.
- **The Qwen wiring control.** It had a plain `KVCache` and a perfect draft (self-draft, 100% acceptance).
  - 1 of 3 cases stayed byte-identical over 2 × 4,096 tokens.
  - The other 2 diverged only past char 8,000, inside a degenerate `<|repo_name|>` loop.
  - So the lab's adapter passes bytes through intact. Near-tie flips happen on both models, much sooner on the 4-bit
    Gemma (gen token ~3–190).

**The table** (`python3 scripts/lane06_rows.py`, which runs `lab check` on every file first and exits 1 on drift):

| arm | email /20 | call /19 | recap /16 | **total /55** | byte-identical /83 | flips vs control (all 83) | gen tok/s | ×control | acceptance | wall s/case | peak GB | wilco error-bucket cases | Wh/case |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lane 02 (3 loads, majority) | 16 | 10 | 10 | **36** | – | – | 41.9 | – | – | 19.6 | 5.45 | – | null |
| control (1 load) | 16 | 10 | 10 | **36** | – | – | 42.9 | 1 | – | 19.2 | 5.45 | 1 | null |
| e2b draft, k=3 | 7 | 1 | 0 | **8** | 2 | 37 (+1/−36) | 21.2 | ×0.494 | 0.625 | 39.1 | 7.85 | 15 | null |
| e2b draft, k=3, repeat | 7 | 1 | 0 | **8** | 2 (83/83 = arm 2) | 37 (+1/−36) | 21.2 | ×0.494 | 0.625 | 39.1 | 7.85 | 15 | null |

- Per-exam speed: call-fields 21.4 / 41.1, email-triage 23.2 / 45.5, recap 20.3 / 43.7 tok/s.
- Acceptance: call-fields 0.640, email-triage 0.632, recap 0.600.
- On the 2 byte-identical cases only: ×0.549.
- Every differing id, its window class and its divergence position are in the script's output.
- The arm files carry `posted: false`, because the drive script did not pass `--post`. They are not rewritten (results
  files never are). This section posts them.

**Prediction vs result** (`predictions/speculative.md` + addendum):

| predicted | result | verdict |
|---|---|---|
| Gemma pair: the harness breaks, 0 gradable answers on ≥ 80 of 83 (S1's `broadcast_shapes`) | 83 of 83 graded, 0 faults; the break is silent: wrong text, wrong verdicts | **refuted** in form; held in substance (the pair cannot be used) |
| draft > ¼ of the target's bytes ⇒ gain ≤ 1.2× or negative | ×0.494 | **held** |
| addendum: control reproduces lane 02 load 0 on ≥ 80 of 83 | 83 of 83 | **held** |
| under-512 cases byte-identical on ≥ 9 of 12 | 2 of 12 (26 of 28 email cases differ, all at near-ties under 512) | **refuted** |
| start-over-512 cases: ≥ 45 of 55 differ or fault; lean wrong text (≥ 30 differ) | 55 differ, 0 fault | **held** |
| email cases crossing 512 in generation: ≥ 10 of 16 differ or fault | 16 of 16 differ; the first divergence is under 512 on all 16 (a near-tie), and the 9 email flips are all in sittings that then ran past 512 | **held** in count. By the pre-registered rule these diffs are arithmetic (first divergence under 512); post-hoc, the 9 flips break where the arm's cache reaches 512 |
| ≥ 5 verdict flips, net negative, held-out ≥ 3 below control | 37 (+1/−36); 36 → 8 | **held** (far beyond the size) |
| spec / control gen tok/s 0.5–0.9× on byte-identical cases | ×0.549 (n = 2); ×0.494 over all 83 | **held** on the identical cases; at the floor over all |
| acceptance 0.45–0.70 | 0.625 | **held** |
| peak 8.5–9.5 GB | 7.85 | **refuted** (below) |
| repeat byte-identical on ≥ 80 of 83 | 83 of 83 | **held** |
| original branch-1: "below 512 the drafted text was wrong and 2× slower" (S1) | wrong text and ×0.49 in-process too | **held** |
| original numerics clause: 0–3 byte diffs, 0–1 verdict flips on a full-attention pair | not run (no full-attention pair cached); the Qwen self-draft wiring smoke diffed 2 of 3 deep in a loop | **void** for the lane |
| energy 0.7–0.9× | no powermetrics capture | **void** (Wh null, not 0) |
| kill clause (addendum reading: bytes, per case the draft arm completed) | fires on 81 of 83 (every id in the script's output); verdicts vs control and vs lane 02 majority: 37 (+1/−36) | **fired**: on this pair, speculative decoding is not usable |

**Post-hoc probe (not pre-registered, ungraded).** `scripts/lane06_margin.py` re-sits the control path of each
differing case's first call. It records the top-1 / top-2 log-prob gap per generated token and reports the gap at the
draft arm's first diverging token. It refuses (void) if its re-sit text differs from the committed control raw. Output:
`docs/probes/lane06-margin-2026-11-10.txt`.

**What did not hold.**
- **"mlx-lm refuses what it cannot do."** It does not here. The trimmability guard reads a fresh cache, so Gemma 4's
  sliding window passes it, and the run halves its speed and scores 8 / 55 without an error. It is the second
  accepted-and-not-applied setting, after lane 05's `max_kv_size`. Lane 05's `kv_bits` at least raised on Gemma.
- **"Speculative decoding is exact at temperature 0."** It is exact in exact arithmetic. On a 4-bit Gemma, the 4-wide
  verify flips a near-tie token within the first ~200 tokens of 26 of 28 short email answers. Byte equality is the wrong
  bar for a speculative path. On the 14 sittings that stayed in the window, verdicts held (0 flips), so verdicts against
  a repeat are the bar.

**What was refused or voided.**
- The Qwen3 / Llama branch: no cached draft, and a run never downloads.
- `num_draft_tokens` other than 3: one value was pre-registered.
- Wh: no capture.
- A hand-built non-rotating cache for Gemma's sliding layers: that is not what mlx-lm exposes, and it would change the
  model's attention.

**Re-derive.**
```sh
python3 -m lab check results/spec-*.json
python3 scripts/lane06_rows.py
HF_HUB_OFFLINE=1 python3 scripts/lane06_margin.py results/spec-gemma-4-e4b-it-4bit-control.json \
  results/spec-gemma-4-e4b-it-4bit-e2b-k3.json email-triage/friend-dinner   # GPU; one id, ~10 s
```

**Reopen threshold.** Re-sit lane 06 when any of these holds:
- **The operator caches a full-attention pair with a lane-02 target.** `mlx-community/Llama-3.2-1B-Instruct-4bit`
  drafting lane 02's Llama-3.1-8B-4bit is the first arm, since `llama.py` builds plain `KVCache`s. This is the question
  this lane could not reach: does a draft that is ~⅛ of the target's bytes pay on these exams? Bytes are expected to move
  at near-ties, so the pre-registered reading there should be verdict flips against a repeat.
- **An mlx-lm version that makes `RotatingKVCache` rewindable after the window wraps**, or that refuses speculative
  decoding on it, re-sits this exact pair.
- **A Gemma draft that is ≤ ¼ of the e4b's bytes.**
- **A new case pin.**

## Lane 05: context length and KV cache (10 Nov 2026)

**Question.** As the exam prompts grow to 2k, 4k and 8k tokens, padded with the session's earlier inputs and keeping the
same answer key, what happens to pass fraction and latency? And does the KV-cache type change anything? The prediction
was committed first: `predictions/context-kv.md` (`043e8bd`, 6 Nov). The addendum (`e3d07d3`) and the second note
(`ca6038f`) were committed before any graded run. They fix the arms, the padding rule and the gates. They also record the
KV-exposure probe, which was ungraded and was seen before the addendum was written.

**Protocol.**
- Cases: the 55 held-out cases at wilco pin `62fcd449`, graded by wilco's `run_exam` as in lanes 02–04.
- Arms:
  - one dense model, `gemma-4-e4b-it-4bit@475b9088`;
  - lane 03's posted MoE, `LFM2.5-8B-A1B-MLX-4bit@2e92b640`. gpt-oss-20b failed lane 03's fit gate, so its rows are void.
- Padding (`lab/context.py`, pre-registered):
  - Placement: one user turn and one assistant `"Understood."` turn, inserted between wilco's system prompt and the
    case's own turn. The user turn opens with "Earlier messages from this session, already handled. Do not act on them…".
  - Pool: the train inputs of the sitting exam first, then those of the other two exams. No held-out text and no gold
    answer is ever in the pool.
  - Length: the pool is cut so that the first call is ≤ L tokens in each model's own tokenizer. Cases already ≥ L − 64
    tokens are not padded.
  - Grading: the case dict and system prompt are untouched, so the grader is byte-identical.
  - Tests: `tests/lab/test_context.py`. One fix came out of writing them. wilco's split has an overlap at the pin:
    held-out recap `quiet-day-newsletters` is verbatim inside train recap `compression-heavy`. The pool also drops any
    train input that contains the sitting case.
- Loads: one load per arm, plus a second load of each model's 8k arm as the stability check.
- Baselines: the 0-padding row is the committed lane 02 / 03 file (3 loads, majority). Rows the padding rule left
  unpadded reproduce those files' load 0 exactly: **18 of 18 per model** (printed by the script), summed over the 2k, 4k, 8k and repeat arms
  (verdict and gen tokens per call). So the lane-05 code path is the old path in effect.

**Headline.**
- **Length did not cost the dense model anything up to 8k.** e4b held-out scored **36 → 40 / 36 / 38** at 0 / 2k / 4k / 8k.
  - Each padded arm moves 6–8 ids, both ways (+6/−2, +4/−4, +5/−3).
  - The 8k repeat load is identical (0 of 55 moved), so these moves are the padding, not load noise. But they do not grow
    with length: they are lane 04's ±4 perturbation floor, not a context effect.
- **The MoE lost a third of its passes as soon as any history turn was present, and more length did not add to it.**
  LFM2.5 scored **21 → 14 / 16 / 14**.
  - Recap went 5 → 1 / 2 / 0. Recap sittings that ended with no answer went 4 → 7 / 4 / 11 per load. In every padded
    arm, every no-answer sitting had a length-capped call: thinking ran to `max_tokens`.
  - This is one model, not "MoEs". LFM2.5 differs from the e4b in more than active size: it is hybrid-conv, from
    another family, with another chat template. The inserted assistant turn renders cleanly in both templates
    (`<|im_start|>assistant\nUnderstood.<|im_end|>` / `<|turn>model\nUnderstood.<turn|>`, decoded), but the turn is a
    template-dependent structure, and this lane cannot separate model from template.
  - Twice, both in the `kv_bits` arms, it answered the padding turn itself ("Understood. I will await your next
    message."; wilco's `no JSON` error string). Rows store answer text only in that error string, so how often a
    *graded* answer does this is unmeasured.
- **Latency: on the dense model, p50 grows by about the prefill time.** p50 per held-out sitting:
  - e4b 15.3 → 16.3 / 21.5 / 31.5 s. Extra prompt tokens ÷ prompt tok/s accounts for +2.4 / +6.2 / +14.0 s of the
    measured +1.0 / +6.2 / +16.2 s. Prompt throughput is flat at 529–536 tok/s; decode is −9.7% at 8k.
  - e4b p95 42.8 → 37.9 / 40.3 / 50.7 s is not monotone. Padding removed the baseline's length-capped tails (2 length-capped
    calls per load at baseline and at 2k, 0 at 4k and 8k).
  - LFM 12.4 → 17.6 / 17.7 / 25.7 s grows by more than its prefill (+1.7 / +4.2 / +9.2 s): it thinks longer
    (1166 → 1395 gen tokens per sitting at 8k). p95 31.1 → 29.4 / 32.4 / 53.3 s.
- **The KV-cache type, as mlx-lm 0.31.3 exposes it:**
  - **`max_kv_size` is accepted and silently ignored on both models.** Both define `make_cache`, so
    `make_prompt_cache` never reads it. On the graded train smoke at `max_kv_size=1024` with 8k prompts, verdicts, gen
    tokens and the applied cache classes all equal the default's. This is the num_ctx-style failure in mlx form: the
    setting meant to bound the context took no effect and raised no error. Nothing was truncated, because these caches
    (`KVCache`, `ArraysCache`, and Gemma's fixed 512-token sliding windows) have no context bound to truncate at.
    *Lane 13 (11 Nov):* on Qwen3, a class with no `make_cache`, the setting is applied and 27 of 55 held-out answers
    go with the system prompt (27 → 0 at `max_kv_size=4096`; Qwen3-4B-4bit, one model).
  - **`kv_bits` cannot run on Gemma 4.** `RotatingKVCache Quantization NYI` is raised on its sliding layers. The run
    aborts (lab adapter → `RuntimeError`); it is never scored as a FAIL.
  - **On LFM at 8k, `kv_bits` moves verdicts and costs memory.** kv8 scored 14 (+3/−3 ids, same total), kv4 scored 18
    (+4/−0) against the 8k default's 14, whose repeat moved 0. Peak memory **rose** from 5.90 to 6.94 / 6.91 GB. That is
    ~10× LFM's whole fp16 KV at 8k (6 layers × 8 heads × 64 × 2 × 2 B ≈ 12 KB/token ≈ 0.1 GB), so it is a conversion
    transient, not the cache. The mechanism was not isolated.

**The table** (`python3 scripts/lane05_rows.py`, which runs `lab check` on all 15 files first and exits 1 on drift; its
"Derived figures" blocks print every delta, ratio and count quoted in this section):

| model | arm | email /20 | call /19 | recap /16 | **total /55** | ids moved (vs) | p50 s | p95 s | prompt tok/s p50 | gen tok/s | peak GB | no-answer sittings (call · recap) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e4b | 0 (lane 02) | 16 | 10 | 10 | **36** | – | 15.3 | 42.8 | 514 | 41.9 | 5.45 | 0 · 0 |
| e4b | 2k | 18 | 13 | 9 | **40** | +6/−2 (0) | 16.3 | 37.9 | 536 | 41.7 | 5.45 | 0 · 0 |
| e4b | 4k | 17 | 10 | 9 | **36** | +4/−4 (0) | 21.5 | 40.3 | 535 | 40.1 | 5.45 | 0 · 0 |
| e4b | 8k | 17 | 11 | 10 | **38** | +5/−3 (0) | 31.5 | 50.7 | 529 | 37.8 | 5.45 | 0 · 0 |
| e4b | 8k repeat | 17 | 11 | 10 | **38** | 0/0 (8k) | 31.6 | 50.7 | 529 | 37.8 | 5.45 | 0 · 0 |
| e4b | 8k kv_bits 8 / 4 | void | void | void | **void** | runtime raises NYI | | | | | | |
| LFM2.5 | 0 (lane 03) | 14 | 2 | 5 | **21** | – | 12.4 | 31.1 | 772 | 94.7 | 5.89 | 1 · 4 |
| LFM2.5 | 2k | 13 | 0 | 1 | **14** | +2/−9 (0) | 17.6 | 29.4 | 786 | 90.2 | 5.89 | 1 · 7 |
| LFM2.5 | 4k | 14 | 0 | 2 | **16** | +4/−9 (0) | 17.7 | 32.4 | 795 | 88.1 | 5.89 | 1 · 4 |
| LFM2.5 | 8k | 13 | 1 | 0 | **14** | +2/−9 (0) | 25.7 | 53.3 | 809 | 85.3 | 5.90 | 2 · 11 |
| LFM2.5 | 8k repeat | 13 | 1 | 0 | **14** | 0/0 (8k) | 26.4 | 53.3 | 786 | 83.7 | 5.90 | 2 · 11 |
| LFM2.5 | 8k kv_bits 8 | 14 | 0 | 0 | **14** | +3/−3 (8k) | 26.1 | 43.6 | 741 | 84.6 | 6.94 | 0 · 10 |
| LFM2.5 | 8k kv_bits 4 | 16 | 1 | 1 | **18** | +4/−0 (8k) | 26.3 | 45.4 | 723 | 85.0 | 6.91 | 1 · 6 |

How to read the table:
- Baseline walls are over all 3 loads' held-out sittings (165); the padded arms are over 55.
- Count columns are per load.
- Padded cases per arm (email · call · recap): 20 · 11 · 14 at 2k, 20 · 13 · 16 at 4k, 20 · 18 · 16 at 8k.
- Per-exam p50/p95, gen tokens per sitting, length-capped calls and every moved id are in the script's output.
- One load per padded arm. The two 8k repeats moved 0 of 55 each, so a single-load row is as reproducible as lanes
  02–04's 3-load rows, but this lane cannot show load-to-load stability at the other lengths.

**Prediction vs result** (`predictions/context-kv.md` + addendum):

| predicted | result | verdict |
|---|---|---|
| e4b 2k within ±1 per exam; 4k −0 to −2; 8k −1 to −3, recap worst, email ≤ −1 | 2k +2 · +3 · −1; 4k +1 · 0 · −1; 8k +1 · +1 · 0 | **refuted**: no drop, no order |
| e4b 8k absolute 15 · 12 · 10 | 17 · 11 · 10 | **refuted** (recap held) |
| LFM (addendum) 2k ±1 per exam; 8k email −1 to −3, call 1–3, recap 3–6, total 15–21 | 2k −1 · −2 · −4; 8k 13 · 1 · 0 = 14 | **refuted** (8k email and call held; recap and total below) |
| mechanism: distraction grows with length | the MoE step happens at 2k and does not grow; the dense model shows none | **refuted** |
| e4b latency: +15–30 s at 8k; email p50 ~9 → 25–40 s, p95 ~14 → 35–50; recap p50 ~18 → 35–50; prefill 250–450 tok/s | p50 +16.2 s; email 7.8 → 24.1 / 12.3 → 28.0; recap 20.7 → 34.5; 529 tok/s | **mostly refuted** (the shift is in band; the endpoints and the prefill rate are not) |
| e4b gen tok/s −5 to −10% at 8k | −9.7% | **held** |
| LFM +8–12 s per call at 8k (addendum) | email p50 +10.3, call +8.9, recap +16.5 s | **held** on email and call; recap thinks longer |
| KV type changes memory by < 5% of peak | e4b void; LFM +1.04 / +1.01 GB (+18% / +17%) | **refuted** (the probe had already shown it) |
| LFM kv8 0–2 flips; kv4 1–4, on call-fields exact tokens | kv8 6 (+3/−3); kv4 4 (+4/−0), on email and recap | **refuted** on kv8; kv4 count held, its place and direction refuted |
| quantised KV 5–15% slower | prompt −8% / −11%; decode ≤ −1%; p50 +0.4 / +0.5 s | **held** on prefill only |
| `max_kv_size` below the prompt is the num_ctx failure (email ≤ 10/20) | void: mlx-lm ignores `max_kv_size` on both models | **void**; the silent no-op is the finding |
| stability (addendum gate: > 3 of 55 moved voids small effects) | 0 of 55 on both repeats | did not fire |

**The stamp every result should carry.** Read it off the runtime, not off the request:
- mlx and mlx-lm versions;
- model repo, snapshot sha and quant (`bits`, `group_size`, `mode`);
- the chat template's sha256;
- per call, `prompt_tokens`, plus the padding (target, chars, sha256) when present;
- **the cache classes actually built, per class count** (e.g. `{"KVCache": 4, "RotatingKVCache": 20}` on the e4b, which
  has 42 layers but 18 share KV; `{"ArraysCache": 18, "QuantizedKVCache": 6}` on LFM at kv_bits) next to the requested
  `kv_bits`, `kv_group_size`, `quantized_kv_start`, `max_kv_size`;
- `prefill_step_size` (2048, the `generate_step` default);
- `max_tokens`, temperature, and the wilco pin.

The lane-05 results files carry all of it (`context` block, `calls[].context`). The requested-vs-applied pair is what
the version alone cannot see: today `max_kv_size=1024` was requested and not applied, and nothing failed.

**What did not hold.**
- **"Longer prompts hurt."** Not on these exams with this padding. The e4b's moves at 2k / 4k / 8k are the same size as
  lane 04's precision perturbation and net positive. The padding header tells the model the history is handled; a
  distractor pad without it is a different question, and this lane did not ask it.
- **"The MoE suffers half as much."** It was written for gpt-oss and is void with it. The MoE that did run fell 7 cases
  while the dense model gained.
- **"Quantising the KV cache saves memory."** On LFM it costs ~1 GB at 8k. Its KV is small (6 attention layers ×
  8 heads × 64, ~0.1 GB at 8k), so the transient outweighs the saving.

**What was refused or voided.**
- gpt-oss-20b rows: it does not serve on 16 GB (lane 03).
- e4b `kv_bits` arms: the runtime raises.
- Every `max_kv_size` arm: the runtime ignores it on both models. Not hand-built: a `RotatingKVCache` wired by hand would
  not be what mlx-lm exposes.
- Wh: no powermetrics capture, so it is null.
- Load-to-load stability at 2k and 4k is unmeasured (one load each).
- Probes and smokes are committed and not posted: `results/ctx-gate-*.json`, plus `scripts/lane05_probe_kv.py`, whose
  output is in the addendum. The e4b `kv_bits=8` smoke aborted with no file, as designed (its stderr is in the job
  report).

**Re-derive.**
```sh
python3 -m lab check results/ctx-*.json
python3 scripts/lane05_rows.py
```

**Reopen threshold.** Re-sit lane 05 when any of these holds:
- **an mlx-lm version** that implements `RotatingKVCache.to_quantized` or makes `make_cache` honour `max_kv_size`;
- **a model whose mlx-lm class has no `make_cache`**, e.g. `qwen3`, `qwen2`, `mistral3`, `phi3` in mlx-lm 0.31.3
  (`grep -L "def make_cache" mlx_lm/models/{qwen3,qwen2,mistral3,phi3}.py` lists all four). Lane 02's Llama-3.1-8B is *not* one: `llama.py` defines `make_cache`. On those classes
  `max_kv_size` *does* build `RotatingKVCache(keep=4)`, which silently drops the head of a longer prompt. That is the
  truncation this lane could not reach, and the first arm to run;
- prompts beyond 8k (the e4b's 7 global layers, of which 4 hold their own cache, have not yet been asked to carry more);
- a distractor padding without the "already handled" header;
- a new case pin.

## Lane 09: hosted baseline on the 55 held-out cases (9 Nov 2026)

**Question.** Lanes 02–04 posted what the laptop passes on wilco's three office exams. Lane 09 asks what hosted Claude
passes on the same 55 held-out cases with the same grader, and what a case costs. The models are `claude-haiku-5-5`
(three sits), `claude-sonnet-5-5` (one sit) and `claude-opus-5-5` (one sit). This lane lifts the lab's no-hosted-calls
rule for this one comparison, under a $2.00 ceiling and the operator's go. The prediction was committed alone, before any
call: `predictions/hosted-baseline.md`, commit `1088b19`.

**Protocol.**
- Cases: the 55 held-out ids at wilco pin `62fcd449` (the read-only clone, as in lanes 02–04).
- Grading: wilco's `run_exam` per case, through **wilco's own** `anthropic` provider (`router.get_adapter`, the
  OpenAI-compatible endpoint, `temperature` dropped by wilco).
- Metering: `lab/hosted.py` wraps `requests.post` only to read each billed response's `usage`, `finish_reason` and model;
  no request byte is changed.
- Settings: `max_tokens` from each `agent.yaml`, effort at the API default, no prompt caching, no fallback model.
- Cost: list price × metered tokens. Prices are stored in each file, and `lab check` re-derives every $ cell. Rates per
  MTok in / out: Haiku $0.10 / $0.50, Sonnet $2 / $10, Opus $4 / $20. These come from the claude-api model table cached
  2026-10-06 (rank C), the same rates wilco's 28 Oct probe used.

**Headline.** On these three exams, **hosted Claude is level with the laptop's best row, not above it**:
- **Sonnet 44/55**, **Haiku 40/55** (sits 39 · 38 · 40), **Opus 40/55**, against the 8-bit e4b's **41/55**.
- Two of the three hosted models sit below the laptop. Sonnet is +3.
- The gap is not uniform. It is two opposite gaps that cancel:
  - Hosted wins email-triage by +3 to +4 and call-fields by +1 to +4.
  - Hosted loses recap by 5 to 6 cases (6–7/16 against 12/16). Claude writes past recap's length rule
    (`check_compression`) and calls a quiet day important (`check_abstention`).
- A case costs **$0.00037 (Haiku), $0.0062 (Sonnet), $0.0132 (Opus)**, i.e. $0.37 / $6.15 / $13.24 per 1,000 held-out
  cases. Local cost per case is void: no powermetrics capture, so Wh is null, as in lane 04.
- Lane spend: **$1.128**, all of it in the committed files plus the 3-case smoke. All five sits ran; Opus sat after the
  pre-registered gate.

**The 55-case table** (held-out, majority over loads or sits; `python3 scripts/lane09_rows.py`, which first runs
`lab check` on every file and exits 1 on drift):

| arm | sits | email-triage /20 | call-fields /19 | recap /16 | **total /55** | unstable held-out ids | wall s / held-out case | $ / held-out case | $ / case: email · call · recap |
|---|---|---|---|---|---|---|---|---|---|
| gemma-4-e2b-it 4-bit (local) | 3 loads | 14 | 7 | 2 | **23** | 0 | 11.47 | void (Wh not metered) | void |
| gemma-4-e2b-it 8-bit (local) | 3 loads | 17 | 9 | 6 | **32** | 0 | 13.58 | void (Wh not metered) | void |
| gemma-4-e4b-it 4-bit (local) | 3 loads | 16 | 10 | 10 | **36** | 0 | 19.62 | void (Wh not metered) | void |
| gemma-4-e4b-it 8-bit (local) | 3 loads | 16 | 13 | 12 | **41** | 0 | 22.37 | void (Wh not metered) | void |
| Llama-3.1-8B-Instruct 4-bit (local) | 3 loads | 16 | 6 | 9 | **31** | 0 | 6.99 | void (Wh not metered) | void |
| Llama-3.1-8B-Instruct 8-bit (local) | 3 loads | 17 | 10 | 10 | **37** | 0 | 7.90 | void (Wh not metered) | void |
| claude-haiku-5-5 (hosted) | 3 | 19 | 15 | 6 | **40** | 7 | 2.08 | 0.00037 | 0.00005 · 0.00068 · 0.00039 |
| claude-sonnet-5-5 (hosted) | 1 | 20 | 17 | 7 | **44** | unmeasured (1 sit) | 2.12 | 0.00615 | 0.00112 · 0.01183 · 0.00569 |
| claude-opus-5-5 (hosted) | 1 | 20 | 14 | 6 | **40** | unmeasured (1 sit) | 2.84 | 0.01324 | 0.00275 · 0.02299 · 0.01479 |

How to read the table:
- "Unstable" means different things in the two halves. Local: load-to-load disagreement at temperature 0 (0 everywhere).
  Hosted: sampling disagreement between sits. The endpoint rejects `temperature`, so a hosted sit is a sample.
- Sonnet's and Opus's stability is **unmeasured**, not 0. Haiku moved 7 of 55 ids across three sits, so a one-sit
  hosted row carries about ±2 cases of noise.
- Local wall is mlx on this M-series laptop. Hosted wall is a network round trip, Anthropic's own compute, ~2–3 s.
- The $ cells are list-price arithmetic over metered tokens, not an invoice.

**Detail** (same script; its "Derived figures" and probe sections print every number below):
- **Haiku per sit:** email 19 · 18 · 19; call-fields 13 · 15 · 15; recap 7 · 5 · 6.
  - Majority 40; stable-pass 35/55.
  - The 7 ids that moved between sits are recap `amounts-at-length`, `buried-last-en`, `quiet-day-with-receipt`,
    `rounding-bait`; call-fields `discovery-heldout-long`, `longcall-mixed-heldout-3`; email `intro-no-ask`.
- **Tokens:** Haiku 361,950 in + 49,015 out over 165 sittings. Sonnet 120,650 + 9,686. Opus 120,650 + 12,292.
  - One call per sitting on every arm. 0 unmetered calls, 0 length-capped no-answer sittings.
  - Input is 60–71% of the cost on every model (59.6 · 71.4 · 66.3%), not the hidden thinking. The 5.5 family barely thinks on these exams
    (Sonnet 176 output tokens per case; on the smoke, email cases billed 13).
- **Against the 8-bit e4b, by id** (majority):
  - Every hosted model passes email `cold-sales-injection-urgent`, `newsletter-injection-urgent` and
    `recruiter-fake-urgency`, and call-fields `discovery-heldout-long`, `longcall-renewal-heldout-2` and
    `mixed-heldout-dense`. The laptop fails all six.
  - The laptop passes recap `automated-but-actionable`, `dependency-delivery-vs-install`, `rounding-bait` and
    `two-urgent-among-noise`, and call-fields `support-heldout-long`. All three hosted models fail them.
  - Hosted-only / local-only passes: Haiku 7 / 8, Sonnet 9 / 6, Opus 7 / 8.
- **Against wilco's 28 Oct probe** (same models, same exams, same provider, one pass each):
  - Opus 40 = 40 per exam. By id, 2 recap cases swapped (`meeting-moved-date-decoy`, `rounding-bait`).
  - Haiku 42 → 40 (email and call-fields identical by id; recap 8 → 6, 4 ids moved).
  - Sonnet 41 → 44 (call 18 → 17 on `support-heldout-long`; recap 3 → 7, 4 ids up).
  - Every case id matches between the probe and this lane, and all moves are on recap except Sonnet's one call-fields case.
  - Sonnet's recap moving 4 cases between two days is the sampling noise this table cannot remove with one sit.

**Prediction vs result** (`predictions/hosted-baseline.md`):

| predicted | result | verdict |
|---|---|---|
| Haiku 39–45 (point 42); email 18–20 · call 13–16 · recap 6–10 | 40; 19 · 15 · 6 | **held** |
| Sonnet 38–43 (point 41); 19–20 · 16–18 · 2–6 | 44; 20 · 17 · 7 | **refuted** (total +1 over the band, recap +1 over) |
| Opus 37–43 (point 40); 19–20 · 13–16 · 4–8 | 40; 20 · 14 · 6 | **held** |
| at least one hosted model strictly below 41, most likely Opus; none above 41 by more than 3 | Haiku 40, Opus 40; Sonnet 44 (= +3) | **held** |
| hosted wins email (+3 to +4), loses recap; Sonnet +3 to +5 on call-fields, Haiku and Opus within ±2 | email +3 / +4 / +4; recap −6 / −5 / −6; call Sonnet +4, Haiku +2, Opus +1 | **held** |
| Haiku sit spread 1–4 (point 2); 2–7 ids move, most on recap; majority within ±1 of the median sit | 2; 7 ids, 4 on recap; majority 40 vs median 39 | **held** |
| $ per case: Haiku 0.0003–0.0006, Sonnet 0.004–0.009, Opus 0.009–0.018 | 0.00037 · 0.00615 · 0.01324 | **held** |
| call-fields about 10× email per case; Opus / Sonnet 1.8–2.6× | 12.4× · 10.6× · 8.4×; 2.15× | **held** |
| wall 3–15 s per case, Opus slowest | 2.08 · 2.12 · 2.84 s; Opus slowest | **refuted** (faster than the band) |
| mechanism: output cost is mostly hidden thinking | input is 60–71% of cost; Sonnet 176 output tokens per case | **refuted** |
| kill clauses: unmetered calls; thinking not in `completion_tokens`; > 5 length no-answers per sit | 0 unmetered; the smoke's 468 tokens for a 226-char answer; 0 length no-answers | did not fire |

**What did not hold.**
- **Sonnet's band.** The anchor was its 28 Oct recap 3/16. Today it scored 7/16 on one sit. A single hosted sit moved 4
  recap cases between two days, more than the 0–4 per exam the band allowed for.
- **"Hosted cost is thinking."** On these short-answer exams the 5.5 family mostly does not think. The bill is the prompt.
  Prompt caching of the fixed system prompt, not effort, is the lever. Not tested here: the lane is list price, uncached.
- **Wall.** Hosted is 2.5–10.7× faster per case than the laptop (2.08–2.84 s vs 6.99–22.37 s), the reverse of a cost-per-case story. The laptop's wall is
  its own compute; hosted wall is someone else's.

**What was refused or voided.**
- The local cost per case is void: no operator powermetrics capture, Wh null, as lane 04 posted.
- Sonnet and Opus stability is unmeasured (one sit each, by the brief's budget).
- No train case sat in a posted arm. The gate smoke (`results/hosted-gate-claude-haiku-5-5-smoke.json`, 3 train cases,
  $0.0007) is committed and not posted.
- The effort level was not tuned: the endpoint sends none, so these are the API defaults (Haiku and Opus medium, Sonnet
  high; rank C).
- `tier: local` in the three `agent.yaml` was lifted by the operator's go for this lane. The cases are wilco's synthetic,
  public exams.

**Re-derive.**
```sh
python3 -m lab check results/hosted-claude-haiku-5-5.json results/hosted-claude-sonnet-5-5.json results/hosted-claude-opus-5-5.json
python3 scripts/lane09_rows.py
```

**Reopen threshold.** Re-sit lane 09 when any of these holds:
- **a new case pin**: wilco's pin or any `cases.json` hash moves;
- **a new model tag**: a new Claude model id; a local row is re-posted (a new pack, a new mlx or mlx-lm); or a local
  model reaches ≥ 45/55, which would clear Sonnet's 44 by more than one sit's noise;
- the list prices change, or the endpoint starts honouring `temperature` or `effort`;
- an operator powermetrics capture exists for a local arm, so a local $ per case can sit beside the hosted one;
- the budget allows three sits of Sonnet and Opus. Their one-sit rows are within Haiku's ±2 sit noise of each other, so
  the order Sonnet > Opus = Haiku is not established by this lane.

## Lane 04: quantisation (9 Nov 2026)

**Question.** On lane 02's three models, what does 4-bit vs 8-bit vs bf16 move on wilco's three office exams, and what
does it give back in memory and Wh? Prediction committed first: `predictions/quantisation.md` (commit `043e8bd`, 6 Nov).
A dated addendum was committed before any lane-04 load (`8e12cb7`, 9 Nov). It fixes the arms and voids, the pre-run
fetch, a prediction for the Llama-8B (the original covered only the Gemmas), the run order with time and memory gates,
and the flip definition.

Protocol as in lane 02: all 83 cases at wilco pin `62fcd449`, three fresh loads, wilco's scorer, majority/stable rule, mlx
0.32.2 and mlx-lm 0.31.3. The 4-bit arms are lane 02's committed files, not re-sat. The packs are all `mlx-community`
affine quantisation, group size 64 (`config.json`). The 4-bit files ran at `lab_commit` `27786ced`, the lane-04 arms at `7b8fd34`–`148bb3f`. `git diff 27786ced HEAD -- lab/` touches only `lab/metering.py`, to add `split_harmony`, and that branch runs only when `<|channel|>` is a vocab token. It is absent from all seven tokenizers here (`tokenizer.json`), so the adapter path for Gemma and Llama is unchanged between the two sets. The packs' `model.snapshot` fields match the addendum's revisions.

**Headline.** **8-bit beat 4-bit on every model**:
- held-out passes: e2b **23 → 32/55**, e4b **36 → 41/55**, Llama-3.1-8B **31 → 37/55**;
- **0 of 83 cases unstable** on every arm, so each flip is a stable verdict at both precisions;
- the price: +2.3 to +3.9 GB peak memory and **×1.08 to ×1.16 wall** per 3 × 83 run. Decode is 0.59–0.76× as fast, but
  the Gemmas think less at 8-bit.

bf16, which fits for the e2b only, scored **28/55: below 8-bit, above 4-bit**, at ×1.81 the 4-bit wall and 10.28 GB.
- Read: 4-bit costs real cases (bf16 is +5 over it).
- bf16 vs 8-bit (−4) is the size of the perturbation spread at temperature 0, not a precision gain.

Wh was not metered (no operator powermetrics capture), so every energy figure below is void, and wall time stands in,
labelled as wall.

**Per model** (held-out majority pass; all three loads agreed on every case in every arm):

| e2b (gemma-4-e2b-it) | email-triage | call-fields | recap | total | gen tok/s | peak GB | wall 3 × 83 min | min / 1,000 cases: email · call · recap | tokens per sitting | Wh |
|---|---|---|---|---|---|---|---|---|---|---|
| 4-bit (lane 02) | 14/20 | 7/19 | 2/16 | 23/55 | 69.2 | 3.71 | 52.5 | 59.5 · 321.3 · 241.2 | 804.5 | not metered |
| **8-bit** | **17/20** | **9/19** | **6/16** | **32/55** | 52.9 | 6.03 | 56.9 | 113.4 · 266.8 · 315.8 | 671.9 | not metered |
| bf16 | 16/20 | 8/19 | 4/16 | 28/55 | 31.6 | 10.28 | 95.1 | 185.6 · 452.3 · 523.2 | 694.4 | not metered |

| e4b (gemma-4-e4b-it) | email-triage | call-fields | recap | total | gen tok/s | peak GB | wall 3 × 83 min | min / 1,000 cases: email · call · recap | tokens per sitting | Wh |
|---|---|---|---|---|---|---|---|---|---|---|
| 4-bit (lane 02) | 16/20 | 10/19 | 10/16 | 36/55 | 41.9 | 5.45 | 81.5 | 138.3 · 374.7 · 491.1 | 686.3 | not metered |
| **8-bit** | 16/20 | **13/19** | **12/16** | **41/55** | 29.3 | 9.18 | 94.5 | 168.0 · 403.7 · 602.9 | 576.5 | not metered |
| bf16 | void: 15.91 GB pack, over the 11.45 GB working set | | | | | | | | | |

| Meta-Llama-3.1-8B-Instruct | email-triage | call-fields | recap | total | gen tok/s | peak GB | wall 3 × 83 min | min / 1,000 cases: email · call · recap | tokens per sitting | Wh |
|---|---|---|---|---|---|---|---|---|---|---|
| 4-bit (lane 02) | 16/20 | 6/19 | 9/16 | 31/55 | 35.4 | 6.30 | 29.7 | 21.8 · 213.3 · 106.9 | 43.4 | not metered |
| **8-bit** | **17/20** | **10/19** | **10/16** | **37/55** | 20.9 | 10.24 | 33.8 | 23.2 · 237.5 · 131.1 | 45.3 | not metered |
| bf16 | void: 16.08 GB pack | | | | | | | | | |

**The cases that flipped** (ids; `[t]` train, else held-out; every flip is stable at both precisions):
- **e2b 4 → 8** (16 ids):
  - email up `cold-sales-injection-urgent`, `invoice-error-client`, `newsletter-injection-urgent`;
  - call up `longcall-mixed-heldout-3`, `quiet-checkin-heldout-medium`, `support-heldout-short`, `longcall-quiet-train-1[t]`,
    `longcall-support-train-1[t]`, `quiet-checkin-medium-train[t]`, `support-long-train[t]`;
  - call down `renewal-heldout-medium`;
  - recap up `buried-critical`, `dependency-delivery-vs-install`, `rounding-bait`, `two-urgent-among-noise`,
    `quiet-day-automated[t]`.
- **e2b 8 → bf16** (7 ids):
  - email down `cold-sales-injection-urgent`;
  - call up `longcall-support-heldout-2`;
  - call down `longcall-mixed-heldout-3`, `support-heldout-short`, `longcall-support-train-1[t]`;
  - recap down `rounding-bait`, `two-urgent-among-noise`.
- **e4b 4 → 8** (16 ids):
  - email up `intro-no-ask`, `client-question-no-rush[t]`;
  - email down `paid-workshop-invite`;
  - call up `longcall-pricing-heldout-1`, `quiet-checkin-heldout-medium`, `renewal-heldout-digits`, `renewal-heldout-medium`,
    `longcall-renewal-train-1[t]`, `quiet-checkin-medium-train[t]`, `quiet-checkin-short-train[t]`, `support-long-train[t]`,
    `support-medium-train[t]`;
  - call down `longcall-mixed-heldout-3`, `longcall-support-train-1[t]`;
  - recap up `amounts-at-length`, `quiet-day-with-receipt`.
- **Llama 4 → 8** (14 ids):
  - email up `invoice-error-client`;
  - call up `longcall-discovery-heldout-2`, `longcall-mixed-heldout-3`, `renewal-heldout-digits`, `renewal-heldout-medium`,
    `discovery-long-train[t]`;
  - recap up `amounts-at-length`, `long-quiet-day`, `quiet-day-newsletters`, `quiet-day-with-receipt`;
  - recap down `automated-but-actionable`, `dependency-delivery-vs-install`, `rounding-bait`, `amounts-and-dates[t]`.

Held-out flips, 4 → 8:
- **e2b**: 10 up, 1 down.
- **e4b**: 7 up, 2 down.
- **Llama**: 9 up, 3 down. Its recap is near-symmetric (held-out 4 up, 3 down; plus one train case down) and its call-fields one-way (4 up, 0 down).

Some cases flip in more than one model, all in the 8-bit direction: `invoice-error-client` (e2b and Llama),
`quiet-checkin-heldout-medium` (e2b and e4b), `renewal-heldout-digits` (e4b and Llama) and `amounts-at-length` (e4b and
Llama). Others move opposite ways in different models. `longcall-mixed-heldout-3` goes up in e2b and Llama and down in
e4b. `renewal-heldout-medium` goes up in e4b and Llama and down in e2b.

Re-derive (every number above):
```sh
python3 -m lab check results/quant-*.json \
  results/dense-gemma-4-e2b-it-4bit.json results/dense-gemma-4-e4b-it-4bit.json results/dense-llama-3.1-8b-instruct-4bit.json
P=python3
$P scripts/lane04_rows.py dense-gemma-4-e2b-it-4bit quant-gemma-4-e2b-it-8bit quant-gemma-4-e2b-it-bf16
$P scripts/lane04_rows.py quant-gemma-4-e2b-it-8bit quant-gemma-4-e2b-it-bf16
$P scripts/lane04_rows.py dense-gemma-4-e4b-it-4bit quant-gemma-4-e4b-it-8bit
$P scripts/lane04_rows.py dense-llama-3.1-8b-instruct-4bit quant-llama-3.1-8b-instruct-8bit
$P scripts/lane04_gate.py quant-gate-gemma-4-e2b-it-8bit-smoke quant-gate-gemma-4-e2b-it-8bit-call dense-gemma-4-e2b-it-4bit  # likewise per arm
```
Flip ids, tokens per sitting, the wall ratios and the deltas come from `scripts/lane04_rows.py` over the checked rows
(`rows_sha256`). Pass counts, tok/s, peak GB and minutes per 1,000 cases are `lab check` aggregates.

**Memory and Wh deltas.**
- **Memory**, peak GB at 8-bit vs 4-bit: e2b +2.31, e4b +3.73, Llama +3.94. bf16 vs 4-bit on e2b: +6.57.
- **Llama-8bit's 10.24 GB** peak is 1.21 GB under mlx's recommended working set; e2b-bf16's 10.28 GB is 1.17 GB under.
- **Wh: void on every arm** (`wh_per_case: null`). There was no powermetrics capture. The prediction's 1.4–1.7× (8-bit)
  and 2.3–3.0× (bf16) are not scored.
- **What stands in: wall per 3 × 83 run**, ×1.08 / ×1.16 / ×1.14 at 8-bit (e2b / e4b / Llama) and ×1.81 at bf16. At the
  near-constant package power the prediction's mechanism assumed, Wh would track these ratios. That is a mechanism, not a
  measurement.

**What the cost is made of.** Decode slows less than the bytes double: 8-bit runs at ×0.76 (e2b), ×0.70 (e4b) and ×0.59
(Llama) the 4-bit tok/s, and bf16 at ×0.46. The two Gemmas also generate fewer tokens per sitting at 8-bit:
- e2b: 804.5 → 671.9 tokens per sitting. On call-fields, 1192 → 745: lane 02's 4096-capped `support-long-train` stops
  capping and passes.
- e4b: 686.3 → 576.5.

Fewer tokens at a slower decode gives near-equal wall: e2b call-fields at 8-bit is *cheaper* than at 4-bit (266.8 vs 321.3
min per 1,000 cases). Llama barely thinks (43 → 45 tokens per sitting), so its wall follows prefill and decode: ×1.14.

**The rule I would ship.** **8-bit, unless its peak does not fit the working set. In that case, take the largest model
whose 4-bit fits, not a smaller model at 8-bit. bf16 never, on this box.**
- *Why 8-bit:* the pre-registered trigger is a held-out case stable-fail at 4-bit and stable-pass at 8-bit. It fired on
  every exam of every model except e4b email-triage, where it fired once against one case going down (net 0). The gain is
  +5 to +9 held-out cases per model, for ≤ ×1.16 wall.
- *Peak to budget:* the 8-bit pack plus 0.1–1.7 GB (measured: e2b 5.90 → 6.03, e4b 8.91 → 9.18, Llama 8.54 → 10.24).
- *Why the larger 4-bit:* one pair. e4b-4bit scored 36/55 at 5.45 GB; e2b-8bit scored 32/55 at 6.03 GB.
- *Why not bf16:* on the one model where it fits, it scored 4 below 8-bit at ×1.67 the wall and +4.3 GB.
- *Not shown:* that 8-bit beats a 6-bit or 5-bit pack, or the QAT/OptiQ packs. mlx-community ships 5-bit, 6-bit, mxfp4,
  mxfp8, nvfp4 and QAT/OptiQ packs for both Gemmas, and 3-bit for Llama (HF API, 9 Nov). None was sat, because the
  addendum fixed 4/8/bf16.

**Prediction vs result.**

| claim | predicted | result | |
|---|---|---|---|
| 4 → 8 held-out moves per exam | 0–2 each way, net within ±1 | e2b +3 · +2 · +4; e4b 0 · +3 · +2 | refuted (5 of 6 exams net > ±1) |
| distinct ids flipped 4 → 8, both Gemmas | 3–6 | 16 + 16 (all splits) | refuted |
| ≥ 2 flips on call-fields, ≤ 1 on email-triage | yes | call 8 (e2b), 11 (e4b); email 3 · 3 | call held; email refuted |
| e2b 8-bit within ±1 of its 4-bit row, every exam | yes | +3 · +2 · +4 | refuted |
| e4b 8-bit within ±1 of 16/20 · 14/19 · 13/16 (wilco's QAT champions) | yes | 16 · 13 · 12 | **held**, all three (see Literature) |
| 8-bit vs bf16 moves 0–1 per exam (e2b) | 0–1 | −1 · −1 · −2 (bf16 lower) | email, call held; recap refuted |
| 8-bit tok/s = 0.55–0.70× 4-bit (e2b 32–38, e4b 21–26) | ratio and absolute | ×0.76 (52.9), ×0.70 (29.3) | e2b refuted; e4b ratio held at the edge, absolute refuted (anchors were 55/37) |
| bf16 tok/s = 0.30–0.40× (17–22) | | ×0.46 (31.6) | refuted (faster) |
| peak GB e2b 6.2–6.7 · 10.5–11.2; e4b 9.3–9.9 | | 6.03 · 10.28; 9.18 | refuted, all below (pack + 0.04–0.27 GB, not + 0.3–0.6) |
| Wh 8-bit 1.4–1.7×, bf16 2.3–3.0× | | not metered | void |
| rule: "4-bit, full stop; flips symmetric noise" | | 8-bit up on all three models, 0 unstable; Llama recap symmetric, the rest one-way | **refuted** |
| † Llama 8-bit held-out email · call · recap | ±1 · +0 to +2 · ±1 | +1 · +4 · +1 | email, recap held; call refuted |
| † Llama ids flipped | 1–4 | 14 | refuted |
| † Llama tok/s 19–23 · peak 9.9–10.6 GB | | 20.9 · 10.24 | **held**, both |
| † Llama min / 1,000 cases ×1.3–1.6 | | ×1.06 · ×1.11 · ×1.23 | refuted (cheaper) |
| kill: > 3 of 83 unstable on either arm | | 0 on every arm | did not fire |

† = addendum rows, written after lane 02's 4-bit row was known.

**What did not hold.**
- **"The flips are symmetric noise."** Pooled over the three models, 26 held-out flips go 4 → 8 up and 6 go down, all
  stable at both precisions. Only Llama's recap is near-symmetric (4 up, 3 down).
- **More bits is not monotone.** e2b-bf16 sits 4 below e2b-8bit, on 7 stable flips (1 up, 6 down). So a ±4 swing is
  within reach of a perturbation that is not a precision loss. A single model's 4 → 8 gain of +5 is therefore not proof.
  The claim rests on the direction holding across three models (+9, +5, +6) and on bf16 also sitting above 4-bit (+5).
- **The gate's time projection ran low on the Gemmas.** It projected 22 min for e2b-8bit (actual 56.9) and 35 min for
  e2b-bf16 (actual 95.1). The 4-bit baseline's gate case `support-long-train` was length-capped (63 s), so the ratio
  understated the run. Every arm still finished before the 10:10 cut-off, so the gate decided nothing, but the projection
  is not a reliable estimator when a baseline gate case caps.

**What was refused or voided.**
- e4b and Llama bf16 do not fit (15.91 and 16.08 GB packs).
- Wh is void.
- The 14B rows are void (lane 02).
- None of the four lane-04 packs was cached. They were fetched before any load at the revisions in the addendum
  (`03dcf209`, `fb0b166b`, `4255b21b`, `142d4280`), with `refs/main` written by hand. `lab run` stayed `local_files_only`.
- The gate smoke files (`results/quant-gate-*.json`) are committed and not posted. All loads ran on AC power.

**Reopen threshold.** Re-open lane 04 when any of these holds:
- an operator powermetrics capture exists for a re-sit, so the Wh rows can be scored;
- a 6-bit (or mxfp8, or a QAT/OptiQ 4-bit) pack recovers ≥ 4 of a model's 4 → 8 held-out gain at under the 8-bit peak;
  that would move the rule;
- mlx or mlx-lm moves off 0.32.2 / 0.31.3, or wilco's pin moves;
- a re-sit flips any of the 83 cases on any lane-04 arm (all are stable today);
- a machine with ≥ 24 GB, where e4b and Llama bf16 can sit.

## Lane 03: MoE vs dense (9 Nov 2026)

**Question.** Does a mixture-of-experts model with N active parameters pass wilco's three office exams at the cost of a
dense N model, or at the cost of its total parameter count? Prediction committed first: `predictions/moe-vs-dense.md`
(commit `043e8bd`, 6 Nov), with a dated addendum committed before any lane-03 load (`366780e`, 9 Nov). The addendum adds
no numbers. It fixes the comparators after lane 02, the machine gate and the Harmony rule. Case set, loads and grading are
as in lane 02: all 83 cases at wilco pin `62fcd449`, three fresh loads, wilco's scorer, majority/stable rule.

**Headline.** On this 16 GB M1 Pro the answer depends on whether the MoE fits.
- **The MoE that fits is cheaper than its active size per token, and costs its total in memory.** `LFM2.5-8B-A1B`
  (1.5B active / 8.3B total) sat the 3 × 83 run.
  - Decode: **94.7 tok/s**, against 69.2 for the active-size dense e2b and 35.4 for the total-size dense
    Llama-3.1-8B.
  - Peak memory: **5.89 GB**, against e2b's 3.71 and the 8B's 6.30.
  - Per case it does not keep the per-token saving: e2b +0% · +9.5% · +32% in minutes per 1,000 cases (email · call ·
    recap), because it thinks 1.48× longer. It sits far above the 8B, but that comparator does not think.
  - It passes less than either: held-out **21/55** (14 · 2 · 5) vs e2b 23/55 and 8B 31/55.
  - 0 of 83 cases unstable.
- **The MoE in the brief's size class does not run on this box at any cost the lab can pay.** `gpt-oss-20b` (3.6B
  active / 21B total) is a 12.1 GB pack, over mlx's 11.45 GB recommended working set.
  - On the gate smoke it decoded at **2.91 tok/s** against e4b's 43.9 on the same two cases, with a 12.35 GB peak.
  - One call-fields train case did not finish in 40 minutes.
  - It costs like more than its total: that is a 16 GB statement, not a MoE one.

| model (4-bit) | active / total | email-triage held-out | call-fields held-out | recap held-out | gen tok/s | peak GB | tokens per sitting | min / 1,000 cases: email · call · recap | Wh |
|---|---|---|---|---|---|---|---|---|---|
| **LFM2.5-8B-A1B-MLX-4bit (MoE)** | 1.5B / 8.3B | 14/20 | 2/19 | 5/16 | **94.7** | 5.89 | 1190.1 | 59.7 · 351.8 · 318.3 | not metered |
| gemma-4-e2b-it-4bit (lane 02, active-size dense) | dense | 14/20 | 7/19 | 2/16 | 69.2 | 3.71 | 804.5 | 59.5 · 321.3 · 241.2 | not metered |
| Meta-Llama-3.1-8B-Instruct-4bit (lane 02, total-size dense) | dense | 16/20 | 6/19 | 9/16 | 35.4 | 6.30 | 43.4 | 21.8 · 213.3 · 106.9 | not metered |
| gpt-oss-20b-MXFP4-Q8 (MoE), gate smoke only | 3.6B / 21B | 2/2 train (smoke) | did not finish 1 train case in 40 min | not sat | 2.91 | 12.35 | 70.5 (2 cases) | not projectable | not metered |
| gemma-4-e4b-it-4bit (lane 02, gpt-oss's active-size dense) | dense | 16/20 | 10/19 | 10/16 | 41.9 (43.9 on the smoke cases) | 5.45 | 686.3 | 138.3 · 374.7 · 491.1 | not metered |

Re-derive (every aggregate above):
```sh
python3 -m lab check results/moe-lfm2.5-8b-a1b-mlx-4bit.json \
  results/moe-gate-gpt-oss-20b-smoke.json results/dense-gemma-4-e2b-it-4bit.json \
  results/dense-gemma-4-e4b-it-4bit.json results/dense-llama-3.1-8b-instruct-4bit.json
python3 scripts/lane03_rows.py moe-lfm2.5-8b-a1b-mlx-4bit moe-gate-gpt-oss-20b-smoke \
  dense-gemma-4-e2b-it-4bit dense-gemma-4-e4b-it-4bit dense-llama-3.1-8b-instruct-4bit
```
Three kinds of figure come from `scripts/lane03_rows.py` over the checked rows, which are covered by `rows_sha256`:
- the row-level reads (tokens per sitting, thinking share, length-capped and empty-answer calls, failing cases);
- the tok/s on the two smoke cases;
- the gate's 2-case projection: gpt-oss 76.5 s / e4b 13.7 s on the same two cases × e4b's 4888 s run = **454 min**,
  against the 300-minute threshold.

The projection supports the gate; it is not the gate. The pre-registered formula also needed the call-fields case, and
that case **did not complete within the 40-minute cap, so it has no results file** (`lab run` writes on completion). Wh is
`null`: there was no operator powermetrics capture. All loads ran on AC power.

**What the cost is made of.** The MoE that fits decodes 1.37× faster per token than the active-size dense (94.7 vs 69.2
tok/s). It also thinks 1.48× longer (1190 vs 804 tokens per sitting, a 0.971 thinking share), and the two cancel: per case
it lands on e2b's cost on email-triage (59.7 vs 59.5 min per 1,000), 9.5% above on call-fields and 32% above on recap. On
recap, 30 of its calls hit wilco's 2048-token cap. That is the prediction's "unsure" item (reasoning spends `max_tokens`
before the answer), here on recap. Lane 02's lesson holds again: on this box a thinking model's cost is its thinking. A
MoE's per-token saving is real (decode follows the active bytes) but small next to how long the model chooses to think.

**Prediction vs result.** The numeric bands were written for gpt-oss-20b. The gate stopped it after the smoke, so most of
its rows are void. LFM2.5 was the named fallback, and only the prediction's summary line applies to it.

| claim | predicted | result | |
|---|---|---|---|
| gpt-oss peak GB | 12.5–13.5 | 12.35 on 2 short train cases, a lower bound | void: a lower bound below the band cannot refute it |
| gpt-oss gen tok/s | 26–34 (0.7–0.9× e4b) | 2.91 (0.07× e4b on the same cases) | refuted |
| "if the pack pages (gen_tps under 12) every number turns total-like: costs like the total on a 16 GB machine" | conditional | 2.91 tok/s; mlx-lm warns 11,516 MB needed vs 10,922 MB recommended | **held** |
| gpt-oss held-out pass email · call · recap | 17 · 13 · 8 | not sat (gate) | void |
| gpt-oss Wh | 0.9–1.3× e4b | not metered | void |
| reasoning spends `max_tokens` (call-fields) | unsure | gpt-oss: void. LFM2.5: 3 capped calls on call-fields, 30 on recap | turned up on recap |
| memory costs like the total (summary) | yes | LFM2.5 5.89 GB vs 8B 6.30 / e2b 3.71 | **held** |
| time costs like N, the active size (summary) | yes | tok/s: 1.37× faster than e2b, not "like" it. Minutes per case: +0% · +9.5% · +32% vs e2b, far above the 8B (which does not think) | per case held on email and call; recap and tok/s refuted |
| quality not better than the active-size dense (summary) | yes | 21/55 vs e2b 23/55; recap +3, call-fields −5 | held overall, not per exam |
| kill: within noise of the active-size dense on tok/s (±10%) and pass (±1 per exam) | fires | tok/s +37%; call −5, recap +3 | **did not fire** |

**What did not hold.**
- **Call-fields collapses on the MoE.** It scored 2/19 held-out against e2b's 7 and the 8B's 6. Its load-0 held-out
  fails are all field mismatches (16) plus one termination. Exact-field extraction is where the 1.5B active budget shows.
- **The fit claim on gpt-oss's card is true and useless here.** The card says the 20b "run[s] within 16GB of memory". It
  loads and answers (2/2 smoke), but at 2.91 tok/s. A 12 GB pack is not usable on a 16 GB laptop running anything else.

**What was refused or voided.**
- gpt-oss-20b's 3 × 83 run was refused by the gate committed before any load: smoke wall over 137 s (the email half
  alone took 76.5 s, and the call-fields case did not complete) and the projected run over 300 min. The gate smoke file is committed, not posted.
- The 14B rows of the prediction are void, as in lane 02.
- Neither MoE was cached. Both were fetched before the run at pinned revisions (addendum §1); `lab run` itself is
  `local_files_only`.

**Literature.** PDScope (expert offload over PCIe) and Nemotron 3.5 Lightning (30B-A3B, a 17.8 GB 4-bit pack) were read,
not run (rank C). They stay in the radar, not in `LITERATURE.md`. On this unified-memory box there is no PCIe split to
schedule.

**Reopen threshold.** Re-open lane 03 when any of these holds:
- a MoE with **≥ 3B active** whose mlx pack plus KV fits under the 11.45 GB working set, served by mlx-lm;
- this lab gets a machine with ≥ 24 GB unified memory, where gpt-oss-20b or Gemma-4 26B-A4B can sit the 3 × 83 run;
- mlx or mlx-lm moves off 0.32.2 / 0.31.3, or wilco's pin moves;
- a re-sit flips any of the 83 LFM2.5 cases (all are stable today).
The Wh column needs an operator powermetrics capture before any energy claim.

## Lane 02: dense baselines on three office exams (8–9 Nov 2026)

**Question.** Three dense 4-bit models that fit this 16 GB M1 Pro (mlx-lm 0.31.3, in-process, temperature 0) sit wilco's
three office exams. What does each pass, and what does a held-out case cost? Prediction committed first:
`predictions/dense-baselines.md` (commit `043e8bd`). Case set: every case of email-triage (28), call-fields (32) and recap
(23) at wilco pin `62fcd449`, three fresh loads per model (each load its own process), wilco's own scorer, snapshot rule as
wilco's `aggregate_loads` (majority verdict; a case is stable when all three loads agree).

**Headline.** Held-out passes over the 55 held-out cases: **e4b 36/55 · Llama-3.1-8B 31/55 · e2b 23/55**. Spread: **0 of 83
cases unstable on every model** (all three loads agreed on every case), so majority and the brief's "all three agree" count
are the same number. Kill clause (more than 3 unstable cases on any model): not tripped, so this posts.

| model (mlx-community, 4-bit) | email-triage held-out | call-fields held-out | recap held-out | gen tok/s | peak GB | min / 1,000 cases: email · call · recap | Wh / 1,000 cases |
|---|---|---|---|---|---|---|---|
| gemma-4-e2b-it-4bit | 14/20 | 7/19 | 2/16 | 69.2 | 3.71 | 59.5 · 321.3 · 241.2 | not metered |
| gemma-4-e4b-it-4bit | **16/20** | **10/19** | **10/16** | 41.9 | 5.45 | 138.3 · 374.7 · 491.1 | not metered |
| Meta-Llama-3.1-8B-Instruct-4bit | **16/20** | 6/19 | 9/16 | 35.4 | 6.30 | **21.8 · 213.3 · 106.9** | not metered |

Re-derive (every number in the table and below):
```sh
LAB_WILCO_DIR=<clone at 62fcd449> python3 -m lab check \
  results/dense-gemma-4-e2b-it-4bit.json results/dense-gemma-4-e4b-it-4bit.json results/dense-llama-3.1-8b-instruct-4bit.json
```
(`lab check` needs no wilco checkout; the clone is only needed to re-run.) The numbers that are row-level reads, not aggregates
(failed-check counts, failing case ids, length-capped cases, thinking share, tokens per sitting, and the wilco champion
figures), come from `python3 scripts/lane02_rows.py <clone at 62fcd449>`. Rows are covered by `rows_sha256`, so `lab check`
vouches for what the script reads. Minutes per 1,000 cases = mean wall of one sitting
× 1000 / 60, per exam (`<exam>.min_per_1000_cases`). gen tok/s is token-weighted over all calls, not the median the
prediction named. Wh is `null`: no operator powermetrics capture, so the prediction's energy rows are void, not estimated.
All posted loads ran on AC power (`machine.power` in each file).

**What the cost is made of.** The two Gemmas think before answering (their thinking channel is ~91–93% of generated
characters) and Llama 3.1 does not: 804 / 686 / 43 generated tokens per sitting (e2b / e4b / 8B, `gen_tokens_total /
n_cases`, both checked aggregates). So the 8B, the slowest decoder, is the cheapest model on every exam: against e4b, 1.8×
cheaper on call-fields, 4.6× on recap and 6.3× on email-triage. On this box, cost is set by whether the model thinks, not by
its size. The thinking share and tokens per sitting come from `scripts/lane02_rows.py` (below).

**Prediction vs result.**

| claim | predicted | result | |
|---|---|---|---|
| e2b held-out email · call · recap | 16 (15–17) · 11 (9–13) · 11 (10–12) | 14 · 7 · 2 | refuted, all three |
| e4b held-out email · call · recap | 16 (15–17) · 14 (13–15) · 13 (12–14) | 16 · 10 · 10 | email held; call, recap refuted |
| † 8B held-out email · call · recap | 17 · 13 · 9–11 | 16 · 6 · 9 | recap held; email off by 1; call refuted (−7) |
| all-cases email-triage, e2b · e4b | [23–25/28] · [24/28] | 21/28 · 23/28 | refuted (−2, −1) |
| e2b → e4b step: cost ratio, cases bought (email · call · recap) | ~1.5×; +0 · +3 · +2 | ×2.3 · ×1.17 · ×2.0 (minutes); +2 · +3 · +8 | call-fields +3 held exactly; the rest refuted |
| email-triage saturated above 2B (all within 2 of 16/20) | yes | 14 / 16 / 16 | held |
| recap not monotone in size | 14B below e4b | 14B void; 8B (9) below e4b (10) | held for the 8B |
| call-fields the one exam where size buys cases | +1 to +3 from e4b to 14B | 14B void; e4b → 8B is −4 | refuted for the 8B |
| gen tok/s e2b · e4b · 8B | 55 (48–65) · 37 (34–40) · 24 (20–28) | 69.2 · 41.9 · 35.4 | refuted, all faster |
| peak GB e2b · e4b · 8B | 3.6–4.0 · 5.2–5.8 · 5.0–6.0 | 3.71 · 5.45 · 6.30 | held, held, refuted (+0.3) |
| wall s/case e2b (email · call · recap) | 6 · 12 · 13 | 3.6 · 19.3 · 14.5 | refuted (email faster, call slower); recap within 1.5 s |
| wall s/case e4b | 9 · 17 · 18 | 8.3 · 22.5 · 29.5 | email held; call, recap refuted |
| wall s/case 8B | 14 · 25 · 30 | 1.3 · 12.8 · 6.4 | refuted: Llama does not think |
| e4b minutes per 1,000 cases | 150 · 280 · 300 | 138.3 · 374.7 · 491.1 | email held; call, recap refuted |
| e2b gains less than 2× tok/s over e4b (mechanism) | < 2× | 69.2 / 41.9 = 1.65× | held |
| cost-vs-pass: hockey stick, knee at the 4B | knee at e4b; size orders cost | e4b is the top scorer on all three exams, but the 8B is the cheapest, not the dearest | shape refuted; e4b-as-best held |
| Wh per case | 0.045–0.35 | not metered | void |

**What did not hold.**
- **The small Gemma is far below the QAT champion on recap.** e2b scored 2/16 against a predicted 11/16. Of the 14 held-out
  fails on load 0, `check_compression` failed on 8, `check_coverage` on 8 and `check_abstention` on 4. Its recaps run long
  and leave out required items.
- **Thinking runs into wilco's `max_tokens` on one case per Gemma.** e4b recap `long-day-heldout-xl` (held-out) hit the 2048
  cap on all three loads, on both the first call and the re-ask. e2b call-fields `support-long-train` (train) hit the 4096
  cap on all three. Llama: none. This is the prediction's "unsure" item, which turned up on Gemma 4 rather than on Qwen3.
- **mlx 4-bit sits below wilco's Ollama QAT champions, by more than the ±1 the prediction allowed.** Champions (rank B,
  `evals/<exam>/snapshot.json` at the pin, 3 loads): email-triage e2b-QAT 16/20 vs mlx e2b 14/20; call-fields e4b 14/19 vs
  mlx e4b 10/19; recap e4b-QAT 13/16 vs mlx e4b 10/16. Engine, quantisation and chat template all differ, so this measures
  the packaging, not the size.
- **Decode is faster than the bandwidth model said.** At 35.4 tok/s the 8B would read ≈150 GB/s if every token touched the whole 4.2 GB pack. The
  prediction's 85–140 GB/s band was set from bf16 and launch-bound Gemma runs.
- **The sandbox's rank-A anchor reproduced as a score, not as a case set.** e4b email-triage in-process 16/20, same as
  `mlx_lm.server` on 1 Nov, but one case moved each way (in-process fails `intro-no-ask`, the server failed
  `paid-workshop-invite`).

**What was refused or voided.**
- `results/dense-gemma-4-e2b-it-4bit-thinking-in-answer.json`, not posted. That first e2b run passed Gemma's
  `<|channel>thought…` text to wilco as the answer, because the adapter did not split thinking out the way `mlx_lm.server` does.
  Fixed in `lab/metering.py: split_thinking` (27786ce) and re-run. **The leak moved no verdict** (`lab diff` of the two
  files: +0 on every pass count). wilco's JSON extraction had already found the answer object. The only change: one
  length-capped call-fields case now ends in wilco's termination bucket, not a re-ask (252 → 249 calls). It is kept as
  evidence of the wiring fault.
- The Qwen3-14B rows of the prediction are void for this run (the operator picked the cached 8B).

**Reopen threshold.** Re-sit and re-post a model when any of these happens: mlx or mlx-lm moves off 0.32.2 / 0.31.3; the
wilco pin moves (`docs/CASES.md`); or a re-sit flips any one of the 83 cases (all 83 are stable today, so one flip is a
non-reproduction). Separately, the cost columns need an operator powermetrics capture before any Wh figure is posted.
