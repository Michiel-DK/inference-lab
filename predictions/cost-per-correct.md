# cost-per-correct

Lane 19 (stub written 25 Nov 2026 by the scope job; this file committed 30 Nov 2026 by the lane, before anything is computed):
at what review cost per miss does a hosted model cost less in total than the laptop, and is the pass gap behind it real? Reader
question B5, studio path, publish level. Who it is for: the operator, deciding which model a flow-studio quote names for a triage
or field-extraction step. No model is loaded or called; no key is used; committed files and the private-radar-repo price ledger only.

origin: {"kind": "repo", "url": "https://github.com/RightNow-AI/inference-cost-truth", "label": "RightNow AI inference-cost-truth ('874 verified price rows across 24 providers', licence NOASSERTION, last push 18 Sep 2026): the question taken, not the data; our prices are the metered costs in the lab's hosted results and the private-radar-repo daily ledger"}

**Step 0 (literature at [F]).** `docs/literature-2026-11-26-early-exit-cost.md` (26 Nov 2026) ranks both papers this lane leans on at
[F]: Kapoor et al., *AI Agents That Matter*, `2407.01502` (§2.5 of the read) and Chen, Zaharia & Zou, *FrugalGPT*, `2305.05176` (§2.6).
Its section 0 and section 4: no [F] row reports hosted against local per correct answer with a review cost on short tasks, so the
stop rule does not fire; neither paper defines "cost per correct answer", so there is no definition of theirs to adopt.

## Amendments (dated, applied openly before this commit)

**27 Nov 2026, operator decision `lab-inf-17-lit-early-exit-cost-amend19` (A: amend), copied unchanged from the brief:**

> Lane 17's full read (`docs/literature-2026-11-26-early-exit-cost.md` in this lab, the section that sets lane 19 against the papers)
> asks for four changes. Make them openly: copy this paragraph into `predictions/cost-per-correct.md` as a dated note above the stub,
> before the prediction commit, and change the stub's wording only where a point below names it. (1) Name r* "the review cost per miss
> above which the hosted model costs less in total (local unpriced)", not "cheaper per correct answer". (2) Post input and output token
> counts beside every dollar figure. (3) Report the accuracy and cost pair per model, as the read's cost-aware evaluation papers do.
> (4) Mark every row that rests on a single sit as a single sit. Use the read's own wording where it gives one; where the read and this
> paragraph differ, the read wins and the report says so. What is computed does not change.

**30 Nov 2026, operator on merging inference-lab #19 ("merge, corrected"): run with the changed arms; apply the read's section 4.**
Applied here, in the read's wording where it gives one:

1. **Name.** `r*` is "the review cost per miss above which the hosted model costs less in total (local cost left unpriced)" (read §4;
   the read's wording "local cost left unpriced" is used over the 27 Nov paragraph's "local unpriced": the read wins). With N cases,
   P passes, C dollars and a review cost r per miss, total cost is `C + r (N − P)`; hosted is cheaper in total when
   `r > (C_h − C_l) / (P_h − P_l)`. The stub's `r* = C_h / Δpass` sets `C_l = 0`; the local cost is unpriced and `≥ 0`, so **`r*` is an
   upper bound on the total-cost crossover, not a cost per correct answer.** Because the PR title keeps "per correct answer", `P_l / N`
   and the per-correct crossover `r* · P_l / N` (read §4, change 1) are shown beside it as a second column. Neither column changes a
   "below €0.50" reading (both are ≤ r*).
2. **Tokens.** Input and output token counts are posted beside every dollar figure (AI Agents That Matter §4, read §4 change 2).
3. **Pareto view.** Accuracy (held-out majority passes) against dollars per case, per model and per exam, with repeats and a range where
   they exist (AI Agents That Matter §2, Table A1; read §4 change 3).
4. **Single sits.** Sonnet and Opus are **single sits**; Haiku has three. Every Δpass resting on a single sit says so (read §4 change 3).
5. **Not tested.** A cheap-first cascade ("cheap first, hosted on doubt", FrugalGPT; AI Agents That Matter's escalation baseline) is
   **not** what this lane tests: a cascade needs a scoring function and model calls, and this lane loads no model. The post says it
   was not tested, not that it was considered and found worse (read §4 change 5).
6. **Price sources.** The private-radar-repo ledger is the second price column; `inference-cost-truth` adds no column (dated 31 Jul, carries
   no accuracy; read §4 change 4).
7. **Currency (lane's own note, no source).** Hosted dollars are USD; the decider's line is in EUR. No FX rate is in a committed file,
   so the comparison is made at parity (1 € = 1 $) and labelled so; at any rate where 1 € buys at least 1 $, parity can only understate
   the review cost in dollars. ⚠️ the live EUR/USD rate is not checked here.

8. **Which local row the decider reads (lane's own note, fixed before any number is computed).** The decider line says the interval
   must exclude zero "over the **best local row**"; the stub pre-registers `champion-e4b-8bit` as the comparator and keeps calib4 as a
   sensitivity row. Per exam the best committed local row is calib4 (17 · 14 · 12 against 16 · 13 · 12). So: the 12 pairs (3 hosted ×
   email, call against both local rows; recap against both is decided) are all computed; the comparisons against the champion stay the
   pre-registered result the prediction bullets are scored on; **the decider's €0.50 reading uses the calib4 intervals**. A pair that
   clears zero against the champion only is reported as "held against the comparator; local stays the default per the decider".
9. **Bootstrap rule (fixed before any number is computed).** Held-out cases only. Per exam and per pair, the unit is the per-case verdict
   difference `d_i = hosted_pass_i − local_pass_i ∈ {−1, 0, 1}`, where a row's verdict is its majority over its sits or loads (Haiku: 3
   sits, which gives its posted 19 · 15 · 6; the local rows: 3 loads). One resample draws the exam's n case ids with replacement and sums
   `d_i`; 10,000 resamples, `random.Random(19)` (seed fixed in the script), one generator stream per pair in a fixed order. Interval: the
   percentile bounds, lower = the 251st smallest of the 10,000 sums, upper = the 9,750th smallest. **"Excludes zero" means lower > 0,
   strictly** (or upper < 0). The discordant counts (cases hosted wins, cases local wins) are posted beside each interval. Haiku's
   per-sit Δpass (each sit's held-out passes against the local majority) is the sit spread.

What is computed does not otherwise change. The stub below is the scope job's text; the only wording changed is the `r*` sentence in
"What is computed" (amendment 1), marked `[amended 30 Nov]`.

## Prediction

> # cost-per-correct
>
> Lane 19, written 25 Nov 2026 by the scope job, from committed files only. Reader question B5. Origin: the object in the brief.
>
> ## Prediction
> **What is computed.** Per exam (email-triage 20, call-fields 19, recap 16 held-out cases) and per pair (each hosted row against the
> pre-registered local comparator `champion-e4b-8bit`, the house-rule champion; `calib4-gemma-4-e4b-it-qat-mixed` is a sensitivity
> row only, since it was scored under contention and choosing the best local row after the fact would inflate the local side): the hosted model's metered dollars per case
> from its own results file; the local row's dollars per case reported as **unpriced** (electricity is not metered on this box,
> LESSONS rows), never 0; Δpass = hosted passes − local passes; the **crossover** r* = hosted dollars for the exam's cases / Δpass, the
> review cost per miss above which the hosted model costs less in total (local cost left unpriced) `[amended 30 Nov]` (only where
> Δpass > 0; where Δpass ≤ 0 the local row
> dominates and r* is "none"). Interval: a paired bootstrap over cases (10,000 resamples, seed fixed in the script) on Δpass, and for
> Haiku the spread of Δpass over its three sits. A second price column re-prices the hosted tokens at the newest private-radar-repo ledger rate
> (tagged `(ledger <date>)`; the metered column is tagged `(metered 9 Nov)`).
> **Anchors, not predictions** (computed by the scope job on 25 Nov from the committed per-exam `heldout_majority_pass` and
> `cost_usd_per_case` at `origin/main` cd91e60; the lane re-derives them and kill 1 fires on any difference). Against
> `champion-e4b-8bit` (email 16, call 13, recap 12): Haiku email +3, r* $0.0004; call +2, r* $0.0064; Sonnet email +4, r* $0.0056;
> call +4, r* $0.0562; Opus email +4, r* $0.0137; call +1, r* $0.4368; recap: every hosted row is below 12 (6, 7, 6), r* none.
> Against the calib4 sensitivity row (17, 14, 12): Opus call becomes Δ 0 (r* none), the rest move by under 2x. So every r* that exists
> is below €0.50 by construction of the prices: the arithmetic is decided, and the open quantity is the noise behind each Δpass.
> **Prediction (the open part, unsure).**
> - Of the six email and call pairs, 0 to 2 have a paired 95% bootstrap interval on Δpass that excludes zero (Sonnet's +4 pairs are
>   the candidates). The ±4 single-model floor of the quantisation row and one hosted sit moving ±2–4 cases (LESSONS hosted row) are
>   why most should not.
> - Haiku's three sits: its Δpass on email and call spans at least 2 cases across sits.
> - The ledger column moves no r* by more than 30% from the metered one.
> - Decider reading: local stays the default on recap by construction; on email and call, hosted becomes the default only where an
>   interval excludes zero.
> **Kills.** (1) A re-derived pass count or metered $/case differs from its committed file: the post is the discrepancy. (2) Fewer than
> two exams have a hosted row with Δpass > 0: there is no crossover to report; the post says local dominates and stops.
> **What this cannot say.** The cost of a miss in a client's business (the €30 an hour is our assumption, shown as a parameter); the
> laptop's own cost per case; anything outside these 55 cases; flows (the flow replays in private-flow-repo are the follow-up).

## Mechanism

> On short-answer exams the hosted bill is mostly input tokens and is a fraction of a cent per case, so any review cost above a few
> cents makes the model with more correct answers cheaper per correct answer. The deciding quantity is therefore the pass gap and its
> noise, not the price: a gap within one sit's spread means the cheaper-per-correct reading is not evidence.

(The Mechanism is the scope job's text unchanged; the 27 Nov paragraph's point 1 names `r*` only, so "cheaper per correct answer" in
the mechanism stays as written and is read with amendment 1: the per-correct crossover is `r* · P_l / N`, lower than `r*`.)
