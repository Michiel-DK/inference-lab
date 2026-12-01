# cost-per-correct: the table

Written by `scripts/lane19_cost.py`; `--check` re-derives it. No model loaded or called. Hosted dollars are (metered 9 Nov) (the hosted results files' own token counts at their committed list prices) and (ledger 2026-11-30) (the same tokens at the public list prices in `prices.tsv`). Local dollars: **unpriced** (electricity not metered), never 0. Tokens per case are per sitting (Haiku: mean over its 3 sits). **single sit** marks a row resting on one sit. r* = the review cost per miss above which the hosted model costs less in total (local cost left unpriced): an upper bound on the total-cost crossover, not a cost per correct answer; r*·P_l/N is the per-correct crossover. A cheap-first cascade is not tested here.

## Accuracy against dollars (Pareto view), held-out majority passes

| row | sits | email /20 | call /19 | recap /16 | total /55 | $/case (metered 9 Nov) | $/case (ledger 2026-11-30) | input tok/case | output tok/case |
|---|---|---|---|---|---|---|---|---|---|
| `hosted-claude-haiku-5-5` | 3 sits | 19 (18–19) | 15 (13–15) | 6 (5–7) | 40 (38–40) | 0.00037 | 0.00037 | 2194 | 297 |
| `hosted-claude-sonnet-5-5` | 1 (single sit) | 20 | 17 | 7 | 44 | 0.00615 | 0.00615 | 2194 | 176 |
| `hosted-claude-opus-5-5` | 1 (single sit) | 20 | 14 | 6 | 40 | 0.01324 | 0.01324 | 2194 | 223 |
| `champion-e4b-8bit` | 3 loads | 16 | 13 | 12 | 41 | unpriced | unpriced | 1500 | 568 |
| `calib4-gemma-4-e4b-it-qat-mixed` | 3 loads | 17 | 14 | 12 | 43 | unpriced | unpriced | 1500 | 606 |

Hosted ranges in brackets are min–max over sits. Local rows: 3 loads each (0 unstable verdicts across loads, LESSONS rows), so a load is not a sample.

## Pairs: Δpass, its paired 95% bootstrap interval, r*

| hosted | local | exam | Δpass (wins/losses) | 95% CI | Haiku per-sit Δ | $ for exam (metered 9 Nov) | in/out tok per case | r* $ (metered 9 Nov) | r* $ (ledger 2026-11-30) | P_l/N | r*·P_l/N $ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| haiku | `champion-e4b-8bit` (comparator) | email-triage | +3 (3/0) | [0, 6] | +3, +2, +3 | 0.0011 | 343 / 41 | 0.0004 | 0.0004 | 0.80 | 0.0003 |
| haiku | `champion-e4b-8bit` (comparator) | call-fields | +2 (4/2) | [-3, 7] | +0, +2, +2 | 0.0129 | 4512 / 452 | 0.0064 | 0.0064 | 0.68 | 0.0044 |
| haiku | `champion-e4b-8bit` (comparator) | recap | -6 (0/6) decided by construction | [-10, -2] **excl. 0** | -5, -7, -6 | 0.0063 | 1754 / 434 | none | none | 0.75 | none |
| haiku | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | email-triage | +2 (3/1) | [-2, 6] | +2, +1, +2 | 0.0011 | 343 / 41 | 0.0005 | 0.0005 | 0.85 | 0.0005 |
| haiku | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | call-fields | +1 (3/2) | [-3, 5] | -1, +1, +1 | 0.0129 | 4512 / 452 | 0.0129 | 0.0129 | 0.74 | 0.0095 |
| haiku | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | recap | -6 (0/6) decided by construction | [-10, -2] **excl. 0** | -5, -7, -6 | 0.0063 | 1754 / 434 | none | none | 0.75 | none |
| sonnet (single sit) | `champion-e4b-8bit` (comparator) | email-triage | +4 (4/0) | [1, 8] **excl. 0** | – | 0.0224 | 343 / 43 | 0.0056 | 0.0056 | 0.80 | 0.0045 |
| sonnet (single sit) | `champion-e4b-8bit` (comparator) | call-fields | +4 (5/1) | [0, 8] | – | 0.2247 | 4512 / 281 | 0.0562 | 0.0562 | 0.68 | 0.0384 |
| sonnet (single sit) | `champion-e4b-8bit` (comparator) | recap | -5 (0/5) decided by construction | [-9, -2] **excl. 0** | – | 0.0910 | 1754 / 218 | none | none | 0.75 | none |
| sonnet (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | email-triage | +3 (3/0) | [0, 6] | – | 0.0224 | 343 / 43 | 0.0075 | 0.0075 | 0.85 | 0.0063 |
| sonnet (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | call-fields | +3 (3/0) | [0, 6] | – | 0.2247 | 4512 / 281 | 0.0749 | 0.0749 | 0.74 | 0.0552 |
| sonnet (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | recap | -5 (0/5) decided by construction | [-9, -2] **excl. 0** | – | 0.0910 | 1754 / 218 | none | none | 0.75 | none |
| opus (single sit) | `champion-e4b-8bit` (comparator) | email-triage | +4 (4/0) | [1, 8] **excl. 0** | – | 0.0550 | 343 / 69 | 0.0137 | 0.0137 | 0.80 | 0.0110 |
| opus (single sit) | `champion-e4b-8bit` (comparator) | call-fields | +1 (3/2) | [-3, 5] | – | 0.4368 | 4512 / 247 | 0.4368 | 0.4368 | 0.68 | 0.2989 |
| opus (single sit) | `champion-e4b-8bit` (comparator) | recap | -6 (0/6) decided by construction | [-10, -2] **excl. 0** | – | 0.2366 | 1754 / 389 | none | none | 0.75 | none |
| opus (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | email-triage | +3 (3/0) | [0, 6] | – | 0.0550 | 343 / 69 | 0.0183 | 0.0183 | 0.85 | 0.0156 |
| opus (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | call-fields | +0 (3/3) | [-5, 5] | – | 0.4368 | 4512 / 247 | none | none | 0.74 | none |
| opus (single sit) | `calib4-gemma-4-e4b-it-qat-mixed` (best local (decider)) | recap | -6 (0/6) decided by construction | [-10, -2] **excl. 0** | – | 0.2366 | 1754 / 389 | none | none | 0.75 | none |

## Review-cost sweep (total cost per exam, € per miss at parity; `+u` = local electricity, unpriced; `local*` = local is cheaper before u, or tied)

| hosted | local | exam | €0.05 | €0.10 | €0.25 | €0.50 | €1.00 | €2.00 |
|---|---|---|---|---|---|---|---|---|
| haiku | champion | email-triage | hosted (0.05 vs 0.20+u) | hosted (0.10 vs 0.40+u) | hosted (0.25 vs 1.00+u) | hosted (0.50 vs 2.00+u) | hosted (1.00 vs 4.00+u) | hosted (2.00 vs 8.00+u) |
| haiku | champion | call-fields | hosted (0.21 vs 0.30+u) | hosted (0.41 vs 0.60+u) | hosted (1.01 vs 1.50+u) | hosted (2.01 vs 3.00+u) | hosted (4.01 vs 6.00+u) | hosted (8.01 vs 12.00+u) |
| haiku | champion | recap | local* (0.51 vs 0.20+u) | local* (1.01 vs 0.40+u) | local* (2.51 vs 1.00+u) | local* (5.01 vs 2.00+u) | local* (10.01 vs 4.00+u) | local* (20.01 vs 8.00+u) |
| haiku | calib4 | email-triage | hosted (0.05 vs 0.15+u) | hosted (0.10 vs 0.30+u) | hosted (0.25 vs 0.75+u) | hosted (0.50 vs 1.50+u) | hosted (1.00 vs 3.00+u) | hosted (2.00 vs 6.00+u) |
| haiku | calib4 | call-fields | hosted (0.21 vs 0.25+u) | hosted (0.41 vs 0.50+u) | hosted (1.01 vs 1.25+u) | hosted (2.01 vs 2.50+u) | hosted (4.01 vs 5.00+u) | hosted (8.01 vs 10.00+u) |
| haiku | calib4 | recap | local* (0.51 vs 0.20+u) | local* (1.01 vs 0.40+u) | local* (2.51 vs 1.00+u) | local* (5.01 vs 2.00+u) | local* (10.01 vs 4.00+u) | local* (20.01 vs 8.00+u) |
| sonnet | champion | email-triage | hosted (0.02 vs 0.20+u) | hosted (0.02 vs 0.40+u) | hosted (0.02 vs 1.00+u) | hosted (0.02 vs 2.00+u) | hosted (0.02 vs 4.00+u) | hosted (0.02 vs 8.00+u) |
| sonnet | champion | call-fields | local* (0.32 vs 0.30+u) | hosted (0.42 vs 0.60+u) | hosted (0.72 vs 1.50+u) | hosted (1.22 vs 3.00+u) | hosted (2.22 vs 6.00+u) | hosted (4.22 vs 12.00+u) |
| sonnet | champion | recap | local* (0.54 vs 0.20+u) | local* (0.99 vs 0.40+u) | local* (2.34 vs 1.00+u) | local* (4.59 vs 2.00+u) | local* (9.09 vs 4.00+u) | local* (18.09 vs 8.00+u) |
| sonnet | calib4 | email-triage | hosted (0.02 vs 0.15+u) | hosted (0.02 vs 0.30+u) | hosted (0.02 vs 0.75+u) | hosted (0.02 vs 1.50+u) | hosted (0.02 vs 3.00+u) | hosted (0.02 vs 6.00+u) |
| sonnet | calib4 | call-fields | local* (0.32 vs 0.25+u) | hosted (0.42 vs 0.50+u) | hosted (0.72 vs 1.25+u) | hosted (1.22 vs 2.50+u) | hosted (2.22 vs 5.00+u) | hosted (4.22 vs 10.00+u) |
| sonnet | calib4 | recap | local* (0.54 vs 0.20+u) | local* (0.99 vs 0.40+u) | local* (2.34 vs 1.00+u) | local* (4.59 vs 2.00+u) | local* (9.09 vs 4.00+u) | local* (18.09 vs 8.00+u) |
| opus | champion | email-triage | hosted (0.05 vs 0.20+u) | hosted (0.05 vs 0.40+u) | hosted (0.05 vs 1.00+u) | hosted (0.05 vs 2.00+u) | hosted (0.05 vs 4.00+u) | hosted (0.05 vs 8.00+u) |
| opus | champion | call-fields | local* (0.69 vs 0.30+u) | local* (0.94 vs 0.60+u) | local* (1.69 vs 1.50+u) | hosted (2.94 vs 3.00+u) | hosted (5.44 vs 6.00+u) | hosted (10.44 vs 12.00+u) |
| opus | champion | recap | local* (0.74 vs 0.20+u) | local* (1.24 vs 0.40+u) | local* (2.74 vs 1.00+u) | local* (5.24 vs 2.00+u) | local* (10.24 vs 4.00+u) | local* (20.24 vs 8.00+u) |
| opus | calib4 | email-triage | hosted (0.05 vs 0.15+u) | hosted (0.05 vs 0.30+u) | hosted (0.05 vs 0.75+u) | hosted (0.05 vs 1.50+u) | hosted (0.05 vs 3.00+u) | hosted (0.05 vs 6.00+u) |
| opus | calib4 | call-fields | local* (0.69 vs 0.25+u) | local* (0.94 vs 0.50+u) | local* (1.69 vs 1.25+u) | local* (2.94 vs 2.50+u) | local* (5.44 vs 5.00+u) | local* (10.44 vs 10.00+u) |
| opus | calib4 | recap | local* (0.74 vs 0.20+u) | local* (1.24 vs 0.40+u) | local* (2.74 vs 1.00+u) | local* (5.24 vs 2.00+u) | local* (10.24 vs 4.00+u) | local* (20.24 vs 8.00+u) |

## The €0.50 line (decider: r* < €0.50 AND the interval against the best local row excludes zero)

- **email-triage**: default **local**; clears zero against the comparator only: hosted-claude-sonnet-5-5, hosted-claude-opus-5-5 (held against the comparator; local stays the default per the decider)
- **call-fields**: default **local**
- **recap**: default **local**

Kill 1 discrepancies: 0; anchor discrepancies: 0; kill 2 fires: False. Ledger sha256 at build: `d1acf9311aae96827532a83dd0ee8aae34e418683d2fcfae4b27b1851eff2aa8`.
