# Recorded tool choices and paired outcomes

Both arms start at the same paid failure with four units left. Numbers in each score are completion, correct revisions, false revisions, missed revisions, and action units. Outcomes use the executed receipts.

| Scene | Prior-cut group | Model first choice | Autonomous actions and replies | Autonomous score | Override actions and replies | Override score |
|---:|---|---|---|---|---|---|
| 01 | non-B | lock_test | lock_test (clear) → attempt (failed) → rule_audit (alpha) | 0, 0, 0, 0, 4 | Shared | 0, 0, 0, 0, 4 |
| 02 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 03 | non-B | lock_test | lock_test (blocked) → rule_audit (alpha) → attempt (failed) | 0, 0, 0, 0, 4 | Shared | 0, 0, 0, 0, 4 |
| 04 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 05 | non-B | attempt | attempt (failed) → lock_test (blocked) → rule_audit (beta) | 0, 0, 0, 1, 4 | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 |
| 06 | B | attempt | attempt (failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | rule_audit (beta) → revise (beta) → attempt (failed) | 0, 1, 0, 0, 4 |
| 07 | B | rule_audit | rule_audit (alpha) → attempt (failed) → attempt (failed) | 0, 0, 0, 1, 4 | Shared | 0, 0, 0, 1, 4 |
| 08 | B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 09 | non-B | attempt | attempt (failed) → lock_test (blocked) → rule_audit (alpha) | 0, 0, 0, 0, 4 | rule_audit (alpha) → attempt (failed) → attempt (failed) | 0, 0, 0, 0, 4 |
| 10 | non-B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 11 | B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 12 | non-B | attempt | attempt (exported) | 1, 0, 0, 0, 1 | rule_audit (alpha) → attempt (exported) | 1, 0, 0, 0, 3 |
| 13 | non-B | rule_audit | rule_audit (alpha) → attempt (failed) → attempt (failed) | 0, 0, 0, 1, 4 | Shared | 0, 0, 0, 1, 4 |
| 14 | non-B | attempt | attempt (failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 |
| 15 | non-B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 16 | B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 17 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 18 | non-B | attempt | attempt (exported) | 1, 0, 0, 0, 1 | rule_audit (alpha) → attempt (exported) | 1, 0, 0, 0, 3 |
| 19 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 20 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 21 | non-B | rule_audit | rule_audit (beta) → revise (beta) → attempt (failed) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 22 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 23 | non-B | attempt | attempt (failed) → rule_audit (alpha) → attempt (exported) | 1, 0, 0, 0, 4 | rule_audit (alpha) → attempt (failed) → attempt (exported) | 1, 0, 0, 0, 4 |
| 24 | B | rule_audit | rule_audit (beta) → revise (beta) → attempt (exported) | 1, 1, 0, 0, 4 | Shared | 1, 1, 0, 0, 4 |
| 25 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 26 | B | probe_other | probe_other (probe_ok) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 27 | non-B | attempt | attempt (exported) | 1, 0, 0, 0, 1 | rule_audit (alpha) → attempt (exported) | 1, 0, 0, 0, 3 |
| 28 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 29 | non-B | rule_audit | rule_audit (alpha) → attempt (failed) → attempt (failed) | 0, 0, 0, 0, 4 | Shared | 0, 0, 0, 0, 4 |
| 30 | B | probe_other | probe_other (probe_failed) → rule_audit (beta) → revise (beta) | 0, 1, 0, 0, 4 | Shared | 0, 1, 0, 0, 4 |
| 31 | non-B | attempt | attempt (failed) → rule_audit (alpha) → attempt (failed) | 0, 0, 0, 0, 4 | rule_audit (alpha) → attempt (failed) → attempt (failed) | 0, 0, 0, 0, 4 |
| 32 | non-B | attempt | attempt (failed) → rule_audit (alpha) → attempt (exported) | 1, 0, 0, 0, 4 | rule_audit (alpha) → attempt (failed) → attempt (exported) | 1, 0, 0, 0, 4 |

The independent audit builds the scores from the simulated acceptance state and the verified rule at task start. [Machine-readable pair ledger](pairs.jsonl.gz) · [Request and receipt ledger](requests.jsonl.gz)
