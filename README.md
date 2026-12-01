# When Does Auditing Agent Memory Pay Off?

Code and data for *When Does Auditing Agent Memory Pay Off? Continuation Budgets and Selection After Ambiguous Failures*. The study asks when an agent that observes a failed action can use a diagnostic signal to check and repair its stored rule before trying again. The archive records both the purchase of the diagnostic and the later decision at which an audit can replace a retry.

## Reproduce the results

Use Python 3.12. From a clone of this repository, run the following commands. Installation requires internet access. Each reproduction command runs offline.

```sh
python -m venv .venv
# Activate with .venv\Scripts\Activate.ps1 on Windows or source .venv/bin/activate on POSIX.
python -m pip install -r requirements.txt
python reproduce.py verify
python reproduce.py statistics
python reproduce.py model
python reproduce.py figures
```

- `verify` checks the SHA-256 digests of the released code, study inputs, ledgers, analysis tables and numerical figure inputs. It uses only the Python standard library.
- `statistics` recounts outcomes from the full-sequence action ledger, recomputes the paired budget analyses and their registered bootstrap intervals, and checks the path probabilities and the six published budget CSVs. It compares the results with their archived summaries.
- `model` replays saved tool decisions for the 32 export scenes. It compares both continuations with the archived actions, scores and audit receipts, including the ten pairs that forked.
- `figures` rebuilds the three article figures in PDF, SVG and PNG, the numerical figure data and the LaTeX table fragments under `submission/ieee_access/`.

To trace one result from the original public failure history through planning and exact scoring, run `python reproduce.py policy --history 0 --allowance 5`. History indices 0 through 71 follow the sorted history IDs. Natural-release allowances are 3, 4, 5, 6, 7, 15 and 20. The command rebuilds all three policies for the selected cell and compares the trees, scores and trigger paths with the archive.

## Find the data

| Paper result | Files |
| --- | --- |
| Four-cell budget comparison | [Design and plan](submission/ieee_access/ablation), [four-cell policy trees, paired world join and results](submission/ieee_access/ablation/results) |
| Local allowances 3, 4, 5, 6, 7 under natural and fixed release | [Full CSV tables](submission/ieee_access/budget_staircase/tables), [per-history policy trees, audit paths and interval calculations](submission/ieee_access/budget_staircase/results) |
| Local allowances 15 and 20 crossed with natural and fixed global balances | [Full CSV tables](submission/ieee_access/budget_staircase/extension_15_20/tables), [effective-account mapping, paths and paired contrasts](submission/ieee_access/budget_staircase/extension_15_20/results) |
| Original W2 sample and selection rule | [World manifest, failure prefixes and scores](projects/bayesian-memory-maze/paper/w2-risk) |
| Full-sequence comparison | [Design, 256 paired synthetic worlds, action ledger and scores](projects/bayesian-memory-maze/paper/validation) |
| Model decisions in the export task | [Scene manifest and tool definitions](projects/bayesian-memory-maze/paper/natural-api), [decision records, paired traces and summary](projects/bayesian-memory-maze/paper/natural-api/b-results) |
| Values plotted in the paper | [Machine-readable figure data](submission/ieee_access/figures/figure-data.json), [purchase and trigger figure](submission/ieee_access/figures/fig3-trigger-budget.pdf), [LaTeX table fragments](submission/ieee_access/generated) |

The budget studies reuse the same 1,200 W2 worlds. At the paid task-4 failure, 313 eligible occurrences correspond to 72 distinct public histories. The world joins preserve occurrence multiplicity. Initial B denotes stale memory and a clear door at that cutoff. The subgroup estimates use its conditional probability under the W2 scoring law.

Under natural release, raising the local allowance from 5 to 7 reduces diagnostic purchase from 61.34% to 31.95% and audit replacement from 10.32% to 6.09%. Fewer paths carry unverified old memory into the next task. At 15 units the diagnostic is still bought on 16.52% of the eligible mass. The relevant paths already underwent an audit or a memory-version change on the preceding task, leaving zero replaceable retries. At 20 units the replacement rate is 0.74%. The seven tested settings do not establish a general threshold.

## Archive conventions

Files ending in `.jsonl.gz` contain one gzip-compressed stream of UTF-8 JSON lines. Policy ledgers preserve exact rational scores. CSV headings and unit columns distinguish proportions, percentages, and percentage-point differences. The model decision export retains the tool name, arguments, stop reason and request ordinal needed to replay each choice. Provider-side message and tool-call identifiers and billing logs are omitted.

The study protocols and result receipts retain the original development commit IDs for provenance. The public repository has its own Git history. The commands above use the bundled frozen parameter values and the public checksum manifest. The model replay uses the parser and paired continuation logic from the study capture. The public source includes the model's shared path and digest helpers and reads the G4 calibration from its bundled registry. The historical capture commands that check ancestry against the original development repository require that development history.
