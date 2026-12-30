# Coverage and development cost

The [catalogue](../../../trials/README.md) covers six attempts per model for each published wave. An attempt is **delivered** if the agent selected a program, **scored** if the evaluator returned a number and **qualified** if the score passed [method review](../../../docs/ELIGIBILITY.md).

API cost estimates use recorded token counts and provider rates, including billed calls on failed attempts. They exclude setup calls, local compute and unconfirmed charges. The `held_usd` column records reservations for calls without confirmed usage. A reservation may differ from the final bill. An early refusal can still leave a valid submission if the agent already selected a program.

[Usage by model](summary.json) · [Individual attempts](../../../suites/ml-classics/results.csv) · [Timing and replay](EXECUTION.md)

Recompute the counts and costs from the repository root with Python 3.10 or later.

```sh
python3 -B research/studies/authoring/summarize.py --check research/studies/authoring/summary.json
```

Only two qualifying scores yield a mean. The [summary](summary.json) reports changes between starts in each task’s own units when both waves are available.

The four checkpoints record which source the agent had selected by each time. Only the final selection received a hidden grade. The [release check](ACCEPTANCE.md) repeats that evaluation separately.

## Development checkpoints

Each number counts a start that had an explicit nomination at that time. The last column counts starts whose nomination already had the same source digest as the final choice. A different source does not establish an improvement.

| Elapsed | First wave | Second wave | Both | Same source as final |
|---|---:|---:|---:|---:|
| 30 min | 7/18 | 10/18 | 17/36 | 1 |
| 60 min | 14/18 | 13/18 | 27/36 | 2 |
| 120 min | 17/18 | 17/18 | 34/36 | 3 |
| 180 min | 17/18 | 17/18 | 34/36 | 34 |

## Service usage

| Author | Metered turns | Effort returned | Estimated USD | Unresolved holds | Development CPU h | Replay CPU h |
|:--|--:|--:|--:|--:|--:|--:|
| GPT-6.3 Astra | 2,167 | 2,167 | 290.57 | 10.00 | 55.41 | 24.42 |
| Claude Opus 5.6 | 475 | 0 | 145.65 | 10.99 | 73.23 | 22.48 |
| Gemini 4 Carbon | 619 | 619 | 119.82 | 4.80 | 33.91 | 12.28 |

Estimated usage across the 36 starts was USD 556.04. Preflights added USD 0.17. Reserved amounts without confirmed usage remain separate. The estimate is based on API receipts and does not establish a final invoice.

All three services returned model identifiers. Effort counts show when a response echoed the requested reasoning setting. For Opus this setting is recorded from the request. API time includes service latency. CPU totals sum the recorded thread time and omit missing counters (81 development commands and 0 replays). The solution budget is separate from the author's development time. Judge and additional release verification runs are outside the CPU figures above.

## Interpreting interruptions

Carbon returned 11 metered failures among 12 calls with more than 32,768 combined output and reasoning tokens. Each request allowed 65,536 tokens. We chose this diagnostic threshold after seeing continuation errors. The observations do not establish a general service limit. Failed responses with usage remain in the cost and turn count. No partial tool call was run. Development continued with the same working files and a fresh context when time allowed.

A provider refusal stopped the attempt. A prior nomination remained available for replay. For an unmetered terminal safety response, the operator confirmed the status by retrieving the existing background request and closed the attempt at the recorded interruption time. The controller retained the reservation without counting a metered turn or requesting another response.

The controller recorded 7512.4 seconds of excluded time summed across starts. The [clock rules](../../../suites/ml-classics/METHODS.md) keep normal model latency and shell execution inside the budget. The [verifier](../../../verify.py) reconstructs nomination times, CPU totals, charges and reservations at each checkpoint. A model turn can count before its shell command returns.
