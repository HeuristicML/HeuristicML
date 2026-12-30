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
