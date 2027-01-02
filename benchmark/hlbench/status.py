"""Read sealed attempt identities and usage without loading or re-hashing the runner."""

from collections import Counter
from pathlib import Path

from .records import digest, read
from .starts import position


def snapshot(root):
    root = Path(root).resolve()
    conf = read(root / "freeze.json")
    key = digest(conf)
    rules = conf["rules"]
    by_trial = {
        position(model, task, wave): model
        for model in rules["models"]
        for task in rules["tasks"]
        for wave in range(1, rules["attempts_per_cell"] + 1)
    }
    models = {
        m: dict(
            states=Counter(),
            missing_cpu=0,
            input_tokens=0,
            cached_tokens=0,
            output_tokens=0,
            calls=0,
        )
        for m in rules["models"]
    }
    issues = []
    setup = dict(calls=0, input_tokens=0, cached_tokens=0, output_tokens=0)
    for src in (root / "attempts").glob("*/state.json"):
        if src.parent.name not in by_trial:
            raise ValueError("Unregistered attempt in campaign")
    for trial, model in by_trial.items():
        p = root / "attempts" / trial / "state.json"
        stats = models[model]
        if not p.exists():
            status = "initializing" if p.parent.exists() else "planned"
            stats["states"][status] += 1
            if status == "initializing":
                issues.append(dict(trial=trial, status=status))
            continue
        state = read(p)
        expected = position(state["model"], state["task"], state["wave"])
        if (
            state["freeze"] != key
            or state["id"] != trial
            or state["model"] != model
            or expected != trial
        ):
            raise ValueError(f"Mixed experiment identity for {trial}")
        status = "paused" if "paused_at" in state else state["status"]
        stats["states"][status] += 1
        stats["missing_cpu"] += state["unknown_cpu_steps"]
        if state["unknown_cpu_steps"] or status == "paused":
            issues.append(dict(trial=trial, status=status, missing_cpu=state["unknown_cpu_steps"]))
        _add(stats, state["usage"], state["turns"])
        if state.get("unmetered_refusal"):
            stats["input_tokens"] = stats["output_tokens"] = stats["cached_tokens"] = None
    for model in models:
        folder = root / "preflight" / model
        for src in folder.glob("*/*/answer.json"):
            _add(setup, read(src)["reply"]["usage"] or {}, 1)
    for stats in [*models.values(), setup]:
        stats["cache_fraction"] = (
            stats["cached_tokens"] / stats["input_tokens"]
            if stats["input_tokens"] and stats["cached_tokens"] is not None
            else None
        )
    return dict(freeze=key, planned=len(by_trial), models=models, preflight=setup, issues=issues)


def _add(stats, usage, calls):
    if not calls:
        return
    stats["calls"] += calls
    for name in ("input_tokens", "cached_tokens", "output_tokens"):
        if stats[name] is None or usage.get(name) is None:
            stats[name] = None
        else:
            stats[name] += usage[name]
