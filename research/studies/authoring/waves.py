"""Select whole published waves from the frozen two-start plan."""


def trial_ids(rules, waves):
    if type(waves) is not int or waves not in (1, 2) or rules["attempts_per_cell"] != 2:
        raise ValueError("Expected the first wave or both waves")
    return {
        f"{model}-{task}-{wave}"
        for wave in range(1, waves + 1)
        for task in rules["tasks"]
        for model in rules["models"]
    }


def published_trials(data, rules):
    """Never infer a smaller release from missing receipts or a count of 18."""
    expected = trial_ids(rules, data.get("published_waves", 2))
    remaining = trial_ids(rules, 2)
    rows = []
    for row in data["trials"]:
        ident = row["id"]
        if (
            ident not in remaining
            or type(row["wave"]) is not int
            or ident != f"{row['model']}-{row['task']}-{row['wave']}"
        ):
            raise ValueError(f"Unexpected or duplicate trial {ident}")
        remaining.remove(ident)
        if ident not in expected:
            if (
                row["status"] != "planned"
                or row["eligibility"] != "pending"
                or row["milestones"] != []
                or any(
                    value is not None
                    for key, value in row.items()
                    if key not in ("id", "model", "task", "wave", "status", "eligibility", "milestones")
                )
            ):
                raise ValueError(f"Unpublished trial present: {ident}")
            continue
        if row["status"] in ("no_submission", "refused"):
            complete = row["delivered"] is False and row["eligibility"] == "unavailable"
        else:
            complete = (
                row["status"] in ("scored", "timeout", "oom", "solver_error", "invalid_output")
                and row["delivered"] is True
                and row["eligibility"] in ("eligible", "excluded", "disputed")
            )
        if not complete or (row["score"] is not None) != (row["status"] == "scored"):
            raise ValueError(f"Incomplete release: {ident}")
        rows.append(row)
    if remaining:
        raise ValueError(f"Missing trial positions: {sorted(remaining)}")
    return rows
