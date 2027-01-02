from hlbench.audit import count, require, same


def check_data(root, manifest, files):
    require(manifest == {"rows": 3}, "Wrong sample")
    require((root / "test/input").read_text() == "1\n2\n3\n", "Changed inputs")
    require((root / "private/target").read_text() == "102\n103\n104\n", "Changed references")
    return {"test/input", "private/target"}


def check_grade(metrics):
    same(metrics["score"], count(metrics["total"]) / metrics["n"])


def valid_predictions(phase, files):
    return "predictions" in files
