import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, required=True)
root = parser.parse_args().root
for split in ("train", "dev", "test", "private"):
    (root / split).mkdir(parents=True, exist_ok=True)
(root / "test/input").write_text("1\n2\n3\n")
(root / "private/target").write_text("102\n103\n104\n")
(root / "manifest.json").write_text(json.dumps({"rows": 3}))
