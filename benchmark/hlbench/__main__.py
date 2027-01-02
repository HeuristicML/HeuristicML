"""CLI for preparing and inspecting native Harbor runs."""

import sys
from importlib import import_module

COMMANDS = {
    "measurement": "Check a standalone outcome and metric components offline",
    "hub": "Inspect the distribution manifest of selected source tasks",
    "prepare": "Prepare or check one reviewed dataset",
    "job": "Write a native Harbor configuration",
    "result": "Verify a completed job and its private receipts",
    "classics": "Register a study, check providers or inspect usage",
    "review": "Prepare blind packets, collect votes and resolve disagreements",
    "table": "Render a reviewed comparison",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("HeuristicML · ML Classics\n\npython -m hlbench COMMAND [OPTIONS]\n")
        for name, help_text in COMMANDS.items():
            print(f"  {name:12} {help_text}")
        return
    name = sys.argv.pop(1)
    if name not in COMMANDS:
        sys.exit("See python -m hlbench --help")
    sys.argv[0] = f"python -m hlbench {name}"
    import_module("." + name, package=__package__).main()


if __name__ == "__main__":
    main()
