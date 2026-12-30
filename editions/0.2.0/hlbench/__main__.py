"""Command dispatcher. Only the selected controller is imported."""
from importlib import import_module
import sys

COMMANDS = {
    "doctor": "Check Docker, dependencies and host capacity without an API key",
    "prepare": "Prepare one dataset on the trusted host",
    "evaluate": "Replay a baseline or an existing program",
    "participant": "Connect your own model to the ML Classics tool loop",
    "classics": "Freeze a roster, check providers, run attempts and inspect costs",
    "judge": "Fingerprint prepared data or grade a frozen nomination",
    "examples": "Inspect examples from a local replay",
    "agent": "Historical turn-limited Astra controller",
    "external": "Historical turn-limited JSON Lines bridge",
    "report": "Inspect a historical Astra campaign ledger",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("--help", "-h"):
        print("HeuristicML • ML Classics\n\nUsage: python3 -m hlbench COMMAND [OPTIONS]\n")
        for command, message in COMMANDS.items():
            print(f"  {command:12} {message}")
        return
    command = sys.argv.pop(1)
    if command not in COMMANDS:
        sys.exit("Unknown command. See python3 -m hlbench --help")
    # Keep the dispatcher in argparse's usage string, including nested commands.
    sys.argv[0] = f"python3 -m hlbench {command}"
    import_module("." + command, package=__package__).main()


if __name__ == "__main__":
    main()
