"""Command line: fetch the benchmark, run the experiments, print the headlines."""

from __future__ import annotations

import argparse
import json

from . import experiment, instances


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tankroute", description=__doc__)
    parser.add_argument(
        "command", choices=("fetch", "run", "show"), help="what to do"
    )
    arguments = parser.parse_args(argv)

    if arguments.command == "fetch":
        print(json.dumps(instances.fetch(), indent=2))
        return 0

    if arguments.command == "run":
        report = experiment.main()
        print(json.dumps(report["methods"]["mean_gap"], indent=2))
        return 0

    path = experiment.REPORTS / "report.json"
    if not path.exists():
        print("No report yet. Run `tankroute run` first.")
        return 1
    print(path.read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
