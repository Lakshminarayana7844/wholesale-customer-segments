"""Command line entry point: cluster the clients and write metrics."""
from __future__ import annotations

import argparse
import json

from .data import load_data
from .model import run, save_metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Segment wholesale clients by spend.")
    parser.add_argument("--data", default="data/wholesale_customers.csv")
    parser.add_argument("--out", default="metrics.json")
    args = parser.parse_args(argv)

    metrics = run(load_data(args.data))
    save_metrics(metrics, args.out)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
