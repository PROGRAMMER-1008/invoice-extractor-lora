from __future__ import annotations

import argparse
import json
from pathlib import Path

from .generator import SPLIT_SEEDS, SPLIT_SIZES, generate_dataset

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(prog="invoice-extractor")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate", help="Create the deterministic synthetic benchmark")
    generate.add_argument("--output-dir", type=Path, default=ROOT / "data" / "generated")
    generate.add_argument("--seed-offset", type=int, default=0,
                          help="Add the same offset to each frozen split seed for a new dataset version")
    args = parser.parse_args()
    if args.command == "generate":
        seeds = {split: value + args.seed_offset for split, value in SPLIT_SEEDS.items()}
        manifest = generate_dataset(args.output_dir, dict(SPLIT_SIZES), seeds)
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

