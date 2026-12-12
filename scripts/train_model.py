from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import argparse
from src.models.train import train

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="data/raw/PS_20174392719_1491204439457_log.csv")
parser.add_argument("--normal-fraction", type=float, default=0.05)
parser.add_argument("--max-rows", type=int, default=350000)
args = parser.parse_args()
train(args.data, args.normal_fraction, args.max_rows)
