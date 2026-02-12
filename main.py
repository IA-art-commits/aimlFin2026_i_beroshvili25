#!/usr/bin/env python3
"""
AI and ML for Cybersecurity — Final Exam (Feb 12, 2026)
Submission runner for Tasks 1–3.

Examples:
  python main.py --task 1
  python main.py --task 2
  python main.py --task 3
  python main.py --task 3 --z 3.0 --min-len 3
  python main.py --task 3 --log task_3/i_beroshvili25_91478_server.log.csv
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


ROOT = os.path.dirname(os.path.abspath(__file__))

TASK1_SCRIPT = os.path.join(ROOT, "task_1", "run_task1.py")
TASK2_SCRIPT = os.path.join(ROOT, "task_2", "run_task2.py")
TASK3_SCRIPT = os.path.join(ROOT, "task_3", "ddos_regression.py")

DEFAULT_LOG = os.path.join(ROOT, "task_3", "i_beroshvili25_91478_server.log.csv")
DEFAULT_OUTDIR = os.path.join(ROOT, "task_3")


def run(cmd: list[str]) -> None:
    print(">", " ".join(cmd))
    subprocess.check_call(cmd)


def require_file(path: str, hint: str) -> None:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"\nMissing file: {path}\n{hint}\n")


def print_examples() -> None:
    print("\nRun examples:")
    print("  python main.py --task 1")
    print("  python main.py --task 2")
    print("  python main.py --task 3")
    print("  python main.py --task 3 --z 2.5 --min-len 2")
    print("  python main.py --task 3 --log task_3/i_beroshvili25_91478_server.log.csv\n")


def main() -> None:
    # If user runs: python main.py  (no args) -> show help + examples, exit cleanly (submission-friendly)
    if len(sys.argv) == 1:
        print("This project runner requires --task {1,2,3}.")
        print_examples()
        return

    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int, choices=[1, 2, 3], required=True, help="Task number to run (1, 2, or 3)")
    ap.add_argument("--log", default=DEFAULT_LOG, help="Log file path for Task 3")
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR, help="Output directory for Task 3 results")
    ap.add_argument("--z", type=float, default=2.5, help="Residual z-score threshold (Task 3)")
    ap.add_argument("--min-len", type=int, default=2, help="Minimum consecutive minutes to form an interval (Task 3)")
    args = ap.parse_args()

    if args.task == 1:
        require_file(TASK1_SCRIPT, "Expected: task_1/run_task1.py (CNN synthetic dataset + training + plots).")
        run([sys.executable, TASK1_SCRIPT])

    elif args.task == 2:
        require_file(TASK2_SCRIPT, "Expected: task_2/run_task2.py (Transformer synthetic dataset + training + plots).")
        run([sys.executable, TASK2_SCRIPT])

    elif args.task == 3:
        require_file(TASK3_SCRIPT, "Expected: task_3/ddos_regression.py (regression baseline + interval detection).")
        require_file(
            args.log,
            "Put the provided log file into task_3/ OR pass the correct path using --log."
        )
        os.makedirs(args.outdir, exist_ok=True)
        run([
            sys.executable,
            TASK3_SCRIPT,
            "--log", args.log,
            "--outdir", args.outdir,
            "--z", str(args.z),
            "--min-len", str(args.min_len),
        ])


if __name__ == "__main__":
    main()
