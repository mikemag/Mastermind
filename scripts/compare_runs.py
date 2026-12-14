# Copyright (c) Michael M. Magruder (https://github.com/mikemag)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Compare runs from one or more stats files. Runs of the same game, strategy, and initial guess should have played
# every game the same way, so they should have the same strategy hash, total turns, and max turns. Use this to check
# CPU vs. GPU solvers, or results from before and after a change. Runs recorded before the hash was added only compare
# by total and max turns.
#
#   python3 compare_runs.py cpu/mastermind_run_stats.json gpu/mastermind_run_stats.json
#
# Exits with 1 if any runs disagree.

import json
import sys
from collections import defaultdict


def load_runs(filename):
    # Stats files are written a run at a time, so one from an interrupted run is missing its closing bracket.
    with open(filename, "r") as f:
        text = f.read().strip()
    if not text.endswith("]"):
        text += "]"
    return [x["run"] for x in json.loads(text) if "run" in x]


def main(filenames):
    groups = defaultdict(list)
    for filename in filenames:
        for run in load_runs(filename):
            key = (run["Pin Count"], run["Color Count"], run["Strategy"], run["Initial Guess"])
            groups[key].append((filename, run))

    fields = ["Strategy Hash", "Total Turns", "Max Turns"]
    compared = 0
    differ = 0
    for key in sorted(groups):
        runs = groups[key]
        if len(runs) < 2:
            continue
        compared += 1
        values = {tuple(run.get(f) for f in fields) for _, run in runs}
        if len(values) > 1:
            differ += 1
            pins, colors, strategy, initial_guess = key
            print(f"DIFFERENT: {pins}p{colors}c {strategy}, initial guess {initial_guess}")
            for filename, run in runs:
                print(f"  {run['Solver']:<18} {' '.join(f'{f}={run.get(f)}' for f in fields)}  ({filename})")

    print(f"{compared - differ} of {compared} games agree", end="")
    singles = sum(1 for runs in groups.values() if len(runs) < 2)
    print(f", {singles} with only one run not compared" if singles else "")
    return 1 if differ else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: compare_runs.py stats.json [stats.json ...]")
        sys.exit(2)
    sys.exit(main(sys.argv[1:]))
