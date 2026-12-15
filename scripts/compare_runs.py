# Copyright (c) Michael M. Magruder (https://github.com/mikemag)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Compare runs from one or more stats files. Runs of the same game, strategy version, and initial guess should have
# played every game the same way, so they should have the same strategy hash, total turns, and max turns. Use this to
# check CPU vs. GPU solvers, or results from before and after a change. If a change makes runs differ on purpose, then it
# needs to bump the version in algos.hpp. Runs recorded before the hash was added only compare by total and max turns.
#
#   python3 compare_runs.py cpu/mastermind_run_stats.json gpu/mastermind_run_stats.json
#
# Exits with 1 if any runs disagree.

import sys
from collections import defaultdict

from runs import game, load_stats, strategy_version


def main(filenames):
    groups = defaultdict(list)
    for filename in filenames:
        for run in load_stats(filename):
            strategy, pins, colors = game(run)
            key = (pins, colors, strategy, strategy_version(run), run["Initial Guess"])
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
            pins, colors, strategy, version, initial_guess = key
            print(f"DIFFERENT: {pins}p{colors}c {strategy} version {version}, initial guess {initial_guess}")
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
