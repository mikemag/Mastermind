# Copyright (c) Michael M. Magruder (https://github.com/mikemag)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import json
from collections import OrderedDict

from runs import game, latest_runs, load_results, strategy_version
from sortedcontainers import SortedDict


def add_runs(runs, results, initial_guesses, strategy_hashes):
    for run in runs:
        ar = results.setdefault(run["Strategy"], SortedDict())
        pr = ar.setdefault(int(run["Pin Count"]), SortedDict())
        gr = pr.setdefault(
            int(run["Color Count"]),
            {
                "total_turns": 999_999_999_999_999_999,
                "max_turns": 9999,
                "sample_games": [],
            },
        )

        # The solver takes a missing version as 0, i.e., from before versions were recorded.
        if strategy_version(run) > 0:
            gr["strategy_version"] = strategy_version(run)

        total_turns = int(run["Total Turns"])
        max_turns = int(run["Max Turns"])

        if max_turns < gr["max_turns"] or (
            max_turns == gr["max_turns"] and total_turns < gr["total_turns"]
        ):
            gr["total_turns"] = total_turns
            gr["max_turns"] = max_turns
            gr[
                "desc"
            ] = f"{run['Strategy']} {run['Pin Count']}p{run['Color Count']}c"

        # Sample games and strategy hashes depend on the initial guess, so only keep them from runs which used the
        # preset initial guess, which is what the solver uses by default.
        preset_ig = (
            initial_guesses.get(run["Strategy"], {})
            .get(str(run["Pin Count"]), {})
            .get(str(run["Color Count"]), {})
            .get("best_max", {})
            .get("initial_guess")
        )

        if "Sample Game" in run:
            sg = run["Sample Game"]
            if sg not in gr["sample_games"] and preset_ig == sg[0]:
                gr["sample_games"].append(sg)

        if "Strategy Hash" in run and preset_ig == run.get("Initial Guess"):
            strategy_hashes.setdefault(game(run), {}).setdefault(run["Strategy Hash"], []).append(run["File"])


def process_results():
    with open("../docs/preset_initial_guesses.json", "r") as f:
        initial_guesses = json.load(f)

    results = OrderedDict()
    strategy_hashes = {}
    add_runs(latest_runs(load_results()), results, initial_guesses, strategy_hashes)

    # Every run of the same game with the same strategy version should have played it the same way. If they didn't, then
    # either one of them is wrong or a change was missing a version bump. It's not clear which to use, so don't record a
    # hash for that game. scripts/compare_runs.py will show which runs differ.
    for (strategy, pins, colors), found in sorted(strategy_hashes.items()):
        if len(found) == 1:
            results[strategy][pins][colors]["strategy_hash"] = next(iter(found))
        else:
            print(f"WARNING: runs of {strategy} {pins}p{colors}c have different strategy hashes, not recording one:")
            for h, files in found.items():
                print(f"  {h}: {', '.join(sorted(set(files)))}")

    # Add in Knuth's example for 4p6c
    sgs = results.get("Knuth", {}).get(4, {}).get(6, {}).get("sample_games", [])
    if sgs:
        sgs.append(["1122", "1344", "3526", "1462", "3632"])

    with open("../valid_solutions.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    process_results()
