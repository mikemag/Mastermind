# Copyright (c) Michael M. Magruder (https://github.com/mikemag)
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Loads runs from stats files, and picks which to use when a game has been run more than once. This goes only by what's
# recorded in each run, so it doesn't matter how the files are named or organized under results.
#
# Two versions are recorded with each run. See algos.hpp and main.cpp for when to bump them.
#   Strategy Version: changes when a strategy plays any game differently. The latest always wins, even if its results
#                     are worse, and games without a run from the latest version fall back to the newest one they have.
#   System Version:   changes for everything else, like new stats or a CUDA upgrade. Doesn't affect how games are
#                     played, so it only decides between runs with the same strategy version.
#
# Runs from before versions were recorded are version 0, so they're older than everything else. Runs from before 2023 are
# historical, and are only used to look for the best initial guess. Most games haven't had a full search since then.
#
# The CUDA solver is the reference. Runs from other solvers are only used if they played the same way as a CUDA run.

import glob
import json
from collections import Counter

ALGOS = ["Knuth", "Most Parts", "Expected Size", "Entropy"]


def load_stats(filename):
    with open(filename, "r") as f:
        text = f.read().strip()
    # Stats files are written a run at a time, so one from an interrupted run is missing its closing bracket.
    if not text.endswith("]"):
        text += "]"
    stats = json.loads(text)
    system_specs = next((x["system_specs"] for x in stats if "system_specs" in x), None)
    runs = [x["run"] for x in stats if "run" in x]
    for run in runs:
        run["File"] = filename
        run["System Specs"] = system_specs
    return runs


# Runs from before 2023 don't have a time recorded, but neither do some from 2023. They're also the only ones without
# total turns, so go by that.
def is_historical(run):
    return "Total Turns" not in run


# Ties go to the first run, and it decides the order of the generated files, so don't let that depend on file names.
def sort_key(run):
    strategy, pins, colors = game(run)
    order = ALGOS.index(strategy) if strategy in ALGOS else len(ALGOS)
    return order, strategy, pins, colors, run["Initial Guess"], run.get("Time", "")


# Drop runs from other solvers which don't have the same strategy hash as a CUDA run of the same game, strategy version,
# and initial guess. They either played some games differently or can't be checked, so they can't be compared.
def matching_cuda(runs):
    def key(run):
        return game(run), strategy_version(run), run["Initial Guess"]

    hashes = {}
    for run in runs:
        if run["Solver"] == "CUDA" and "Strategy Hash" in run:
            hashes.setdefault(key(run), set()).add(run["Strategy Hash"])

    matching = []
    skipped = {}
    for run in runs:
        if run["Solver"] == "CUDA" or run.get("Strategy Hash") in hashes.get(key(run), ()):
            matching.append(run)
        else:
            strategy, pins, colors = game(run)
            skipped.setdefault((run["Solver"], strategy), []).append(f"{pins}p{colors}c")
    for (solver, strategy), games in skipped.items():
        print(f"Skipping {len(games)} {solver} runs of {strategy} which don't match a CUDA run: {', '.join(games)}")
    return matching


def load_results(include_historical=False):
    runs = []
    for filename in sorted(glob.glob("../results/**/*.json", recursive=True)):
        file_runs = [
            run
            for run in load_stats(filename)
            if include_historical or not is_historical(run)
        ]
        print(filename if file_runs else f"{filename} (historical, not used)")
        runs.extend(file_runs)
    return matching_cuda(sorted(runs, key=sort_key))


def game(run):
    return run["Strategy"], int(run["Pin Count"]), int(run["Color Count"])


def strategy_version(run):
    return int(run.get("Strategy Version", 0))


def system_version(run):
    return int(run.get("System Version", 0))


# Which colors are used doesn't matter for an initial guess, only how many times each one is, e.g., 1123 is (2, 1, 1).
def initial_guess_pattern(run):
    return tuple(sorted(Counter(run["Initial Guess"]).values(), reverse=True))


# Only the runs from the latest strategy version each game has.
def latest_runs(runs):
    latest = {}
    for run in runs:
        latest[game(run)] = max(latest.get(game(run), 0), strategy_version(run))
    return [run for run in runs if strategy_version(run) == latest[game(run)]]


# The runs to use when looking for the best initial guess. The first run of a new strategy version is usually just the
# preset initial guess, which says nothing about whether it's still the best. So this is the latest strategy version
# which has tried as many different initial guesses as any other version has.
def latest_initial_guess_runs(runs):
    tried = {}
    for run in runs:
        versions = tried.setdefault(game(run), {})
        versions.setdefault(strategy_version(run), set()).add(initial_guess_pattern(run))
    use = {}
    for g, versions in tried.items():
        most = max(len(patterns) for patterns in versions.values())
        use[g] = max(v for v, patterns in versions.items() if len(patterns) == most)
    return [run for run in runs if strategy_version(run) == use[game(run)]]
