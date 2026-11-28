#!/usr/bin/env python3
"""
opta_check.py — does Opta chance quality tell us more than shots on target?

The rating fit turns each game into a blend of goals and shots-on-target-implied
goals. Opta's per-match data (cache Newcache, 2023/24 onwards) also has shots
inside the box, shots on target from inside the box and big chances created.
Would a team's early-season record in THOSE predict the rest of its season
better than shots on target do?

For each team and cut point (the first n games), per game:
    g   goal difference
    s   shots-on-target difference
    b   inside-the-box shots difference
    c   big-chances-created difference
predict the goal difference per game over the REST of the season, by
leave-one-season-out regression (fit on two seasons, predict the third), and
compare out-of-sample error:

    goals only                    g
    goals + shots on target       g, s          (what the fit uses today)
    goals + sot + box + big       g, s, b, c    (adds Opta chance quality)
    chance quality only           s, b, c       (no goals at all)

Only three completed seasons exist (about 60 team-seasons per cut point), so
this has little power: it can reveal a large gain, not confirm a small one.

Usage:  python3 opta_check.py
"""

import json
import math
from pathlib import Path

import numpy as np

CACHE = Path(__file__).parent / "Newcache"
SEASONS = ["2324", "2425", "2526"]
CUTS = (10, 20, 30)
SETS = {
    "goals only":               ["g"],
    "goals + shots on target":  ["g", "s"],
    "goals + sot + box + big":  ["g", "s", "b", "c"],
    "chance quality, no goals": ["s", "b", "c"],
}


def team_games(season):
    d = json.loads((CACHE / f"pl_{season}.json").read_text())
    games = {}
    for m in sorted(d["matches"], key=lambda m: (m["gw"], m["date"])):
        for side, other, name in (("home", "away", m["homeName"]), ("away", "home", m["awayName"])):
            s, o = m["stats"][side], m["stats"][other]
            if not s or not o:
                continue
            f = lambda b, k: float(b.get(k) or 0)
            games.setdefault(name, []).append((
                float(m[side + "Goals"]) - float(m[other + "Goals"]),
                f(s, "ontarget_scoring_att") - f(o, "ontarget_scoring_att"),
                f(s, "attempts_ibox") - f(o, "attempts_ibox"),
                f(s, "big_chance_created") - f(o, "big_chance_created")))
    return games


def rows(season, n):
    out = []
    for team, g in team_games(season).items():
        g = np.array(g)
        if len(g) < n + 5:
            continue
        out.append(list(g[:n].mean(axis=0)) + [g[n:, 0].mean()])
    return np.array(out)                                   # columns: g s b c | target


def main():
    for n in CUTS:
        data = {s: rows(s, n) for s in SEASONS}
        print(f"\n════ first {n} games → goal difference per game in the rest of the season "
              f"({sum(len(v) for v in data.values())} team-seasons) ════")
        print(f"{'predictors':<28}{'RMSE':>8}{'vs goals only':>15}{'±SE':>8}{'R²':>7}")
        base = None
        for label, cols in SETS.items():
            idx = [["g", "s", "b", "c"].index(c) for c in cols]
            sq, y_all, p_all = [], [], []
            for held in SEASONS:
                train = np.vstack([data[s] for s in SEASONS if s != held]); test = data[held]
                X = np.column_stack([np.ones(len(train)), train[:, idx]])
                beta = np.linalg.lstsq(X, train[:, 4], rcond=None)[0]
                pred = np.column_stack([np.ones(len(test)), test[:, idx]]) @ beta
                sq += list((test[:, 4] - pred) ** 2); y_all += list(test[:, 4]); p_all += list(pred)
            sq = np.array(sq)
            if base is None:
                base = sq
            d = sq - base
            se = d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0
            r2 = 1 - sq.sum() / ((np.array(y_all) - np.mean(y_all)) ** 2).sum()
            print(f"{label:<28}{math.sqrt(sq.mean()):>8.3f}{d.mean():>+15.4f}{se:>8.4f}{r2:>7.2f}")


if __name__ == "__main__":
    main()
