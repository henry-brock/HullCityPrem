#!/usr/bin/env python3
"""
value_check.py — does squad market value predict a season BEYOND the model's prior?

Squad values come from cache/tm (the public CC0 transfermarkt-datasets tables:
dated player valuations + the club each player was at; downloaded locally,
never committed). A club's squad value on 1 August = the sum of each player's
latest valuation within the previous 12 months, kept only where the club has at
least MIN_PLAYERS valued players that day (thin coverage biases a total low).

The test is deliberately cheap, before building a full prior and replaying it:
for each season, predict every covered club's goal difference per game from

    A:  the model's own pre-season prior            (log attack/defence ratio)
    B:  A plus log squad value, relative to the league that August

with the regressions fitted only on EARLIER seasons (walk-forward). If B does no
better than A out of sample, squad value adds nothing the prior doesn't already
hold and the full prior is not worth building. Squared errors are compared
paired, club by club, and split into the fit seasons (before 2020) and the
held-out seasons (2020 onwards).

Usage:  python3 value_check.py
"""

import bisect
import collections
import csv
import gzip
import math
from datetime import date
from pathlib import Path

import numpy as np

import blend_sweep as bs
import method_compare as mc

TM = Path(__file__).parent / "cache" / "tm"
MIN_PLAYERS = 12          # valued players needed before a club's total is trusted
STALE_DAYS = 365          # ignore valuations older than this
HELD_FROM = 2020

# football-data club name -> Transfermarkt club name
ALIAS = {
    "Man City": "Manchester City", "Man United": "Manchester United", "Nott'm Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton Wanderers", "Newcastle": "Newcastle United", "Tottenham": "Tottenham Hotspur",
    "West Brom": "West Bromwich Albion", "West Ham": "West Ham United", "QPR": "Queens Park Rangers",
    "Brighton": "Brighton & Hove Albion", "Bournemouth": "AFC Bournemouth", "Leicester": "Leicester City",
    "Hull": "Hull City", "Swansea": "Swansea City", "Stoke": "Stoke City", "Sunderland": "Sunderland AFC",
    "Middlesbrough": "Middlesbrough FC", "Watford": "Watford FC", "Burnley": "Burnley FC",
    "Cardiff": "Cardiff City", "Fulham": "Fulham FC", "Reading": "Reading FC", "Southampton": "Southampton FC",
    "Chelsea": "Chelsea FC", "Arsenal": "Arsenal FC", "Everton": "Everton FC", "Liverpool": "Liverpool FC",
    "Norwich": "Norwich City", "Wigan": "Wigan Athletic", "Huddersfield": "Huddersfield Town",
    "Luton": "Luton Town", "Ipswich": "Ipswich Town", "Brentford": "Brentford FC", "Leeds": "Leeds United",
    "Sheffield United": "Sheffield United", "Crystal Palace": "Crystal Palace", "Aston Villa": "Aston Villa",
}


def squad_values():
    """{(tm_club_name, year): (value_eur, n_players)} on 1 August of each year."""
    clubs = {r["club_id"]: r["name"] for r in csv.DictReader(gzip.open(TM / "clubs.csv.gz", "rt"))}
    by_player = collections.defaultdict(list)
    for r in csv.DictReader(gzip.open(TM / "player_valuations.csv.gz", "rt")):
        if r["current_club_id"] in clubs and r["market_value_in_eur"]:
            by_player[r["player_id"]].append((r["date"], r["current_club_id"], float(r["market_value_in_eur"])))
    out = {}
    for year in range(2005, 2027):
        cut = date(year, 8, 1).isoformat()
        floor = date(year - 1, 8, 1).isoformat() if STALE_DAYS == 365 else None
        tot, cnt = collections.defaultdict(float), collections.defaultdict(int)
        for rows in by_player.values():
            rows.sort()
            k = bisect.bisect_right([x[0] for x in rows], cut) - 1
            if k >= 0 and rows[k][0] >= floor:
                tot[rows[k][1]] += rows[k][2]; cnt[rows[k][1]] += 1
        for cid in tot:
            out[(clubs[cid], year)] = (tot[cid], cnt[cid])
    return out


def main():
    SV = squad_values()
    ctxs = bs.build_contexts()                                  # the model's own priors, per season
    rows = []                                                   # one row per club-season with usable value
    skipped = collections.Counter()
    for ctx in ctxs:
        y = ctx["y"]
        S = mc.load_season(mc.code_for(y))
        gd = collections.defaultdict(float); g = collections.Counter()
        for m in S:
            gd[m["home"]] += m["hg"] - m["ag"]; gd[m["away"]] += m["ag"] - m["hg"]; g[m["home"]] += 1; g[m["away"]] += 1
        vals = {}
        for t in ctx["teams"]:
            v = SV.get((ALIAS.get(t, t), y))
            if v and v[1] >= MIN_PLAYERS and v[0] > 0:
                vals[t] = math.log(v[0])
            else:
                skipped[y] += 1
        if len(vals) < 8:
            continue
        mean = np.mean(list(vals.values()))
        for t, lv in vals.items():
            a, d = ctx["prior_mult"][t]
            rows.append({"y": y, "team": t, "prior": math.log(a / d), "value": lv - mean,
                         "promoted": t in ctx["promoted"], "gd": gd[t] / g[t]})
    print(f"{len(rows)} club-seasons with usable squad values across {len({r['y'] for r in rows})} seasons; "
          f"clubs without enough coverage skipped per season: {dict(sorted(skipped.items()))}")
    R = {k: np.array([r[k] for r in rows], float) for k in ("y", "prior", "value", "promoted", "gd")}

    def design(idx, cols):
        return np.column_stack([np.ones(idx.sum())] + [R[c][idx] for c in cols])

    print("\n── How strongly does each predict a season's goal difference per game? (correlation, all rows) ──")
    for c in ("prior", "value"):
        print(f"  {c:<8} r = {np.corrcoef(R[c], R['gd'])[0, 1]:+.2f}")
    print(f"  prior and value correlate with each other at r = {np.corrcoef(R['prior'], R['value'])[0, 1]:+.2f}")
    est = R["promoted"] == 0
    print(f"  established clubs only: prior r = {np.corrcoef(R['prior'][est], R['gd'][est])[0, 1]:+.2f}, "
          f"value r = {np.corrcoef(R['value'][est], R['gd'][est])[0, 1]:+.2f}")
    pro = ~est
    if pro.sum() > 5:
        print(f"  newly promoted clubs ({pro.sum()} club-seasons; their prior is one shared constant): "
              f"value r = {np.corrcoef(R['value'][pro], R['gd'][pro])[0, 1]:+.2f}")

    # walk-forward: for each season, fit on earlier seasons only
    seasons = sorted(set(R["y"]))
    err = {"A": [], "B": [], "y": [], "pro": []}
    for y in seasons:
        train, test = R["y"] < y, R["y"] == y
        if len(set(R["y"][train])) < 3:
            continue                                            # need a few seasons to fit on
        for tag, cols in (("A", ["prior"]), ("B", ["prior", "value"])):
            beta = np.linalg.lstsq(design(train, cols), R["gd"][train], rcond=None)[0]
            pred = design(test, cols) @ beta
            err[tag] += list((R["gd"][test] - pred) ** 2)
        err["y"] += [y] * int(test.sum()); err["pro"] += list(R["promoted"][test])
    A, B, Y, P = (np.array(err[k]) for k in ("A", "B", "y", "pro"))

    def report(label, m):
        if m.sum() < 5:
            return
        dd = B[m] - A[m]
        se = dd.std(ddof=1) / math.sqrt(len(dd))
        print(f"  {label:<34}{m.sum():>5}{np.sqrt(A[m].mean()):>12.3f}{np.sqrt(B[m].mean()):>12.3f}"
              f"{dd.mean():>+13.4f}{se:>9.4f}{dd.mean() / se if se else 0:>6.1f}")

    print(f"\n── Walk-forward out-of-sample error in goal difference per game (lower is better) ──")
    print(f"  {'':<34}{'clubs':>5}{'RMSE: A':>12}{'RMSE: B':>12}{'Δ sq. error':>13}{'±SE':>9}{'t':>6}")
    print("  (A = prior only, B = prior + squad value; Δ < 0 means value helps)")
    report("fit seasons (before 2020)", Y < HELD_FROM)
    report("HELD-OUT seasons (2020 onwards)", Y >= HELD_FROM)
    report("all seasons", Y > 0)
    report("  established clubs, all seasons", (P == 0))
    report("  newly promoted clubs, all seasons", (P == 1))


if __name__ == "__main__":
    main()
