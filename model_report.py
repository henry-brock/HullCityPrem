#!/usr/bin/env python3
"""
model_report.py — the numbers behind the app's "The model" page.

Replays every Premier League season 2008/09–2025/26 from 1 November and
1 March (the model sees only games before that day; the rest of the season is
simulated) and writes cache/model_report.json, which /api/modelreport serves:

  * calibration     — where teams really finished within their simulated range,
                      by tenth (an honest forecast puts 10% in each tenth)
  * reliability     — relegation and top-5 chances against what happened
  * scores          — ranked probability score for where teams finished and for
                      single games, against an even guess, the table as it
                      stood and the bookmakers
  * persistence     — how much of a finishing / keeping gap after 10, 20 and 30
                      games lasted for the rest of the season

Everything is reported twice: over ALL seasons, and over the HELD-OUT seasons
(2020/21 onwards) that played no part in choosing any setting — the settings
were tuned on 2008/09–2019/20, so the held-out figures are the honest ones.

Three models are scored, side by side: the one the app runs ("current": every team
starts at a neutral 1/1 and is rated from this season and the three before it, no
hand-built prior), the Dixon-Coles fit it replaced ("prior": the same fit started from
hand-built priors), and the original model ("previous": a prior blended with this
season's goals, flat correlated noise, mismatch damping, 2–2 / 0–1 boosts).

Usage:  python3 model_report.py [--sims 10000]
        python3 model_report.py --extras-only     # add the simulation-free fields to an existing report
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import method_compare as mc

OUT = Path(__file__).parent / "cache" / "model_report.json"
FIRST_HELD_OUT = 2020                      # first season (start year) not used for tuning
BINS = [(0, .05, "Under 5%"), (.05, .2, "5% to 20%"), (.2, .4, "20% to 40%"),
        (.4, .6, "40% to 60%"), (.6, .8, "60% to 80%"), (.8, .95, "80% to 95%"),
        (.95, 1.01, "95% and over")]
CURRENT, PREVIOUS, PRIOR = "flat", "ours", "dcp+off"


def _tenths(pit):
    u = np.asarray(pit)
    h = [float(((u >= k / 10) & (u < (k + 1) / 10)).mean()) for k in range(10)]
    return {"hist": h, "outer": h[0] + h[9], "n": int(len(u))}


def _reliability(pairs):
    p = np.array([a for a, _ in pairs]); h = np.array([b for _, b in pairs], float)
    rows = []
    for lo, hi, label in BINS:
        m = (p >= lo) & (p < hi)
        rows.append({"label": label, "teams": int(m.sum()),
                     "said": float(p[m].mean()) if m.any() else None,
                     "happened": float(h[m].mean()) if m.any() else None})
    return rows


def _persistence(seasons):
    """Share of a gap after n games that lasted for the rest of the season: the
    slope of 'gap over the rest' on 'gap after n games', over every PL
    team-season. Gaps are per game: finishing = goals scored minus what the
    shots on target usually give; keeping = the same for goals conceded;
    together = goal difference against what the shots usually lead to."""
    out = {}
    for n in (10, 20, 30):
        xs = {"finishing": [], "keeping": [], "together": []}
        ys = {"finishing": [], "keeping": [], "together": []}
        for S in seasons:
            r = sum(m["hg"] + m["ag"] for m in S) / sum(m["hst"] + m["ast"] for m in S)
            for t in mc.teams_of(S):
                g = [m for m in S if t in (m["home"], m["away"])]
                if len(g) < n + 5:
                    continue

                def gaps(gs):
                    gf = sum(m["hg"] if m["home"] == t else m["ag"] for m in gs)
                    ga = sum(m["ag"] if m["home"] == t else m["hg"] for m in gs)
                    sf = sum(m["hst"] if m["home"] == t else m["ast"] for m in gs)
                    sa = sum(m["ast"] if m["home"] == t else m["hst"] for m in gs)
                    k = len(gs)
                    fin, keep = (gf - r * sf) / k, (ga - r * sa) / k
                    return {"finishing": fin, "keeping": keep, "together": fin - keep}
                a, b = gaps(g[:n]), gaps(g[n:])
                for key in xs:
                    xs[key].append(a[key]); ys[key].append(b[key])
        out[str(n)] = {k: float(np.polyfit(xs[k], ys[k], 1)[0]) for k in xs}
        out[str(n)]["n"] = len(xs["finishing"])
    return out


def _extras(report, seasons, idx, held_from):
    """Two fields that need no simulation, so they can be added to an existing
    report without re-running the replay:
      meta.heldOutLabel          e.g. "2020/21 to 2025/26"
      <scope>.games.evenOnOddsGames
          the even-guess score on exactly the games the bookmaker also covers
          (single games are those from 1 November), so the model, the previous
          model, the bookmakers and the even guess are all scored on the same
          games. It equals games.even whenever every game has odds."""
    last = report["meta"]["lastSeason"]
    report["meta"]["heldOutLabel"] = (f"{FIRST_HELD_OUT}/{(FIRST_HELD_OUT + 1) % 100:02d}"
                                      f" to {last}/{(last + 1) % 100:02d}")
    vals = {"all": [], "held": []}
    for i in idx:
        S = seasons[i]; y = mc.start_year(S[0]["season"])
        for m in S:
            if m["date"] >= datetime(y, 11, 1) and m["odds"]:
                v = mc.rps3((1 / 3, 1 / 3, 1 / 3), mc.result(m))
                vals["all"].append(v)
                if i >= held_from:
                    vals["held"].append(v)
    for scope in ("all", "held"):
        report[scope]["games"]["evenOnOddsGames"] = float(np.mean(vals[scope]))
        assert len(vals[scope]) == report[scope]["games"]["nOdds"], \
            "odds-game count disagrees with the replay's"


def _write(report):
    OUT.parent.mkdir(exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1))
    os.replace(tmp, OUT)
    print(f"Wrote {OUT}", file=sys.stderr)


def _split(arr, n_hold):
    arr = list(arr)
    return {"all": arr, "held": arr[len(arr) - n_hold:] if n_hold else []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=10000)
    ap.add_argument("--extras-only", action="store_true",
                    help="add the simulation-free fields to the existing report without re-running the replay")
    args = ap.parse_args()

    mc.W_MATCH, mc.W_SEASON = 0.60, 0.40            # the app's two blends
    tests = [mc.code_for(y) for y in range(2008, 2026)]
    codes = [mc.code_for(y) for y in range(2005, 2026)]
    print(f"Loading {len(codes)} seasons…", file=sys.stderr)
    seasons = [mc.load_season(c) for c in codes]
    idx = [codes.index(c) for c in tests]
    held_from = codes.index(mc.code_for(FIRST_HELD_OUT))
    n_held_seasons = sum(1 for i in idx if i >= held_from)

    if args.extras_only:
        report = json.loads(OUT.read_text())
        _extras(report, seasons, idx, held_from)
        _write(report)
        print(f"Added to the existing report (made {report['meta']['madeOn']}, "
              f"{report['meta']['sims']:,} sims): heldOutLabel = {report['meta']['heldOutLabel']!r}; "
              f"evenOnOddsGames held {report['held']['games']['evenOnOddsGames']:.4f} "
              f"all {report['all']['games']['evenOnOddsGames']:.4f}")
        return

    t0 = time.time()
    res, games, _ = mc.run(seasons, idx, [PREVIOUS, PRIOR, CURRENT], args.sims, 5.0, 2026)
    print(f"Replay done in {time.time() - t0:.0f}s", file=sys.stderr)

    per_season = 20                                  # PL teams per season
    nh = n_held_seasons * per_season
    report = {"meta": {
        "madeOn": datetime.now().strftime("%Y-%m-%d"), "sims": args.sims,
        "seasons": "2008/09 to 2025/26",
        "firstSeason": 2008, "lastSeason": 2025, "nSeasons": len(idx),
        "heldOutFrom": FIRST_HELD_OUT, "nHeldOut": n_held_seasons,
        "matchBlend": 0.60, "seasonBlend": 0.40,
        "currentModel": "neutral 1/1 start, rated from this season and the three before it"}}

    for scope, take in (("all", lambda a: list(a)), ("held", lambda a: list(a)[len(a) - nh:])):
        sc = {"calibration": {}, "reliability": {}, "finishRps": {}}
        for cp in ("nov", "mar"):
            sc["calibration"][cp] = {name: _tenths(take(res[cp][name]["pit"])) for name in (CURRENT, PREVIOUS, PRIOR)}
            sc["reliability"][cp] = {
                "relegation": _reliability(take(res[cp][CURRENT]["rel"])),
                "top5": _reliability(take(res[cp][CURRENT]["top5"]))}
            sc["finishRps"][cp] = {
                "current": float(np.mean(take(res[cp][CURRENT]["rps"]))),
                "previous": float(np.mean(take(res[cp][PREVIOUS]["rps"]))),
                "prior": float(np.mean(take(res[cp][PRIOR]["rps"]))),
                "even": float(np.mean(take(res[cp]["even"]["rps"]))),
                "table": float(np.mean(take(res[cp]["table"]["rps"])))}
        # single games from 1 Nov: score everything on the games the bookmaker covers too
        season_tag = np.array(games["season"]); has_odds = np.array(games["odds"], bool)
        sel = (season_tag >= held_from) if scope == "held" else np.ones(len(season_tag), bool)
        cov = sel & has_odds
        book = np.array(games["book"])                # one entry per game with odds, in order
        book_sel = sel[has_odds]
        sc["games"] = {
            "n": int(sel.sum()), "nOdds": int(cov.sum()),
            "current": float(np.array(games[CURRENT])[sel].mean()),
            "previous": float(np.array(games[PREVIOUS])[sel].mean()),
            "prior": float(np.array(games[PRIOR])[sel].mean()),
            "even": float(np.array(games["even"])[sel].mean()),
            "currentOnOddsGames": float(np.array(games[CURRENT])[cov].mean()),
            "previousOnOddsGames": float(np.array(games[PREVIOUS])[cov].mean()),
            "priorOnOddsGames": float(np.array(games[PRIOR])[cov].mean()),
            "bookmakers": float(book[book_sel].mean())}
        report[scope] = sc

    report["persistence"] = _persistence(seasons)
    _extras(report, seasons, idx, held_from)
    _write(report)
    g = report["held"]["games"]
    print(f"Held out: single games current {g['current']:.4f} previous {g['previous']:.4f} "
          f"bookmakers {g['bookmakers']:.4f} (n={g['n']}); outer tenths Nov "
          f"{report['held']['calibration']['nov'][CURRENT]['outer'] * 100:.1f}%")


if __name__ == "__main__":
    main()
