#!/usr/bin/env python3
"""
champ_prior.py — the app's promoted-side prior (promoted_analyzer.py), rebuilt
walk-forward for any past season so it can be replayed and tested.

For a target PL season starting in year y, each promoted side's prior comes
from its Championship season y-1:

  1. shots → expected goals:  xG = a·SoT + b·off-target, fitted (pooled, no
     intercept) on the Championship and PL seasons involved — the same
     league-neutral lens production uses
  2. league-relative ratings: a side's xG for / against per game over the
     second half of its Championship season, ÷ the Championship average
  3. the division gap: for every side promoted in the 4 previous cohorts
     (Championship c → PL c+1, all finished before season y), regress its
     full-season PL relative xG rating on its Championship one:
         PL_rating = slope · Champ_rating + intercept
  4. prior (goals/game) = (slope · rating + intercept) · 1.40, clamped to
     production's ranges (attack 0.60–1.50, defence 1.20–2.20)

Nothing here sees season y's results, so the replay stays honest.
"""

import csv
import io
import sys

import requests

from championship_scraper import CACHE_DIR, URL, fit_xg, half_matches, parse_matches, team_table
import championship_scraper as cs

PL_AVG = 1.40
ATK_RANGE, DEF_RANGE = (0.60, 1.50), (1.20, 2.20)     # promoted_analyzer.py
N_COHORTS = 4                                        # promoted_analyzer.py


def _code(y):
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _raw(code, league):
    """fetch_csv, but tolerant of the older non-UTF-8 files (e.g. 2004/05)."""
    cache = CACHE_DIR / f"{league}_{code}.csv"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    try:
        return cs.fetch_csv(code, league)
    except UnicodeDecodeError:
        resp = requests.get(URL.format(code=code, league=league), timeout=20)
        resp.raise_for_status()
        raw = resp.content.decode("latin-1")
        cache.write_text(raw, encoding="utf-8")
        return raw


_memo = {}


def _matches(code, league):
    k = (code, league)
    if k not in _memo:
        _memo[k] = parse_matches(_raw(code, league))
    return _memo[k]


def _rel(matches, a, b):
    t = team_table(matches, a, b)
    atk = {k: v["xgf"] / v["gp"] for k, v in t.items()}
    dfn = {k: v["xga"] / v["gp"] for k, v in t.items()}
    ma, md = sum(atk.values()) / len(atk), sum(dfn.values()) / len(dfn)
    return {k: atk[k] / ma for k in atk}, {k: dfn[k] / md for k in dfn}, t


def _linreg(xs, ys):
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx if sxx else 0.0
    return slope, my - slope * mx


def promoted_priors(y, teams, half="2nd"):
    """{team: (atk, def) in goals/game} for `teams`, promoted into PL season y,
    from Championship season y-1. `half` = '2nd' (production) or 'full'."""
    cohorts = [(c, c + 1) for c in range(y - 1 - N_COHORTS, y - 1)]
    pool = _matches(_code(y - 1), "E1")[:]
    for c, p in cohorts:
        pool += _matches(_code(c), "E1") + _matches(_code(p), "E0")
    a, b = fit_xg(pool)

    xa, ya, xd, yd = [], [], [], []
    for c, p in cohorts:
        ca, cd, ct = _rel(half_matches(_matches(_code(c), "E1"), half), a, b)
        pa, pd, pt = _rel(_matches(_code(p), "E0"), a, b)
        for t in set(ct) & set(pt):
            if ct[t]["gp"] >= 15 and pt[t]["gp"] >= 20:
                xa.append(ca[t]); ya.append(pa[t]); xd.append(cd[t]); yd.append(pd[t])
    sa, ia = _linreg(xa, ya)
    sd, id_ = _linreg(xd, yd)

    ra, rd, _ = _rel(half_matches(_matches(_code(y - 1), "E1"), half), a, b)
    clamp = lambda v, r: max(r[0], min(r[1], v))
    out = {}
    for t in teams:
        if t in ra:
            out[t] = (clamp((sa * ra[t] + ia) * PL_AVG, ATK_RANGE),
                      clamp((sd * rd[t] + id_) * PL_AVG, DEF_RANGE))
    return out


if __name__ == "__main__":
    # Sanity check against production: 2026/27's promoted sides.
    print("2026/27 (should be close to the app's TEAMS priors):")
    for t, (a, d) in promoted_priors(2026, ["Hull", "Ipswich", "Coventry"]).items():
        print(f"  {t:<10} attack {a:.2f}  defence {d:.2f}")
    print("App: Hull 0.92/1.95  Ipswich 0.99/1.91  Coventry 1.03/1.88 (after rescaling to 1.40)")
