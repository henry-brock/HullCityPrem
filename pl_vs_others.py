#!/usr/bin/env python3
"""
pl_vs_others.py — does anything help the Premier League at the other leagues' expense?

The app only forecasts the Premier League, so a setting that is better for the PL and
worse for the Championship / League One / League Two is still a win. The pooled
four-division runs could not show that: they reported pooled results. This scores the
Premier League and the other three SEPARATELY, on seasons before 2020 (fit) and 2020
onwards (held out), for three kinds of change:

  A  Tune the shared settings on the PREMIER LEAGUE ALONE (coordinate descent over
     half-life, shrinkage, prior weight, rho and the goals share), ignoring the
     other divisions entirely, then score that configuration everywhere.
  B  The Premier League's own preferred values from the four-division run
     (365-day half-life, prior weight ×1.0), score everywhere.
  C  Each extra stat in the goals / shots-on-target blend at 5% and 10%, broken
     down by division.

For each: change in ranked probability score vs the current settings (×1e-4,
negative = better), the Premier League first, then the other three pooled — and a flag
where the PL gains while the others lose.

Usage:  python3 pl_vs_others.py                       # tune for the Premier League alone, B and C as well
        python3 pl_vs_others.py --tune-on E0,E1       # tune for the PL + Championship together
"""

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json
import math
import multiprocessing as mp
import time

import numpy as np

import blend_sweep as bs
import multi_div as md

LEAGUES = ["E0", "E1", "E2", "E3"]
OTHERS = LEAGUES[1:]
NAMES = md.NAMES
HELD_FROM = 2020
BASE = (0.6, 0.4)
FIT, TEST = {}, {}


def _eval(task):
    which, cfg, leagues = task
    pool = FIT if which == "fit" else TEST
    c = dict(md.PROD); c.update({k: v for k, v in cfg.items() if k != "blend"})
    hk = {k: c[k] for k in ("half_life", "lam", "hist_mult", "rho")}
    if "blend" in cfg:
        hk["blend"] = cfg["blend"]
    return {lg: bs.score_games(pool[lg], c["w"], **hk)[0] for lg in leagues}


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.any() else 0.0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune-on", default="E0", help="comma list of divisions to tune on (default E0 = Premier League only)")
    args = ap.parse_args()
    tune = args.tune_on.split(",")
    only_a = tune != ["E0"]                          # the extra-stat and preferred-value rows were done on the first run
    for lg in LEAGUES:
        ctxs = bs.build_contexts(lg)
        FIT[lg] = [c for c in ctxs if c["y"] < HELD_FROM]
        TEST[lg] = [c for c in ctxs if c["y"] >= HELD_FROM]
    pool = mp.get_context("fork").Pool(min(8, os.cpu_count() or 4))
    t0 = time.time()
    cache = {}

    def run(which, cfgs, leagues):
        keys = [(which, json.dumps(c, sort_keys=True), tuple(leagues)) for c in cfgs]
        todo = [(k, c) for k, c in zip(keys, cfgs) if k not in cache]
        for (k, _), r in zip(todo, pool.map(_eval, [(which, c, leagues) for _, c in todo])):
            cache[k] = r
        return [cache[k] for k in keys]

    def delta(r_new, r_old, lgs):
        d = np.concatenate([r_new[lg] - r_old[lg] for lg in lgs])
        return d.mean() * 1e4, _se(d) * 1e4

    def table(title, cfgs_named):
        """each division's change vs production: held out, plus the fit seasons of the divisions tuned on"""
        print(f"\n{title}")
        print(f"{'configuration':<36}{'fit (tuned set)':>17}  {'── HELD OUT: change in each division ──':>56}")
        print(f"{'':<36}{'':>17}{'PL':>13}{'Champ':>13}{'L1':>13}{'L2':>13}  flag")
        pf = run("fit", [{}], LEAGUES)[0]; ph = run("test", [{}], LEAGUES)[0]
        for name, cfg, tuned in cfgs_named:
            f = run("fit", [cfg], LEAGUES)[0]; h = run("test", [cfg], LEAGUES)[0]
            fit_d = delta(f, pf, tuned)
            per = {lg: delta(h, ph, [lg]) for lg in LEAGUES}
            gain = delta(h, ph, tuned)[0]; rest = [lg for lg in LEAGUES if lg not in tuned]
            cost = delta(h, ph, rest)[0] if rest else 0.0
            flag = ("◄ tuned gain, others lose" if gain < 0 < cost else "all gain" if gain < 0 and cost <= 0
                    else "tuned set loses" if gain > 0 else "")
            print(f"{name:<36}{fit_d[0]:>+9.1f}±{fit_d[1]:<5.1f}" + "".join(f"{per[lg][0]:>+8.1f}±{per[lg][1]:<4.1f}" for lg in LEAGUES) + f"  {flag}")

    # ── A. tune on the Premier League alone ──
    label = "+".join(NAMES[lg] for lg in tune)
    print(f"══ A. Coordinate descent on {label} only (the other divisions ignored) ══")
    cfg = {}
    for n in range(1, 6):
        changed = False
        for param, grid in md.GRIDS.items():
            cur = cfg.get(param, md.PROD[param])
            cands = [{**cfg, param: v} for v in grid]
            res = run("fit", cands, tune)
            scores = [np.concatenate([r[lg] for lg in tune]).mean() for r in res]
            base = scores[grid.index(cur)] if cur in grid else None
            best = grid[int(np.argmin(scores))]
            print(f"  pass {n} {param:<10} Δ×1e4 vs {cur}: " + "  ".join(f"{v}:{(s - base) * 1e4:+.1f}" for v, s in zip(grid, scores))
                  + f"  → {best}", flush=True)
            if best != cur:
                changed = True; cfg[param] = best
        if not changed:
            break
    chosen = {k: v for k, v in cfg.items() if v != md.PROD[k]}
    print(f"  chosen for {label}: {chosen or 'production unchanged'}   ({time.time() - t0:.0f}s)")

    named = [(f"A  tuned for {label}", chosen, tune)]
    if not only_a:
        named.append(("B  PL's own preferred values", {"half_life": 365, "lam": 2.5, "hist_mult": 1.0, "w": 0.5}, ["E0"]))
    named.append(("   pooled four-division optimum", {"half_life": 180, "lam": 2.5, "hist_mult": 0.5, "w": 0.5}, LEAGUES))
    table("══ Change vs the current settings, each division (×1e-4 RPS, negative = better) ══", named)
    if only_a:
        print(f"\n({time.time() - t0:.0f}s total)")
        return

    # ── C. extra stats, by division ──
    extras = []
    for e in ("shots", "corners", "foulswon", "cards"):
        for w in (0.05, 0.10):
            extras.append((f"C  {w:.0%} {e}", {"blend": {"goals": (1 - w) * BASE[0], "sot": (1 - w) * BASE[1], e: w}}, ["E0"]))
    table("══ Extra stats in the blend, by division ══", extras)
    print(f"\n({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
