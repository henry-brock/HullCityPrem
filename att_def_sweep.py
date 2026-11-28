#!/usr/bin/env python3
"""
att_def_sweep.py — should attack and defence ratings lean on shots on target
by different amounts?

The fit turns each game into a blended "goals" figure. Today one blend feeds
both the scoring side's ATTACK rating and the conceding side's DEFENCE rating.
Finishing and keeping need not repeat equally, so this searches a separate
attack weight wA and defence weight wD:

    attack rate  = wA·goals scored   + (1−wA)·SoT-implied
    defence rate = wD·goals conceded + (1−wD)·SoT-implied

Grid: wA, wD ∈ {0.2, 0.3, …, 0.8} (49 pairs), chosen on the FIT seasons
(2008/09–2019/20) against one target, then the best pair is scored ONCE on the
held-out TEST seasons (2020/21–2025/26) against the production single blend
(wA = wD).

Usage:  python3 att_def_sweep.py --target games            # match model, production 0.60
        python3 att_def_sweep.py --target finish --sims 8000  # season model, production 0.40
"""

import argparse
import math
import sys
import time

import numpy as np

import blend_sweep as bs

GRID = [round(0.2 + 0.1 * k, 1) for k in range(7)]
PRODUCTION = {"games": 0.60, "finish": 0.40}


def metric(ctxs, wa, wd, target, sims):
    if target == "games":
        return bs.score_games(ctxs, wa, wd)[0]
    return bs.score_finish(ctxs, wa, sims, wd=wd)["both"]


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["games", "finish"], required=True)
    ap.add_argument("--sims", type=int, default=8000)
    ap.add_argument("--test-from", type=int, default=2020)
    args = ap.parse_args()
    T, prod = args.target, PRODUCTION[args.target]
    ctxs = bs.build_contexts()
    fit = [c for c in ctxs if c["y"] < args.test_from]
    test = [c for c in ctxs if c["y"] >= args.test_from]
    label = "single-game RPS" if T == "games" else "finishing RPS (1 Nov & 1 Mar)"
    print(f"Target: {label}.  Fit {len(fit)} seasons, test {len(test)}.  Production wA = wD = {prod}")

    t0 = time.time()
    res = {}
    for wa in GRID:
        for wd in GRID:
            res[(wa, wd)] = metric(fit, wa, wd, T, args.sims)
        print(f"  wA={wa} row done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    base = res[(prod, prod)]

    print(f"\n══ FIT seasons: Δ {label} vs production (×1e4, negative = better) ══")
    print("  rows = attack weight wA (goals share), columns = defence weight wD")
    print("  wA\\wD" + "".join(f"{wd:>8.1f}" for wd in GRID))
    for wa in GRID:
        print(f"  {wa:>5.1f}" + "".join(f"{(res[(wa, wd)] - base).mean() * 1e4:>+8.1f}" for wd in GRID))
    best = min(res, key=lambda k: res[k].mean())
    d = res[best] - base
    print(f"\nBest on fit: wA = {best[0]}, wD = {best[1]}  "
          f"(Δ {d.mean() * 1e4:+.1f} ± {_se(d) * 1e4:.1f} ×1e4 vs production, "
          f"t = {d.mean() / _se(d) if _se(d) else 0:.1f})")
    diag = min(GRID, key=lambda w: res[(w, w)].mean())
    print(f"Best single blend on the same grid: {diag}")

    print(f"\n══ HELD-OUT TEST ({len(test)} seasons, never used for choosing) ══")
    cands = [("production  wA=wD=%.1f" % prod, prod, prod),
             ("best on fit wA=%.1f wD=%.1f" % best, best[0], best[1])]
    if (diag, diag) not in ((prod, prod), best):
        cands.append(("best single blend %.1f" % diag, diag, diag))
    out = {name: metric(test, wa, wd, T, args.sims) for name, wa, wd in cands}
    b = out[cands[0][0]]
    print(f"{'model':<30}{'score':>10}{'Δ vs production':>18}{'±SE':>10}")
    for name, _, _ in cands:
        dd = out[name] - b
        print(f"{name:<30}{out[name].mean():>10.5f}{dd.mean():>+18.6f}{_se(dd):>10.6f}")
    print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
