#!/usr/bin/env python3
"""
param_sweep.py — tune the Dixon-Coles fit's remaining settings, per model.

One at a time around production, on the FIT seasons (2008/09–2019/20):

  match model  (single-game RPS, blend 60:40)
      rho        low-score correction (single-game probabilities only)
      half_life  days for a game's weight to halve
      lam        pseudo-games pulling every side to average
      hist_mult  weight of the prior standing in for past seasons (× production)
  season model (finishing-position RPS from 1 Nov and 1 Mar, blend 40:60)
      half_life, lam, hist_mult   as above
      drift      weekly strength drift in the simulation
      doubt      share of the fit's own uncertainty simulated

Tuned by COORDINATE DESCENT: each setting is swept with the others held at
their current best, passes repeating until nothing changes. (Taking each
setting's best alone and combining them failed: half-life, shrinkage and prior
weight overlap, so their individual optima stacked into an overshoot that was
worse held out.) The chosen configuration is scored ONCE on the held-out TEST
seasons (2020/21–2025/26) against production. Adopt only if it wins there.

Usage:  python3 param_sweep.py --model match
        python3 param_sweep.py --model season --sims 8000
"""

import argparse
import math
import sys
import time

import blend_sweep as bs
import method_compare as mc

PROD = {"rho": mc.RHO_FIXED, "half_life": mc.APP_HALF_LIFE, "lam": 5.0, "hist_mult": mc.APP_HIST_MULT,
        "drift": mc.DRIFT, "doubt": mc.DOUBT}
GRIDS = {
    "match": {
        "rho":       [-0.20, -0.15, -0.10, -0.075, -0.05, -0.025, 0.0, 0.025, 0.05],
        "half_life": [60, 90, 120, 180, 240, 365],
        "lam":       [1.0, 2.5, 5.0, 10.0, 20.0],
        "hist_mult": [0.5, 0.75, 1.0, 1.5, 2.0],
    },
    "season": {
        "half_life": [60, 90, 120, 180, 240, 365],
        "lam":       [1.0, 2.5, 5.0, 10.0, 20.0],
        "hist_mult": [0.5, 0.75, 1.0, 1.5, 2.0],
        "drift":     [0.0, 0.005, 0.01, 0.02, 0.03, 0.05],
        "doubt":     [0.3, 0.45, 0.6, 0.8, 1.0],
    },
}
BLEND = {"match": 0.60, "season": 0.40}


def score(ctxs, model, cfg, sims):
    if model == "match":
        r = bs.score_games(ctxs, BLEND["match"], **cfg)
        return r[0], r[2]                     # RPS per game, exact-score log-loss per game
    f = bs.score_finish(ctxs, BLEND["season"], sims, **cfg)
    return f["both"], None


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0


def coordinate_descent(fit, M, sims, max_passes=4):
    """Sweep each setting with the OTHERS held at their current best, and repeat
    passes until one changes nothing. Unlike one-at-a-time-then-combine, every
    choice is made in the presence of the others, so overlapping settings
    (half-life, shrinkage and prior weight all trade older evidence against
    average) can't each be pushed to an extreme that only works alone."""
    cfg = {}                                    # empty = production
    cache = {}

    def ev(c):
        key = tuple(sorted(c.items()))
        if key not in cache:
            cache[key] = score(fit, M, c, sims)
        return cache[key]

    t0 = time.time()
    for n in range(1, max_passes + 1):
        changed = False
        print(f"\n════ pass {n} ════")
        for param, grid in GRIDS[M].items():
            cur = cfg.get(param, PROD[param])
            res = {v: ev({**cfg, param: v} if v != PROD[param] else {k: x for k, x in cfg.items() if k != param})
                   for v in grid}
            base = res[cur][0]
            best = min(res, key=lambda v: res[v][0].mean())
            line = "  ".join(f"{v}:{(res[v][0] - base).mean() * 1e4:+.1f}" for v in grid)
            print(f"  {param:<10} Δ×1e4 vs {cur}:  {line}   → {best}  ({time.time() - t0:.0f}s)", flush=True)
            if best != cur:
                changed = True
                if best == PROD[param]:
                    cfg.pop(param, None)
                else:
                    cfg[param] = best
        print(f"  after pass {n}: {cfg or 'production'}")
        if not changed:
            break
    return cfg, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["match", "season"], required=True)
    ap.add_argument("--sims", type=int, default=8000)
    ap.add_argument("--test-from", type=int, default=2020)
    args = ap.parse_args()
    M = args.model
    ctxs = bs.build_contexts()
    fit = [c for c in ctxs if c["y"] < args.test_from]
    test = [c for c in ctxs if c["y"] >= args.test_from]
    print(f"{M.upper()} MODEL — coordinate descent on fit {len(fit)} seasons, test {len(test)}")
    t0 = time.time()
    chosen, ev = coordinate_descent(fit, M, args.sims)

    print(f"\nChosen on fit seasons (changes from production): {chosen or 'none'}")
    if not chosen:
        return
    b, c = ev({})[0], ev(chosen)[0]
    d = c - b
    print(f"On fit: {c.mean():.5f} vs {b.mean():.5f}  Δ {d.mean() * 1e4:+.2f} ± {_se(d) * 1e4:.2f} ×1e4  "
          f"(t = {d.mean() / _se(d) if _se(d) else 0:.1f})")

    print(f"\n══ HELD-OUT TEST ({len(test)} seasons, never used for choosing) ══")
    p, p_ll = score(test, M, {}, args.sims)
    c, c_ll = score(test, M, chosen, args.sims)
    d = c - p
    print(f"{'production':<12}{p.mean():>10.5f}" + (f"   exact-score LL {p_ll.mean():.5f}" if M == "match" else ""))
    print(f"{'chosen':<12}{c.mean():>10.5f}" + (f"   exact-score LL {c_ll.mean():.5f}" if M == "match" else ""))
    print(f"Δ chosen − production: {d.mean():+.6f} ± {_se(d):.6f}  "
          f"({'chosen better' if d.mean() < 0 else 'production better'}, t = {d.mean() / _se(d) if _se(d) else 0:.1f})")
    print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
