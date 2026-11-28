#!/usr/bin/env python3
"""
home_sweep.py — how should the fit handle home advantage?

The fit estimates this season's league home and away scoring rates, pulled
toward an anchor with pseudo-matches, and gives every side the same home
advantage. Home advantage swings a lot between seasons (home/away goals ratio
1.01 in 2020/21 with no crowds, 1.06–1.35 since), so three things are tested:

  anchor   where the league rates are pulled: last season (production) or the
           mean of the last 3 seasons (robust to one odd season)
  k        anchor strength, a multiple of production's pseudo-matches:
           0 = this season's rates alone … 1 = production … 1e6 = fixed
  lam_ha   per-team home advantage (home scoring and home conceding factors
           per side), shrunk to the league's with lam_ha pseudo-games;
           None = one league-wide home advantage (production)

Chosen on the FIT seasons (2008/09–2019/20), the best is scored ONCE on the
held-out TEST seasons (2020/21–2025/26, which include the no-crowd season)
against production.

Usage:  python3 home_sweep.py --target games
        python3 home_sweep.py --target finish --sims 8000
"""

import argparse
import math
import sys
import time

import blend_sweep as bs

BLEND = {"games": 0.60, "finish": 0.40}       # the two production models
PROD = ("last", 1.0, None)

CONFIGS = ([(a, k, None) for a in ("last", "3yr") for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 1e6)]
           + [("last", 1.0, lh) for lh in (40.0, 20.0, 10.0, 5.0)])


def name(c):
    a, k, lh = c
    ks = "fixed" if k >= 1e5 else ("free" if k == 0 else f"×{k:g}")
    return f"anchor {a:<4} {ks:<6}" + (f" per-team HA λ={lh:g}" if lh else "")


def metric(ctxs, c, target, sims):
    a, k, lh = c
    kw = {"anchor": a, "k_home": k, "lam_ha": lh}
    if target == "games":
        return bs.score_games(ctxs, BLEND["games"], **kw)[0]
    return bs.score_finish(ctxs, BLEND["finish"], sims, **kw)["both"]


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["games", "finish"], required=True)
    ap.add_argument("--sims", type=int, default=8000)
    ap.add_argument("--test-from", type=int, default=2020)
    args = ap.parse_args()
    T = args.target
    ctxs = bs.build_contexts()
    fit = [c for c in ctxs if c["y"] < args.test_from]
    test = [c for c in ctxs if c["y"] >= args.test_from]
    label = "single-game RPS (match model 60:40)" if T == "games" else "finishing RPS (season model 40:60)"
    print(f"Target: {label}.  Fit {len(fit)} seasons, test {len(test)}.")

    t0 = time.time()
    res = {}
    for c in CONFIGS:
        res[c] = metric(fit, c, T, args.sims)
        print(f"  {name(c)} done ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    base = res[PROD]
    print(f"\n══ FIT seasons: Δ vs production (×1e4, negative = better) ══")
    print(f"{'configuration':<40}{'score':>10}{'Δ ×1e4':>9}{'±SE':>7}{'t':>6}")
    for c in CONFIGS:
        d = res[c] - base; se = _se(d)
        tag = "  ← production" if c == PROD else ""
        print(f"{name(c):<40}{res[c].mean():>10.5f}{d.mean() * 1e4:>+9.2f}{se * 1e4:>7.2f}"
              f"{(d.mean() / se if se else 0):>6.1f}{tag}")
    best = min(res, key=lambda c: res[c].mean())
    print(f"\nBest on fit: {name(best)}")

    print(f"\n══ HELD-OUT TEST ({len(test)} seasons, never used for choosing) ══")
    cands = [PROD] + ([best] if best != PROD else [])
    out = {c: metric(test, c, T, args.sims) for c in cands}
    print(f"{'configuration':<40}{'score':>10}{'Δ vs production':>17}{'±SE':>10}")
    for c in cands:
        d = out[c] - out[PROD]
        print(f"{name(c):<40}{out[c].mean():>10.5f}{d.mean():>+17.6f}{_se(d):>10.6f}")
    if best == PROD:
        print("  production was already best on the fit seasons — nothing to test")
    print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
