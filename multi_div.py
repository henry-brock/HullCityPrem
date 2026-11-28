#!/usr/bin/env python3
"""
multi_div.py — tune the single-game model's shared settings on FOUR divisions.

Our tuning rests on 12 Premier League fit seasons, which is why so many
fine-tuned settings looked good there and did no better on new seasons.
The Championship, League One and League Two (same data source, same fit) give
about five times as many games to tune the SHARED settings on:

    half_life  days for a game's weight to halve
    lam        pseudo-games pulling every side toward average
    hist_mult  weight of the prior standing in for earlier seasons
    rho        low-score correction
    w          goals : shots-on-target blend (share of goals)

Tuned by COORDINATE DESCENT on all four divisions' seasons before 2020 (each
setting swept with the others held at their current best, repeating until a pass
changes nothing), pooled by game. The chosen configuration is then scored ONCE on
the held-out seasons (2020/21 onwards) — the Premier League first, since that is
what the app forecasts, then the other divisions as a check — against production.

It also prints, for each setting, which value each division prefers, to show
whether pooling the divisions is sound or whether they disagree.

Usage:  python3 multi_div.py
"""

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import math
import multiprocessing as mp
import sys
import time

import numpy as np

import blend_sweep as bs
import method_compare as mc

LEAGUES = ["E0", "E1", "E2", "E3"]
NAMES = {"E0": "Premier League", "E1": "Championship", "E2": "League One", "E3": "League Two"}
HELD_FROM = 2020
PROD = {"half_life": mc.APP_HALF_LIFE, "lam": 5.0, "hist_mult": mc.APP_HIST_MULT,
        "rho": mc.RHO_FIXED, "w": 0.60}
GRIDS = {
    "half_life": [90, 120, 180, 240, 365],
    "lam":       [2.5, 5.0, 10.0],
    "hist_mult": [0.5, 0.75, 1.0, 1.5],
    "rho":       [-0.10, -0.05, 0.0],
    "w":         [0.40, 0.50, 0.60, 0.70, 0.80],
}
FIT, TEST = {}, {}                      # league -> contexts (shared with workers by fork)


def _run(task):
    """One configuration over every division's contexts -> {league: per-game RPS}."""
    which, cfg = task
    pool = FIT if which == "fit" else TEST
    c = dict(PROD); c.update(cfg)
    hk = {k: c[k] for k in ("half_life", "lam", "hist_mult", "rho")}
    return {lg: bs.score_games(pool[lg], c["w"], **hk)[0] for lg in LEAGUES}


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.any() else 0.0


def main():
    for lg in LEAGUES:
        ctxs = bs.build_contexts(lg)
        FIT[lg] = [c for c in ctxs if c["y"] < HELD_FROM]
        TEST[lg] = [c for c in ctxs if c["y"] >= HELD_FROM]
    nfit = {lg: sum(len(g) for c in FIT[lg] for _, _, g in c["weeks"]) for lg in LEAGUES}
    ntest = {lg: sum(len(g) for c in TEST[lg] for _, _, g in c["weeks"]) for lg in LEAGUES}
    print(f"fit games: {nfit} (total {sum(nfit.values())}); held-out games: {ntest}")

    pool = mp.get_context("fork").Pool(min(8, os.cpu_count() or 4))
    cache = {}

    def evaluate(cfgs):
        todo = [c for c in cfgs if tuple(sorted(c.items())) not in cache]
        for c, r in zip(todo, pool.map(_run, [("fit", c) for c in todo])):
            cache[tuple(sorted(c.items()))] = r
        return [cache[tuple(sorted(c.items()))] for c in cfgs]

    pooled = lambda r: np.concatenate([r[lg] for lg in LEAGUES]).mean()
    cfg, t0 = {}, time.time()
    for n in range(1, 6):
        changed = False
        print(f"\n════ pass {n} ════", flush=True)
        for param, grid in GRIDS.items():
            cur = cfg.get(param, PROD[param])
            cands = [({**cfg, param: v}) for v in grid]
            res = evaluate(cands)
            scores = [pooled(r) for r in res]
            base = scores[grid.index(cur)] if cur in grid else None
            best = grid[int(np.argmin(scores))]
            print(f"  {param:<10} pooled RPS ×1e4 vs {cur}:  " + "  ".join(
                f"{v}:{(s - base) * 1e4:+.1f}" for v, s in zip(grid, scores)) + f"   → {best}  ({time.time() - t0:.0f}s)", flush=True)
            if best != cur:
                changed = True; cfg[param] = best
        print(f"  after pass {n}: {cfg or 'production'}", flush=True)
        if not changed:
            break
    chosen = {k: v for k, v in cfg.items() if v != PROD[k]}
    print(f"\nChosen on the pooled fit seasons (changes from production): {chosen or 'none'}")

    # do the divisions agree?  each division's own best value, others at the chosen config
    print("\n── Does each division prefer the same value? (best value per division, others at the chosen config) ──")
    print(f"{'setting':<11}{'chosen':>8}" + "".join(f"{lg:>9}" for lg in LEAGUES))
    for param, grid in GRIDS.items():
        res = evaluate([{**cfg, param: v} for v in grid])
        row = f"{param:<11}{cfg.get(param, PROD[param]):>8}"
        for lg in LEAGUES:
            row += f"{grid[int(np.argmin([r[lg].mean() for r in res]))]:>9}"
        print(row)

    # fit-season effect of the chosen config vs production, pooled and per division
    pr, ch = evaluate([{}, cfg])
    d = np.concatenate([ch[lg] - pr[lg] for lg in LEAGUES])
    print(f"\nOn the fit seasons: pooled Δ {d.mean() * 1e4:+.2f} ± {_se(d) * 1e4:.2f} ×1e-4 (t = {d.mean() / _se(d) if _se(d) else 0:.1f})")

    # ── held-out ──
    print(f"\n══ HELD-OUT 2020/21 onwards (never used for choosing) ══")
    ho_p, ho_c = pool.map(_run, [("test", {}), ("test", cfg)])
    print(f"{'division':<16}{'games':>7}{'production':>12}{'chosen':>10}{'Δ ×1e-4':>10}{'±SE':>7}{'t':>6}")
    allp, allc = [], []
    for lg in LEAGUES:
        dd = ho_c[lg] - ho_p[lg]; allp.append(ho_p[lg]); allc.append(ho_c[lg])
        print(f"{NAMES[lg]:<16}{len(dd):>7}{ho_p[lg].mean():>12.5f}{ho_c[lg].mean():>10.5f}"
              f"{dd.mean() * 1e4:>+10.2f}{_se(dd) * 1e4:>7.2f}{dd.mean() / _se(dd) if _se(dd) else 0:>6.1f}"
              + ("   ← the app's division" if lg == "E0" else ""))
    dd = np.concatenate(allc) - np.concatenate(allp)
    print(f"{'all four':<16}{len(dd):>7}{np.concatenate(allp).mean():>12.5f}{np.concatenate(allc).mean():>10.5f}"
          f"{dd.mean() * 1e4:>+10.2f}{_se(dd) * 1e4:>7.2f}{dd.mean() / _se(dd) if _se(dd) else 0:>6.1f}")
    print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
