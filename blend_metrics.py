#!/usr/bin/env python3
"""
blend_metrics.py — what else belongs in each game's rate besides goals and shots on target?

The fit scores each game as  0.6·goals + 0.4·(shots on target × the league's goals
per shot on target).  football-data also records, for every division and season,
total shots, corners, fouls and yellow cards. This blends in a small slice (5%, 10%…)
of each, converted to goals at its own league rate:

    shots      total shots
    corners    corners won
    foulswon   fouls the OPPONENT committed (fouls a side won)
    cards      yellow cards the OPPONENT picked up

Tested on all four divisions pooled (about 5× the games of the Premier League alone):

  Stage 1  each stat added on its own at 5, 10, 15, 20, 30%, the remainder split
           goals : shots-on-target 60 : 40 as today. Pooled change in ranked
           probability score, and how many of the four divisions improve.
  Stage 2  coordinate descent over all four stats together (each swept with the
           others held at their current best, until a pass changes nothing).

Everything is chosen on the FIT seasons (before 2020) and the winner is scored ONCE on
the held-out seasons (2020/21 on), against the current 60 : 40 blend, with win/draw/loss
log-loss reported beside RPS so the answer doesn't depend on one scoring rule.

Usage:  python3 blend_metrics.py
"""

import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import math
import multiprocessing as mp
import time

import numpy as np

import blend_sweep as bs

LEAGUES = ["E0", "E1", "E2", "E3"]
NAMES = {"E0": "Premier League", "E1": "Championship", "E2": "League One", "E3": "League Two"}
HELD_FROM = 2020
EXTRAS = ["shots", "corners", "foulswon", "cards"]
BASE = (0.6, 0.4)                                   # goals : shots on target, as today
FIT, TEST = {}, {}


def make_blend(extra):
    rest = 1.0 - sum(extra.values())
    return {"goals": rest * BASE[0], "sot": rest * BASE[1], **{k: v for k, v in extra.items() if v}}


def _run(task):
    which, extra = task
    pool = FIT if which == "fit" else TEST
    out = {}
    for lg in LEAGUES:
        r = bs.score_games(pool[lg], BASE[0], blend=make_blend(extra))
        out[lg] = (r[0], r[1])                       # RPS, win/draw/loss log-loss per game
    return out


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.any() else 0.0


def main():
    for lg in LEAGUES:
        ctxs = bs.build_contexts(lg)
        FIT[lg] = [c for c in ctxs if c["y"] < HELD_FROM]
        TEST[lg] = [c for c in ctxs if c["y"] >= HELD_FROM]
    pool = mp.get_context("fork").Pool(min(8, os.cpu_count() or 4))
    cache, t0 = {}, time.time()
    key = lambda e: tuple(sorted((k, v) for k, v in e.items() if v))

    def evaluate(extras):
        todo = [e for e in extras if key(e) not in cache]
        for e, r in zip(todo, pool.map(_run, [("fit", e) for e in todo])):
            cache[key(e)] = r
        return [cache[key(e)] for e in extras]

    cat = lambda r, i: np.concatenate([r[lg][i] for lg in LEAGUES])
    base = evaluate([{}])[0]
    print(f"fit games {sum(len(base[lg][0]) for lg in LEAGUES)}; baseline = goals 60 / shots on target 40")

    # ── Stage 1: each stat on its own ──
    print("\n══ Stage 1: one stat at a time (pooled fit seasons; Δ RPS ×1e-4, negative = better) ══")
    print(f"{'stat':<10}{'weight':>8}{'Δ RPS':>9}{'±SE':>7}{'t':>6}{'divisions improved':>20}{'Δ WDL log-loss ×1e-4':>24}")
    for e in EXTRAS:
        res = evaluate([{e: w} for w in (0.05, 0.10, 0.15, 0.20, 0.30)])
        for w, r in zip((0.05, 0.10, 0.15, 0.20, 0.30), res):
            d = cat(r, 0) - cat(base, 0); dl = cat(r, 1) - cat(base, 1)
            better = sum(1 for lg in LEAGUES if (r[lg][0] - base[lg][0]).mean() < 0)
            print(f"{e:<10}{w:>8.0%}{d.mean() * 1e4:>+9.2f}{_se(d) * 1e4:>7.2f}{d.mean() / _se(d) if _se(d) else 0:>6.1f}"
                  f"{better:>16}/4{dl.mean() * 1e4:>+24.2f}")
        print()

    # ── Stage 2: coordinate descent over all four ──
    grid = [0.0, 0.05, 0.10, 0.20]
    cfg = {e: 0.0 for e in EXTRAS}
    print("══ Stage 2: all stats together, coordinate descent ══")
    for n in range(1, 5):
        changed = False
        for e in EXTRAS:
            cands = [{**cfg, e: v} for v in grid if sum({**cfg, e: v}.values()) <= 0.5]
            res = evaluate(cands)
            scores = [cat(r, 0).mean() for r in res]
            best = cands[int(np.argmin(scores))][e]
            print(f"  pass {n}  {e:<9} " + "  ".join(f"{c[e]:.0%}:{(s - cat(base, 0).mean()) * 1e4:+.2f}"
                  for c, s in zip(cands, scores)) + f"   → {best:.0%}  ({time.time() - t0:.0f}s)", flush=True)
            if best != cfg[e]:
                changed = True; cfg[e] = best
        if not changed:
            break
    chosen = {k: v for k, v in cfg.items() if v}
    print(f"\nChosen on the pooled fit seasons: {chosen or 'no extra stat'}  → blend {make_blend(chosen)}")
    r = evaluate([cfg])[0]
    d = cat(r, 0) - cat(base, 0)
    print(f"On the fit seasons: pooled Δ RPS {d.mean() * 1e4:+.2f} ± {_se(d) * 1e4:.2f} ×1e-4 (t = {d.mean() / _se(d) if _se(d) else 0:.1f})")
    if not chosen:
        return

    # ── held-out ──
    print(f"\n══ HELD-OUT 2020/21 onwards (never used for choosing) ══")
    hp, hc = pool.map(_run, [("test", {}), ("test", cfg)])
    print(f"{'division':<16}{'games':>7}{'current':>10}{'chosen':>10}{'Δ RPS ×1e-4':>13}{'±SE':>7}{'t':>6}{'Δ WDL LL ×1e-4':>16}")
    for lg in LEAGUES + ["all"]:
        a = hp[lg][0] if lg != "all" else np.concatenate([hp[x][0] for x in LEAGUES])
        b = hc[lg][0] if lg != "all" else np.concatenate([hc[x][0] for x in LEAGUES])
        la = hp[lg][1] if lg != "all" else np.concatenate([hp[x][1] for x in LEAGUES])
        lb = hc[lg][1] if lg != "all" else np.concatenate([hc[x][1] for x in LEAGUES])
        dd = b - a
        print(f"{NAMES.get(lg, 'all four'):<16}{len(dd):>7}{a.mean():>10.5f}{b.mean():>10.5f}{dd.mean() * 1e4:>+13.2f}"
              f"{_se(dd) * 1e4:>7.2f}{dd.mean() / _se(dd) if _se(dd) else 0:>6.1f}{(lb - la).mean() * 1e4:>+16.2f}"
              + ("   ← the app's division" if lg == "E0" else ""))
    print(f"  ({time.time() - t0:.0f}s total)")


if __name__ == "__main__":
    main()
