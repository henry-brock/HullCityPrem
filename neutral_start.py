#!/usr/bin/env python3
"""
neutral_start.py — start every team from a neutral 1/1 attack and defence.

Today each side starts from a hand-built prior (the model's 3-season ratings for
established sides, a shared prior for promoted ones) and results move it. A prior
can carry bias, so this tests starting everyone at exactly 1.0 attack / 1.0 defence
and letting DATA do all the work: the fit uses the real results of this season AND
the three before it, each game weighted by age. That keeps the memory of earlier
seasons (a plain "everyone at 1/1, this season only" start throws it away and is much
worse — tested separately) without any hand-built prior.

Variants, all at 1/1 for established sides:
    hist_flat           promoted sides also at 1/1 (nothing hand-built anywhere)
    hist_flat_promoted  promoted sides on one shared promoted-side prior

For each, the half-life (how fast old games fade) and shrinkage are chosen on the FIT
seasons (2008/09–2019/20), then the winner is scored ONCE on the held-out seasons
(2020/21–2025/26), against today's priors. Reported for single games (the match model)
and for where teams finish (the season model that drives the simulations).

Caveat: the replay's "today's priors" are the 3-season ratings, not the app's Opta
composite (which exists only from 2023/24 and so cannot be replayed).

Usage:  python3 neutral_start.py
"""

import math

import numpy as np

import blend_sweep as bs

HELD_FROM = 2020
MODES = ("hist_flat", "hist_flat_promoted")
HALF_LIVES = (120, 240, 365)
LAMS = (2.5, 5.0, 10.0)


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.any() else 0.0


def main():
    ctxs = bs.build_contexts("E0")
    fit = [c for c in ctxs if c["y"] < HELD_FROM]; test = [c for c in ctxs if c["y"] >= HELD_FROM]
    prod = {"fit": bs.score_games(fit, 0.6), "test": bs.score_games(test, 0.6)}
    print(f"fit games {len(prod['fit'][0])}, held-out games {len(prod['test'][0])}")

    print("\n══ FIT seasons, single games (Δ RPS vs today's priors, ×1e-4; negative = better) ══")
    print(f"{'start':<40}{'Δ RPS':>9}{'±SE':>7}{'Δ WDL LL':>11}")
    flat = bs.score_games(fit, 0.6, prior_mode="flat")
    d = flat[0] - prod["fit"][0]
    print(f"{'everyone 1/1, this season only (known bad)':<40}{d.mean() * 1e4:>+9.1f}{_se(d) * 1e4:>7.1f}{(flat[1] - prod['fit'][1]).mean() * 1e4:>+11.1f}")
    chosen = {}
    for mode in MODES:
        res = {}
        for hl in HALF_LIVES:
            for lam in LAMS:
                r = bs.score_games(fit, 0.6, prior_mode=mode, half_life=hl, lam=lam)
                res[(hl, lam)] = r
                d = r[0] - prod["fit"][0]
                print(f"{mode + f'  half-life {hl}d  λ {lam:g}':<40}{d.mean() * 1e4:>+9.1f}{_se(d) * 1e4:>7.1f}{(r[1] - prod['fit'][1]).mean() * 1e4:>+11.1f}", flush=True)
        chosen[mode] = min(res, key=lambda k: res[k][0].mean())
        print(f"   best on fit for {mode}: half-life {chosen[mode][0]}d, λ {chosen[mode][1]:g}\n")

    print("══ HELD-OUT 2020/21–2025/26 (never used for choosing) ══")
    print("Single games (match model, 60:40 goals:SoT):")
    print(f"{'start':<44}{'RPS':>9}{'Δ ×1e-4':>10}{'±SE':>7}{'t':>6}{'Δ WDL LL ×1e-4':>16}")
    print(f"{'today (3-season ratings prior)':<44}{prod['test'][0].mean():>9.5f}")
    held = {}
    for mode, (hl, lam) in chosen.items():
        r = bs.score_games(test, 0.6, prior_mode=mode, half_life=hl, lam=lam)
        held[mode] = r
        d = r[0] - prod["test"][0]
        print(f"{f'{mode} ({hl}d, λ {lam:g})':<44}{r[0].mean():>9.5f}{d.mean() * 1e4:>+10.1f}{_se(d) * 1e4:>7.1f}"
              f"{d.mean() / _se(d) if _se(d) else 0:>6.1f}{(r[1] - prod['test'][1]).mean() * 1e4:>+16.1f}", flush=True)

    print("\nWhere teams finish (season model, 40:60 goals:SoT; 8,000 simulated seasons per checkpoint):")
    print(f"{'start':<44}{'fit RPS':>9}{'Δ ×1e-4':>9}{'HELD-OUT':>10}{'Δ ×1e-4':>9}{'±SE':>7}{'t':>6}")
    pf = bs.score_finish(fit, 0.4, 8000)["both"]; ph = bs.score_finish(test, 0.4, 8000)["both"]
    print(f"{'today (3-season ratings prior)':<44}{pf.mean():>9.5f}{'':>9}{ph.mean():>10.5f}")
    for mode, (hl, lam) in chosen.items():
        f = bs.score_finish(fit, 0.4, 8000, prior_mode=mode, half_life=hl, lam=lam)["both"]
        h = bs.score_finish(test, 0.4, 8000, prior_mode=mode, half_life=hl, lam=lam)["both"]
        d = h - ph
        print(f"{f'{mode} ({hl}d, λ {lam:g})':<44}{f.mean():>9.5f}{(f - pf).mean() * 1e4:>+9.1f}{h.mean():>10.5f}"
              f"{d.mean() * 1e4:>+9.1f}{_se(d) * 1e4:>7.1f}{d.mean() / _se(d) if _se(d) else 0:>6.1f}", flush=True)


if __name__ == "__main__":
    main()
