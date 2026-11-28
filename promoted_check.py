#!/usr/bin/env python3
"""
promoted_check.py — does a neutral 1/1 start under-rate how weak newly promoted sides are?

The replay's overall finishing score ties between a neutral start and one that gives
promoted sides a shared (weaker-than-average) prior. But a tie across all 20 teams can
hide a bias for the 3 promoted sides, and they are the sides where a neutral start throws
away real information. This looks at promoted sides only, from 1 November (about 11
games in, like the live season): the average relegation chance each variant gave them
against how often they really went down, and the relegation log-loss. All 18 seasons
2008/09–2025/26, the fit seasons and the held-out ones separately.

Usage:  python3 promoted_check.py
"""
import math
import numpy as np
import blend_sweep as bs

HELD_FROM = 2020
FLAT = dict(half_life=240, lam=2.5)
VARIANTS = [("prior-based (the model before)", dict()),
            ("neutral 1/1, promoted too  (now)", dict(prior_mode="hist_flat", **FLAT)),
            ("neutral 1/1, promoted on shared prior", dict(prior_mode="hist_flat_promoted", **FLAT))]


def logloss(p, y):
    p = np.clip(p, 0.01, 0.99)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def main():
    ctxs = bs.build_contexts("E0")
    rows = {}
    for name, kw in VARIANTS:
        rows[name] = bs.score_finish(ctxs, 0.4, 8000, **kw)["rel"]
        print(f"scored {name}", flush=True)
    for label, sel in (("ALL 18 seasons", lambda y: True), ("fit seasons (before 2020)", lambda y: y < HELD_FROM),
                       ("HELD-OUT (2020 onwards)", lambda y: y >= HELD_FROM)):
        print(f"\n══ {label}: newly promoted sides, from 1 November ══")
        print(f"{'variant':<42}{'sides':>6}{'predicted':>11}{'actual':>8}{'gap':>7}{'relegation log-loss':>21}   | all other sides: predicted / actual")
        for name, _ in VARIANTS:
            r = [x for x in rows[name] if x[1] == 0 and sel(x[0])]
            pro = [x for x in r if x[2]]; oth = [x for x in r if not x[2]]
            pp = np.array([x[3] for x in pro]); ya = np.array([float(x[4]) for x in pro])
            po = np.array([x[3] for x in oth]); yo = np.array([float(x[4]) for x in oth])
            print(f"{name:<42}{len(pro):>6}{pp.mean():>10.1%}{ya.mean():>8.1%}{pp.mean() - ya.mean():>+7.1%}{logloss(pp, ya):>21.4f}   | {po.mean():.1%} / {yo.mean():.1%}")
    # Hull-like case: promoted sides that were already doing well after ~11 games
    print("\nWhat did the promoted sides that were doing 'well' early actually do?  (promoted, from 1 Nov; split by the neutral start's own rating)")
    nm = VARIANTS[1][0]; pm = VARIANTS[2][0]; pr = VARIANTS[0][0]
    paired = []
    for a, b, c in zip(rows[nm], rows[pm], rows[pr]):
        if a[1] == 0 and a[2]:
            paired.append((a[3], b[3], c[3], float(a[4]), a[0]))
    paired.sort()
    half = len(paired) // 2
    for lab, grp in (("neutral start gave the LOWER relegation chance", paired[:half]), ("neutral start gave the HIGHER relegation chance", paired[half:])):
        g = np.array(grp)
        print(f"  {lab}: {len(g)} sides — neutral {g[:, 0].mean():.1%}, shared prior {g[:, 1].mean():.1%}, prior-based {g[:, 2].mean():.1%}; actually relegated {g[:, 3].mean():.1%}")


if __name__ == "__main__":
    main()
