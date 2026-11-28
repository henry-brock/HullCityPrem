#!/usr/bin/env python3
"""
market_blend.py — does the model know anything the bookmakers don't?

If a blend of the model and the market beats the market alone, the model holds
information the market has not priced in. If it does not, no improvement to the
model alone is likely to beat the market either. This is the cleanest test of
"can we beat the bookmakers" there is, and it needs no new data.

For every single game from 1 November (the model refitted as each week starts,
exactly as in the replay), it combines the model's win/draw/loss probabilities p
with the bookmakers' b (margin removed) by a geometric pool:

        q  ∝  p^a · b^(1−a)

and scores q by the ranked probability score. The weight a (0 = the market
alone, 1 = the model alone) is chosen on the FIT seasons (2008/09–2019/20) and
scored ONCE on the held-out seasons (2020/21–2025/26).

Two markets are tried: the pre-match line (what the replay has used) and the
CLOSING line (Pinnacle's, 2012/13 onwards), which is the sharpest benchmark.

Usage:  python3 market_blend.py
"""

import math

import numpy as np

import blend_sweep as bs
import method_compare as mc

HELD_FROM = 2020
MODEL_W = 0.60                         # the match model's goals : shots-on-target blend


def collect(ctxs, w=MODEL_W):
    rows = []
    for ctx in ctxs:
        for cut, played, games in ctx["weeks"]:
            f = bs._fit(ctx, played, cut, w)
            for m in games:
                ih, ia = f["ix"][m["home"]], f["ix"][m["away"]]
                lh = f["mu_h"] * f["atk"][ih] * f["dfn"][ia] * f["hA"][ih]
                la = f["mu_a"] * f["atk"][ia] * f["dfn"][ih] * f["hD"][ih]
                M = mc.score_matrix(lh, la, mc.RHO_FIXED, False)
                p = (np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum())
                rows.append((ctx["y"], ctx["i"], p, "HDA".index(mc.result(m)), m["odds"], m["close"]))
    return rows


def rps(P, y):
    """Ranked probability score of each row of P (n, 3) against outcomes y."""
    O = np.eye(3)[y]
    c = np.cumsum(P, axis=1) - np.cumsum(O, axis=1)
    return (c[:, 0] ** 2 + c[:, 1] ** 2) / 2


def pool(P, B, a):
    Q = np.exp(a * np.log(np.clip(P, 1e-9, 1)) + (1 - a) * np.log(np.clip(B, 1e-9, 1)))
    return Q / Q.sum(axis=1, keepdims=True)


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 and d.any() else 0.0


def study(rows, market_idx, label):
    sel = [r for r in rows if r[market_idx] is not None]
    y = np.array([r[0] for r in sel]); season = np.array([r[1] for r in sel])
    P = np.array([r[2] for r in sel]); out = np.array([r[3] for r in sel])
    B = np.array([r[market_idx] for r in sel])
    fit, held = y < HELD_FROM, y >= HELD_FROM
    print(f"\n######## {label}: {fit.sum()} fit games, {held.sum()} held-out games ########")
    grid = [round(a, 2) for a in np.arange(0, 1.0001, 0.05)]
    fit_scores = {a: rps(pool(P[fit], B[fit], a), out[fit]).mean() for a in grid}
    best = min(fit_scores, key=fit_scores.get)
    print(f"{'weight on model a':>18}{'fit RPS':>10}")
    for a in grid[::2]:
        print(f"{a:>18.2f}{fit_scores[a]:>10.5f}" + ("   ← best on fit" if a == best else ""))
    print(f"chosen on the fit seasons: a = {best:.2f}")

    print(f"\n── HELD-OUT ({held.sum()} games, never used for choosing) ──")
    market = rps(B[held], out[held]); model = rps(P[held], out[held])
    blend = rps(pool(P[held], B[held], best), out[held])
    print(f"{'':<26}{'RPS':>9}{'Δ vs market':>14}{'±SE':>9}")
    for name, v in (("market alone", market), ("model alone", model), (f"blend (a = {best:.2f})", blend)):
        d = v - market
        print(f"{name:<26}{v.mean():>9.5f}{d.mean():>+14.6f}{_se(d):>9.6f}")
    d = blend - market
    t = d.mean() / _se(d) if _se(d) else 0.0
    seasons = sorted(set(season[held]))
    per = [(blend[season[held] == s] - market[season[held] == s]).mean() for s in seasons]
    print(f"blend − market: {d.mean():+.6f} ± {_se(d):.6f}  (t = {t:.1f}); "
          f"better in {sum(1 for v in per if v < 0)}/{len(per)} held-out seasons "
          f"({', '.join(f'{v * 1e4:+.1f}' for v in per)} ×1e-4)")
    # how much does the model add on the fit seasons, where a was chosen?
    d_fit = rps(pool(P[fit], B[fit], best), out[fit]) - rps(B[fit], out[fit])
    print(f"(on the fit seasons themselves: blend − market {d_fit.mean():+.6f} ± {_se(d_fit):.6f})")
    return best, d.mean(), _se(d)


def main():
    ctxs = bs.build_contexts()
    print(f"{sum(len(g) for c in ctxs for _, _, g in c['weeks'])} single games across {len(ctxs)} seasons")
    rows = collect(ctxs)
    study(rows, 4, "PRE-MATCH odds")
    study(rows, 5, "CLOSING odds (Pinnacle first; 2012/13 onwards)")


if __name__ == "__main__":
    main()
