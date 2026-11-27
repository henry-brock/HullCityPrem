#!/usr/bin/env python3
"""
calibrate.py — temperature adjustments for the two Dixon-Coles models, on round
goals : SoT blends, as an alternative to fine-tuning the blend itself.

  Match model  (default 60:40 goals:SoT) — TEMPERATURE T on the score matrix:
      P'(i, j) ∝ P(i, j)^(1/T), renormalised. T > 1 softens every prediction,
      T < 1 sharpens it; which result is favoured never changes, and W/D/L and
      exact scores stay consistent with each other.
  Season model (default 40:60) — NOISE SCALE s on the simulated strengths:
      σ' = s · σ. A finishing distribution can't be temperature-scaled team by
      team (the 20 teams must still form one table), so widening or narrowing
      every side's simulated range together is the season-level equivalent.

Both are chosen on the FIT seasons (2008/09-2019/20) by narrowing a coarse grid
then a fine one, and scored once on the held-out TEST seasons (2020/21-2025/26)
against no adjustment (T = 1, s = 1) and against the sweep-tuned blends.

Usage:  python3 calibrate.py --model match
        python3 calibrate.py --model season --sims 8000
"""

import argparse
import math
import sys
import time

import numpy as np

import blend_sweep as bs
import method_compare as mc


# ── match model: fit each week once, keep each game's score matrix ─────────
def match_matrices(ctxs, w):
    """Per game: the untempered score matrix and the real score / result."""
    out = []
    for ctx in ctxs:
        for cut, played, games in ctx["weeks"]:
            f = bs._fit(ctx, played, cut, w)
            for m in games:
                ih, ia = f["ix"][m["home"]], f["ix"][m["away"]]
                lh = f["mu_h"] * f["atk"][ih] * f["dfn"][ia]
                la = f["mu_a"] * f["atk"][ia] * f["dfn"][ih]
                out.append((mc.score_matrix(lh, la, mc.RHO_FIXED, False),
                            min(m["hg"], mc.MAXG), min(m["ag"], mc.MAXG), mc.result(m)))
    return out


def score_temp(mats, T):
    rps, ll3, llx = [], [], []
    for M, hg, ag, o in mats:
        Q = M ** (1.0 / T); Q /= Q.sum()
        p = (np.tril(Q, -1).sum(), np.trace(Q), np.triu(Q, 1).sum())
        rps.append(mc.rps3(p, o))
        ll3.append(-math.log(max(p["HDA".index(o)], 1e-12)))
        llx.append(-math.log(max(Q[hg, ag], 1e-12)))
    return np.array(rps), np.array(ll3), np.array(llx)


# ── season model: re-simulate at each noise scale ──────────────────────────
def score_scale(ctxs, w, s, sims, seed=2026):
    """Finishing RPS per team-season (1 Nov and 1 Mar averaged) and the share
    of real finishes in the outer tenths, with σ scaled by s. Same random
    numbers for every s (common random numbers)."""
    nov, mar, pit = [], [], []
    for ctx in ctxs:
        teams = ctx["teams"]
        for k, cut, played, remaining in ctx["cps"]:
            f = bs._fit(ctx, played, cut, w)
            rng = np.random.default_rng([seed, ctx["i"], k])
            ba = np.array([f["atk"][f["ix"][t]] for t in teams])
            bd = np.array([f["dfn"][f["ix"][t]] for t in teams])
            extra = mc.DRIFT ** 2 * (len(remaining) / 10) / 3
            sa = s * np.sqrt((mc.DOUBT * np.array([f["se_a"][f["ix"][t]] for t in teams])) ** 2 + extra)
            sd = s * np.sqrt((mc.DOUBT * np.array([f["se_d"][f["ix"][t]] for t in teams])) ** 2 + extra)
            atk = ba * np.exp(rng.standard_normal((sims, len(teams))) * sa)
            dfn = bd * np.exp(rng.standard_normal((sims, len(teams))) * sd)
            mh, ma = f["mu_h"], f["mu_a"]
            pos = mc.simulate(teams, played, remaining, atk, dfn,
                              lambda ha, hd, aa, ad: (mh * ha * ad, ma * aa * hd), rng, False, 0.0)
            for j, t in enumerate(teams):
                a = ctx["actual"][t]; col = pos[:, j]
                (nov if k == 0 else mar).append(mc._pos_rps(np.bincount(col, minlength=21)[1:] / sims, a))
                u = (col < a).mean() + rng.random() * (col == a).mean()
                pit.append(u < 0.1 or u >= 0.9)
    nov, mar = np.array(nov), np.array(mar)
    return (nov + mar) / 2, nov.mean(), mar.mean(), 100 * np.mean(pit)


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0


def sweep(label, values, score, key):
    """Narrow on `key` (the per-unit metric array) over `values`; print a table."""
    res = {round(v, 4): score(v) for v in values}
    best = min(res, key=lambda v: key(res[v]).mean())
    return best, res


def run_match(fit, test, w, compare_w):
    t0 = time.time()
    print(f"\n######## MATCH MODEL: goals {w * 100:.0f}% / SoT {(1 - w) * 100:.0f}%, temperature T ########")
    mats = match_matrices(fit, w)
    print(f"{len(mats)} fit-season games scored; matrices built in {time.time() - t0:.0f}s")

    def table(name, vals, res, best):
        b = res[best][0]
        print(f"\n══ {name} ══\n{'T':>7}{'game RPS':>11}{'Δ vs best':>12}{'±SE':>10}{'WDL LL':>10}{'score LL':>10}")
        for v in vals:
            r = res[round(v, 4)]; d = r[0] - b
            mark = "  ← best" if round(v, 4) == best else ("  ≈" if abs(d.mean()) < 2 * _se(d) else "")
            print(f"{v:>7.3f}{r[0].mean():>11.5f}{d.mean():>+12.6f}{_se(d):>10.6f}{r[1].mean():>10.5f}{r[2].mean():>10.5f}{mark}")

    v1 = [round(x, 3) for x in np.arange(0.70, 1.301, 0.05)]
    b1, r1 = sweep("", v1, lambda T: score_temp(mats, T), lambda r: r[0])
    table("FIT coarse (0.05 steps)", v1, r1, b1)
    v2 = [round(x, 3) for x in np.arange(b1 - 0.05, b1 + 0.0501, 0.01)]
    b2, r2 = sweep("", v2, lambda T: score_temp(mats, T), lambda r: r[0])
    table("FIT fine (0.01 steps)", v2, r2, b2)
    print(f"\nChosen on fit seasons: T = {b2:.2f}  ({'softer' if b2 > 1 else 'sharper' if b2 < 1 else 'unchanged'})")

    # held-out
    print(f"\n══ HELD-OUT TEST ({len(test)} seasons, never used for choosing) ══")
    tm = match_matrices(test, w)
    rows = [(f"{w * 100:.0f}:{(1 - w) * 100:.0f}  T={b2:.2f} (chosen)", score_temp(tm, b2)),
            (f"{w * 100:.0f}:{(1 - w) * 100:.0f}  T=1.00", score_temp(tm, 1.0))]
    for cw in compare_w:
        rows.append((f"{cw * 100:.1f}:{(1 - cw) * 100:.1f}  T=1.00", score_temp(match_matrices(test, cw), 1.0)))
    base = rows[0][1][0]
    print(f"{'model':<26}{'game RPS':>10}{'Δ vs chosen':>13}{'±SE':>10}{'WDL LL':>10}{'score LL':>10}")
    for name, r in rows:
        d = r[0] - base
        print(f"{name:<26}{r[0].mean():>10.5f}{d.mean():>+13.6f}{_se(d):>10.6f}{r[1].mean():>10.5f}{r[2].mean():>10.5f}")
    print(f"  ({time.time() - t0:.0f}s total)")


def run_season(fit, test, w, compare_w, sims):
    t0 = time.time()
    print(f"\n######## SEASON MODEL: goals {w * 100:.0f}% / SoT {(1 - w) * 100:.0f}%, noise scale s ########")

    def table(name, vals, res, best):
        b = res[best][0]
        print(f"\n══ {name} ══\n{'s':>7}{'finish RPS':>12}{'Δ vs best':>12}{'±SE':>10}{'Nov RPS':>9}{'Mar RPS':>9}{'outer 10ths':>13}")
        for v in vals:
            r = res[round(v, 4)]; d = r[0] - b
            mark = "  ← best" if round(v, 4) == best else ("  ≈" if abs(d.mean()) < 2 * _se(d) else "")
            print(f"{v:>7.2f}{r[0].mean():>12.5f}{d.mean():>+12.6f}{_se(d):>10.6f}{r[1]:>9.5f}{r[2]:>9.5f}{r[3]:>12.1f}%{mark}", flush=True)

    v1 = [round(x, 2) for x in np.arange(0.50, 2.001, 0.10)]
    b1, r1 = sweep("", v1, lambda s: score_scale(fit, w, s, sims), lambda r: r[0])
    table("FIT coarse (0.1 steps)", v1, r1, b1)
    v2 = [round(x, 2) for x in np.arange(max(0.05, b1 - 0.10), b1 + 0.1001, 0.02)]
    b2, r2 = sweep("", v2, lambda s: score_scale(fit, w, s, sims), lambda r: r[0])
    table("FIT fine (0.02 steps)", v2, r2, b2)
    print(f"\nChosen on fit seasons: s = {b2:.2f}  ({'wider' if b2 > 1 else 'narrower' if b2 < 1 else 'unchanged'} ranges)")

    print(f"\n══ HELD-OUT TEST ({len(test)} seasons, never used for choosing) ══")
    rows = [(f"{w * 100:.0f}:{(1 - w) * 100:.0f}  s={b2:.2f} (chosen)", score_scale(test, w, b2, sims)),
            (f"{w * 100:.0f}:{(1 - w) * 100:.0f}  s=1.00", score_scale(test, w, 1.0, sims))]
    for cw in compare_w:
        rows.append((f"{cw * 100:.1f}:{(1 - cw) * 100:.1f}  s=1.00", score_scale(test, cw, 1.0, sims)))
    base = rows[0][1][0]
    print(f"{'model':<26}{'finish RPS':>11}{'Δ vs chosen':>13}{'±SE':>10}{'Nov RPS':>9}{'Mar RPS':>9}{'outer 10ths':>13}")
    for name, r in rows:
        d = r[0] - base
        print(f"{name:<26}{r[0].mean():>11.5f}{d.mean():>+13.6f}{_se(d):>10.6f}{r[1]:>9.5f}{r[2]:>9.5f}{r[3]:>12.1f}%")
    print("  honest ranges put 20% of real finishes in the outer tenths")
    print(f"  ({time.time() - t0:.0f}s total)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["match", "season"], required=True)
    ap.add_argument("--w", type=float, help="goals weight (default 0.60 match, 0.40 season)")
    ap.add_argument("--compare", default="", help="sweep-tuned blends to score on test at no adjustment")
    ap.add_argument("--sims", type=int, default=8000)
    ap.add_argument("--test-from", type=int, default=2020)
    args = ap.parse_args()
    ctxs = bs.build_contexts()
    fit = [c for c in ctxs if c["y"] < args.test_from]
    test = [c for c in ctxs if c["y"] >= args.test_from]
    print(f"Fit: {len(fit)} seasons, test: {len(test)} seasons", file=sys.stderr)
    cw = [float(x) for x in args.compare.split(",") if x]
    if args.model == "match":
        run_match(fit, test, args.w if args.w is not None else 0.60, cw)
    else:
        run_season(fit, test, args.w if args.w is not None else 0.40, cw, args.sims)


if __name__ == "__main__":
    main()
