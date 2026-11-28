#!/usr/bin/env python3
"""
prior_sweep.py — should every side start the season from the same point?

The fit pulls each side toward a target with pseudo-games. Production uses each
side's own pre-season prior (the app: an Opta composite for established sides,
Championship scaling for promoted ones). A biased prior biases the rating
until enough games wash it out, so the alternatives start sides together:

  team           established sides: own prior; promoted sides: ONE shared
                 prior, the historical average of promoted sides' first seasons
  champ2         promoted sides: their own Championship 2nd-half xG ratings
                 scaled to the PL (the app's promoted_analyzer.py method,
                 rebuilt walk-forward in champ_prior.py)
  champfull      the same from the full Championship season
  flat / flat_promoted (rejected 2026-11-28: every side at average discards
                 all history — t = 8.1 single games, 5.2 final positions)

(In the replay "team" priors for established sides come from ratings.py's
multi-season solve — the app's Opta composite only exists from 2023/24.)

Scored on the FIT seasons (2008/09–2019/20) for both models; the best is
scored ONCE on the held-out TEST seasons (2020/21–2025/26) against production.

Usage:  python3 prior_sweep.py --model match
        python3 prior_sweep.py --model season --sims 8000
"""
import argparse, math, sys, time
import blend_sweep as bs

MODES = ["team", "champ2", "champfull"]
BLEND = {"match": 0.60, "season": 0.40}


def score(ctxs, model, mode, sims):
    if model == "match":
        r = bs.score_games(ctxs, BLEND["match"], prior_mode=mode)
        return r[0], r[2]
    f = bs.score_finish(ctxs, BLEND["season"], sims, prior_mode=mode)
    return f["both"], (f["nov"].mean(), f["mar"].mean(), f["out_nov"], f["out_mar"])


def _se(d):
    return d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0


def table(title, res, M):
    base = res["team"][0]
    print(f"\n══ {title} ══")
    print(f"{'start':<15}{'score':>10}{'Δ ×1e4':>9}{'±SE':>7}{'t':>6}   "
          + ("exact-score LL" if M == "match" else "Nov RPS  Mar RPS  outer10 N/M"))
    for mode in res:
        sc, extra = res[mode]; d = sc - base; se = _se(d)
        ex = (f"{extra.mean():.5f}" if M == "match"
              else f"{extra[0]:.5f}  {extra[1]:.5f}  {extra[2]:.1f}% / {extra[3]:.1f}%")
        print(f"{mode:<15}{sc.mean():>10.5f}{d.mean() * 1e4:>+9.2f}{se * 1e4:>7.2f}"
              f"{(d.mean() / se if se else 0):>6.1f}   {ex}" + ("  ← production" if mode == "team" else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["match", "season"], required=True)
    ap.add_argument("--sims", type=int, default=8000)
    args = ap.parse_args()
    M = args.model
    ctxs = bs.build_contexts()
    fit = [c for c in ctxs if c["y"] < 2020]; test = [c for c in ctxs if c["y"] >= 2020]
    t0 = time.time()
    res = {m: score(fit, M, m, args.sims) for m in MODES}
    table(f"{M.upper()} MODEL — FIT seasons ({len(fit)})", res, M)
    best = min(res, key=lambda m: res[m][0].mean())
    print(f"\nBest on fit: {best}")
    test_res = {"team": score(test, M, "team", args.sims)}
    if best != "team":
        test_res[best] = score(test, M, best, args.sims)
    table(f"HELD-OUT TEST ({len(test)} seasons, never used for choosing)", test_res, M)
    print(f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
