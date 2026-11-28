#!/usr/bin/env python3
"""
blend_sweep.py — find the best goals : shots-on-target blend for the live
Dixon-Coles fit (dcFit in index.html / dcp_fit in method_compare.py).

Replays every PL season 2008/09-2025/26 exactly as method_compare.py does and
scores each goals weight w (rate = w·goals + (1-w)·SoT-implied goals):

  * single games from 1 November, refitted weekly: RPS, W/D/L log-loss and
    exact-score log-loss. Deterministic — no simulation noise — so even tiny
    differences between weights are real effects of the weight.
  * where teams finished, from 1 Nov and 1 Mar (coarse stages only): RPS over
    simulated seasons, with the SAME random numbers for every weight so the
    comparison isn't swamped by Monte Carlo noise.

Stages narrow in on the single-game RPS optimum:
  1. 0.20 → 0.80 in 0.05 steps
  2. ±0.05 around the stage-1 best in 0.01 steps
  3. ±0.01 around the stage-2 best in 0.001 steps

Every weight is also compared with the best one, paired game by game: the
standard error of that difference is the noise floor. Weights within ~2 SE of
the best are statistically indistinguishable from it.

The weight is chosen on a FIT population of seasons (default 2008/09-2019/20)
and then scored once on a held-out TEST population (2020/21-2025/26) it never
saw, so the reported score isn't flattered by the search itself.

Usage:  python3 blend_sweep.py --target games            # best single-game predictor
        python3 blend_sweep.py --target finish --lo 0   # best final-position predictor
"""

import argparse
import math
import sys
import time
from datetime import datetime, timedelta

import numpy as np

import champ_prior
import method_compare as mc


def build_contexts(league="E0"):
    """Replay contexts for one English division (E0 PL, E1 Championship, E2 League One,
    E3 League Two). Seasons cut short by COVID are kept as history but not scored."""
    codes = [mc.code_for(y) for y in range(2005, 2026)]
    print(f"Loading {len(codes)} {league} seasons…", file=sys.stderr)
    seasons = [mc.load_season(c, league) for c in codes]
    ctxs = []
    for i in range(3, len(seasons)):
        S = seasons[i]
        if len(S) < 0.95 * 2 * len(mc.teams_of(S)) * (len(mc.teams_of(S)) - 1) / 2:
            continue                                  # a season cut short: history only
        S = seasons[i]; y = mc.start_year(S[0]["season"]); teams = mc.teams_of(S)
        prev = set(mc.teams_of(seasons[i - 1]))
        promoted = set(teams) - prev
        pp = mc.promoted_prior(seasons, i)
        prior = mc.ours_prior(seasons, i, teams, promoted, pp)
        # The app's promoted-side method, rebuilt walk-forward (champ_prior.py),
        # dropped in where the shared prior goes and rescaled with the rest.
        champ = {}
        for half in ("2nd", "full") if league == "E0" else ():
            cp = champ_prior.promoted_priors(y, promoted, half)
            ov = {t: (a / mc.LEAGUE_AVG, d / mc.LEAGUE_AVG) for t, (a, d) in cp.items()}
            pr = mc.ours_prior(seasons, i, teams, promoted, pp, override=ov)
            champ[half] = {t: (v[0] / mc.LEAGUE_AVG, v[1] / mc.LEAGUE_AVG) for t, v in pr.items()}
        last = seasons[i - 1]
        ctx = {
            "i": i, "y": y, "teams": teams, "promoted": promoted,
            "prior_mult": {t: (v[0] / mc.LEAGUE_AVG, v[1] / mc.LEAGUE_AVG) for t, v in prior.items()},
            "mu0": (np.mean([m["hg"] for m in last]), np.mean([m["ag"] for m in last])),
            # home / away rates averaged over the last 3 seasons (an anchor option)
            "mu0_3": (np.mean([m["hg"] for s3 in seasons[i - 3:i] for m in s3]),
                      np.mean([m["ag"] for s3 in seasons[i - 3:i] for m in s3])),
            "r0": mc.sot_rate(last), "r0s": mc.metric_rates(last), "actual": mc.positions(S, teams), "weeks": [], "cps": [],
            "seasons": seasons, "pp": pp, "prior_champ2": champ.get("2nd"), "prior_champfull": champ.get("full"), "league": league,
        }
        weeks = {}
        for m in S:
            if m["date"] >= datetime(y, 11, 1):
                weeks.setdefault((m["date"] - timedelta(days=m["date"].weekday())).date(), []).append(m)
        for wk, games in sorted(weeks.items()):
            cut = datetime(wk.year, wk.month, wk.day)
            ctx["weeks"].append((cut, [m for m in S if m["date"] < cut], games))
        for k, cut in enumerate((datetime(y, 11, 1), datetime(y + 1, 3, 1))):
            ctx["cps"].append((k, cut, *mc.checkpoint(S, cut)))
        ctxs.append(ctx)
    return ctxs


def _fit(ctx, played, cut, w, wd=None, k_home=1.0, lam_ha=None, anchor="last",
         half_life=mc.APP_HALF_LIFE, lam=5.0, hist_mult=mc.APP_HIST_MULT, prior_mode="team", blend=None, **_):
    mu0 = ctx["mu0"] if anchor == "last" else ctx["mu0_3"]
    # Where each side starts: "team" = its own pre-season prior (production);
    # "flat" = every side at average; "flat_promoted" = established sides at
    # average, promoted sides at one shared historical promoted-side prior.
    if prior_mode == "flat":
        pm = {t: (1.0, 1.0) for t in ctx["prior_mult"]}
    elif prior_mode == "champ2":
        pm = ctx["prior_champ2"]
    elif prior_mode == "champfull":
        pm = ctx["prior_champfull"]
    elif prior_mode == "flat_promoted":
        pm = {t: (ctx["pp"] if t in ctx["promoted"] else (1.0, 1.0)) for t in ctx["prior_mult"]}
    elif prior_mode in ("hist_flat", "hist_flat_promoted"):
        # Every side starts at a neutral 1/1 and is rated from the REAL results of this
        # season and the three before it (decayed by age) — no hand-built prior at all.
        # hist_flat_promoted gives promoted sides one shared prior instead of 1/1.
        pm = {t: (ctx["pp"] if prior_mode == "hist_flat_promoted" and t in ctx["promoted"] else (1.0, 1.0))
              for t in ctx["prior_mult"]}
        f = mc.dc_fit(mc.dc_window(ctx["seasons"], ctx["i"], cut), cut, pm, lam,
                      half_life=half_life, w_goals=w, fit_rho=False)
        n = len(f["atk"]); f["hA"] = np.ones(n); f["hD"] = np.ones(n)
        return f
    else:
        pm = ctx["prior_mult"]
    return mc.dcp_fit(played, cut, ctx["y"], pm, ctx["promoted"],
                      mu0, ctx["r0"], lam, w_goals=w, w_goals_def=wd,
                      k_home=k_home, lam_ha=lam_ha, half_life=half_life, hist_mult=hist_mult,
                      blend=blend, r0s=ctx.get("r0s"))


def score_games(ctxs, w, wd=None, **hk):
    """Per-game arrays (RPS, W/D/L log-loss, exact-score log-loss) + season tags."""
    rps, ll3, llx, tag = [], [], [], []
    for ctx in ctxs:
        for cut, played, games in ctx["weeks"]:
            f = _fit(ctx, played, cut, w, wd, **hk)
            for m in games:
                ih, ia = f["ix"][m["home"]], f["ix"][m["away"]]
                lh = f["mu_h"] * f["atk"][ih] * f["dfn"][ia] * f["hA"][ih]
                la = f["mu_a"] * f["atk"][ia] * f["dfn"][ih] * f["hD"][ih]
                M = mc.score_matrix(lh, la, hk.get("rho", mc.RHO_FIXED), False)
                p = (np.tril(M, -1).sum(), np.trace(M), np.triu(M, 1).sum())
                o = mc.result(m)
                rps.append(mc.rps3(p, o))
                ll3.append(-math.log(max(p["HDA".index(o)], 1e-12)))
                llx.append(-math.log(max(M[min(m["hg"], mc.MAXG), min(m["ag"], mc.MAXG)], 1e-12)))
                tag.append(ctx["i"])
    return np.array(rps), np.array(ll3), np.array(llx), np.array(tag)


def score_finish(ctxs, w, sims, seed=2026, wd=None, **hk):
    """Mean finishing-position RPS from 1 Nov and from 1 Mar, plus the share of
    real finishes in the outer tenths (honest = 20%). Common random numbers:
    each checkpoint's generator is seeded the same for every weight."""
    out = {0: [], 1: []}; pit = {0: [], 1: []}; rel = []
    for ctx in ctxs:
        teams = ctx["teams"]
        for k, cut, played, remaining in ctx["cps"]:
            f = _fit(ctx, played, cut, w, wd, **hk)
            rng = np.random.default_rng([seed, ctx["i"], k])
            ba = np.array([f["atk"][f["ix"][t]] for t in teams])
            bd = np.array([f["dfn"][f["ix"][t]] for t in teams])
            drift, doubt = hk.get("drift", mc.DRIFT), hk.get("doubt", mc.DOUBT)
            extra = drift ** 2 * (len(remaining) / 10) / 3
            sa = np.sqrt((doubt * np.array([f["se_a"][f["ix"][t]] for t in teams])) ** 2 + extra)
            sd = np.sqrt((doubt * np.array([f["se_d"][f["ix"][t]] for t in teams])) ** 2 + extra)
            atk = ba * np.exp(rng.standard_normal((sims, len(teams))) * sa)
            dfn = bd * np.exp(rng.standard_normal((sims, len(teams))) * sd)
            mh, ma = f["mu_h"], f["mu_a"]
            pos = mc.simulate(teams, played, remaining, atk, dfn,
                              lambda ha, hd, aa, ad: (mh * ha * ad, ma * aa * hd), rng, False, 0.0,
                              home_adj=(np.array([f["hA"][f["ix"][t]] for t in teams]),
                                        np.array([f["hD"][f["ix"][t]] for t in teams])))
            for j, t in enumerate(teams):
                a = ctx["actual"][t]; col = pos[:, j]
                out[k].append(mc._pos_rps(np.bincount(col, minlength=21)[1:] / sims, a))
                u = (col < a).mean() + rng.random() * (col == a).mean()
                pit[k].append(u < 0.1 or u >= 0.9)
                # (season, checkpoint 0=1 Nov / 1=1 Mar, promoted?, P(relegated), was relegated)
                rel.append((ctx["y"], k, t in ctx["promoted"], float((col >= 18).mean()), bool(a >= 18)))
    nov, mar = np.array(out[0]), np.array(out[1])
    return {"nov": nov, "mar": mar, "both": (nov + mar) / 2,
            "out_nov": 100 * np.mean(pit[0]), "out_mar": 100 * np.mean(pit[1]), "rel": rel}


def _metric(c, target):
    return c["games"][0] if target == "games" else c["finish"]["both"]


def stage(name, weights, ctxs, sims, cache, target):
    """Score every weight, pick the best on `target` ('games' = single-game RPS,
    'finish' = finishing-position RPS, 1 Nov and 1 Mar averaged)."""
    print(f"\n══ {name}: goals weight {weights[0]:.3f} → {weights[-1]:.3f}, "
          f"{len(weights)} values, target = {target} ══", flush=True)
    t0 = time.time()
    for w in weights:
        c = cache.setdefault(round(w, 4), {})
        if target == "games" and "games" not in c:
            c["games"] = score_games(ctxs, w)
        if target == "finish" and "finish" not in c:
            c["finish"] = score_finish(ctxs, w, sims)
    best = min(weights, key=lambda w: _metric(cache[round(w, 4)], target).mean())
    b = _metric(cache[round(best, 4)], target)
    if target == "games":
        print(f"{'goals:SoT':>10}{'game RPS':>11}{'Δ vs best':>12}{'±SE':>10}{'WDL LL':>9}{'score LL':>10}")
    else:
        print(f"{'goals:SoT':>10}{'finish RPS':>11}{'Δ vs best':>12}{'±SE':>10}"
              f"{'Nov RPS':>9}{'Mar RPS':>9}{'out10 N':>9}{'out10 M':>9}")
    for w in weights:
        c = cache[round(w, 4)]; m = _metric(c, target); d = m - b
        se = d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0
        mark = "  ← best" if w == best else ("  ≈" if se and abs(d.mean()) < 2 * se else "")
        row = f"{w * 100:>5.1f}:{(1 - w) * 100:<4.1f}{m.mean():>11.5f}{d.mean():>+12.6f}{se:>10.6f}"
        if target == "games":
            row += f"{c['games'][1].mean():>9.5f}{c['games'][2].mean():>10.5f}"
        else:
            f = c["finish"]
            row += f"{f['nov'].mean():>9.5f}{f['mar'].mean():>9.5f}{f['out_nov']:>8.1f}%{f['out_mar']:>8.1f}%"
        print(row + mark, flush=True)
    print(f"  ({time.time() - t0:.0f}s)  ≈ = within 2 standard errors of the best (indistinguishable)")
    return best


def held_out(test_ctxs, weights, chosen, sims, target):
    """Score each weight ONCE on the test seasons, none of which played any
    part in choosing it. Paired against the fit-chosen weight."""
    yrs = f"{test_ctxs[0]['y']}/{(test_ctxs[0]['y'] + 1) % 100:02d}–{test_ctxs[-1]['y']}/{(test_ctxs[-1]['y'] + 1) % 100:02d}"
    print(f"\n══ HELD-OUT TEST: {len(test_ctxs)} seasons {yrs}, never used for choosing ══", flush=True)
    cache = {}
    for w in weights:
        c = cache.setdefault(round(w, 4), {})
        if target == "games":
            c["games"] = score_games(test_ctxs, w)
        else:
            c["finish"] = score_finish(test_ctxs, w, sims)
    base = _metric(cache[round(chosen, 4)], target)
    label = "game RPS" if target == "games" else "finish RPS"
    print(f"{'goals:SoT':>10}{label:>11}{'Δ vs chosen':>13}{'±SE':>10}  ")
    for w in weights:
        m = _metric(cache[round(w, 4)], target); d = m - base
        se = d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0
        tag = "  ← chosen on fit seasons" if w == chosen else ""
        print(f"{w * 100:>5.1f}:{(1 - w) * 100:<4.1f}{m.mean():>11.5f}{d.mean():>+13.6f}{se:>10.6f}{tag}")
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--target", choices=["games", "finish"], default="games",
                    help="games = best single-game predictor, finish = best final-position predictor")
    ap.add_argument("--lo", type=float, default=0.20, help="lowest goals weight in stage 1")
    ap.add_argument("--hi", type=float, default=0.80, help="highest goals weight in stage 1")
    ap.add_argument("--test-from", type=int, default=2020,
                    help="first season (start year) of the held-out test population; "
                         "the weight is chosen only on seasons before it. 0 = no split")
    ap.add_argument("--compare", default="0.40,0.561,0.234",
                    help="other weights to score on the test seasons alongside the chosen one")
    args = ap.parse_args()
    ctxs = build_contexts()
    T = args.target
    fit = [c for c in ctxs if not args.test_from or c["y"] < args.test_from]
    test = [c for c in ctxs if args.test_from and c["y"] >= args.test_from]
    print(f"Fit population: {len(fit)} seasons ({fit[0]['y']}–{fit[-1]['y'] + 1}); "
          f"test population: {len(test)} seasons", file=sys.stderr)
    cache = {}

    w1 = [round(x, 3) for x in np.arange(args.lo, args.hi + 1e-9, 0.05)]
    b1 = stage("FIT Stage 1 (5% steps)", w1, fit, args.sims, cache, T)
    lo, hi = max(0.0, b1 - 0.05), min(1.0, b1 + 0.05)
    b2 = stage("FIT Stage 2 (1% steps)", [round(x, 3) for x in np.arange(lo, hi + 1e-9, 0.01)],
               fit, args.sims, cache, T)
    lo, hi = max(0.0, b2 - 0.01), min(1.0, b2 + 0.01)
    stage("FIT Stage 3 (0.1% steps)", [round(x, 4) for x in np.arange(lo, hi + 1e-9, 0.001)],
          fit, args.sims, cache, T)

    best = min(cache, key=lambda w: _metric(cache[w], T).mean())
    bm = _metric(cache[best], T)
    flat = []
    for w in sorted(cache):
        d = _metric(cache[w], T) - bm
        se = d.std(ddof=1) / math.sqrt(len(d)) if d.any() else 0.0
        if not d.any() or abs(d.mean()) < 2 * se:
            flat.append(w)
    label = "single-game RPS" if T == "games" else "finishing-position RPS"
    print(f"\nChosen on the fit seasons ({label}): goals {best * 100:.1f}% / SoT {(1 - best) * 100:.1f}%")
    print(f"Indistinguishable from it on the fit seasons: goals {min(flat) * 100:.1f}% – {max(flat) * 100:.1f}%")

    if test:
        others = [float(x) for x in args.compare.split(",") if x and round(float(x), 4) != round(best, 4)]
        held_out(test, [best] + others, best, args.sims, T)


if __name__ == "__main__":
    main()
