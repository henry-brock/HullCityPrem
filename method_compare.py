#!/usr/bin/env python3
"""
method_compare.py — replay past Premier League seasons and score two ways of
forecasting them side by side, using the checks a published Dixon-Coles
methodology reports for itself: outer-tenths calibration of where teams
finish, ranked probability score (RPS), relegation reliability, and single
games against the bookmakers.

Models
  ours        The previous production model (index.html before the Dixon-Coles
              fit replaced it), mirrored exactly: a frozen pre-season prior
              blended with this season's goals (smoothstep up to a 65% cap by
              game 10, 80% for promoted sides), matchXG mismatch damping 0.80,
              2-2 / 0-1 boosts, flat correlated log-normal season noise scaled
              by how much of the season is left.
  dc          A Dixon-Coles joint fit: every team's attack and defence, a home
              and an away scoring rate and a low-score rho, fitted over this
              season and the 3 before, older games halving in weight every 120
              days, on a 40/60 blend of goals and shots-on-target-implied
              goals, shrunk toward a prior. Simulated seasons draw each team's
              strengths from the fit's own uncertainty (x0.6) and let them
              drift ~1% a week.

Hybrids: one DC piece grafted onto ours at a time, so each is judged alone
  ours+sot    in-season rates on the 40/60 goals / SoT blend
  ours+sigma  the DC fit's per-team uncertainty + weekly drift, replacing the
              flat sigma, season-left scaling and promoted multipliers
  ours+both   both of the above
  dc+damp     dc with ours' matchXG damping on top

The fit as it ships in index.html (dcFit), where the browser holds only this
season: the seasons before are summarised by the pre-season prior, carrying as
many pseudo-games as they would weigh under the half-life (hist_weight).
  dcp         that fit, week-by-week random-walk drift in the sims
  dcp+off     that fit, drift folded into one per-team offset   <- PRODUCTION
  dcp+boost   dcp+off plus the 2-2 / 0-1 scoreline boosts (retired)
  flat        every team at a neutral 1/1, rated from this season and the three before it
              (no hand-built prior)   <- PRODUCTION from dc5

Backtest caveats (both sides get identical treatment)
  * Production priors come from an Opta composite that only exists from
    2023/24. Here ours' prior is ratings.py's multi-season opponent-adjusted
    solve (production before the composite), over the 3 seasons before.
  * Newly promoted sides get one prior for both models: the average of how
    earlier promoted sides really did in their first PL season (walk-forward,
    so no leakage). Production scales each side's Championship numbers.
  * Season sims use independent Poisson goals for both (production's sampler
    does too); rho only enters single-game probabilities.
  * Final positions come from results: no deductions, tie-breaks approximated
    by points, goal difference, goals scored.

Usage
  python3 method_compare.py                       # all models, 2008/09-2025/26
  python3 method_compare.py --models ours,dc --sims 2000
  python3 method_compare.py --seasons 2223,2324,2425,2526
  python3 method_compare.py --lam 2,5,10 --models dc   # shrinkage sensitivity
"""

import argparse
import csv
import io
import math
import sys
import time
from datetime import datetime, timedelta

import numpy as np

from championship_scraper import _parse_date, fetch_csv
from ratings import solve as ratings_solve

# ── production constants (index.html) ────────────────────────────────────
LEAGUE_AVG = 1.40
HOME_ATK, AWAY_ATK = 1.11, 0.89
DC_RHO_OURS = -0.13
DAMP = 0.80
TWO_TWO, ZERO_ONE = 1.42, 1.18
SIGMA_FORM, SIGMA_IND = 0.13, 0.08
CAP, CAP_PROMOTED = 0.65, 0.80
PROMOTED_SIGMA = 1.27        # mean of production's Hull 1.45 / Ipswich 1.20 / Coventry 1.15
THIN_PRIOR_SIGMA = 1.15      # second-season sides
PRIOR_DECAY = 0.55           # ratings.py per-season weight

# ── DC settings (as published) ───────────────────────────────────────────
DC_SEASONS = 3               # this season + the 3 before
HALF_LIFE = 120              # days (the reference model's published setting)
APP_HALF_LIFE = 240          # the app's fit (dcp), tuned by param_sweep.py
APP_HIST_MULT = 0.75         # the app's prior / history weight multiplier
W_GOALS = 0.40               # 40% goals, 60% shots on target
DOUBT = 0.60                 # share of the fit's own uncertainty used
DRIFT = 0.01                 # per week, log scale

MAXG = 10
_K = np.arange(MAXG + 1)
_LGK = np.array([math.lgamma(k + 1) for k in _K])
REL_BINS = [(0, .05, "Under 5%"), (.05, .2, "5% to 20%"), (.2, .4, "20% to 40%"),
            (.4, .6, "40% to 60%"), (.6, .8, "60% to 80%"), (.8, .95, "80% to 95%"),
            (.95, 1.01, "95% and over")]
ALL_MODELS = ["ours", "ours+sot", "ours+sigma", "ours+both", "dc", "dc+damp",
              "dcp", "dcp+off", "dcp+boost", "flat"]


# ═════════════════════════════════════════════════════════════════════════
# DATA
# ═════════════════════════════════════════════════════════════════════════
def code_for(y):
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def start_year(code):
    y = int(code[:2])
    return 2000 + y if y < 90 else 1900 + y


def _odds(r):
    for p in ("B365", "PS", "Avg", "BbAv", "WH"):
        try:
            h, d, a = float(r[p + "H"]), float(r[p + "D"]), float(r[p + "A"])
        except (KeyError, ValueError, TypeError):
            continue
        if h > 1 and d > 1 and a > 1:
            s = 1 / h + 1 / d + 1 / a
            return (1 / h / s, 1 / d / s, 1 / a / s)
    return None


def _odds_close(r):
    """Closing H/D/A probabilities, margin removed — the sharpest line there is.
    Pinnacle's closing price first, then Bet365's, then the market average.
    Present in football-data only from 2012/13."""
    for p in ("PSC", "B365C", "AvgC"):
        try:
            h, d, a = float(r[p + "H"]), float(r[p + "D"]), float(r[p + "A"])
        except (KeyError, ValueError, TypeError):
            continue
        if h > 1 and d > 1 and a > 1:
            s = 1 / h + 1 / d + 1 / a
            return (1 / h / s, 1 / d / s, 1 / a / s)
    return None


def load_season(code, league="E0"):
    out = []
    for r in csv.DictReader(io.StringIO(fetch_csv(code, league))):
        h, a = (r.get("HomeTeam") or "").strip(), (r.get("AwayTeam") or "").strip()
        if not h or not a:
            continue
        try:
            m = {"home": h, "away": a, "date": _parse_date((r.get("Date") or "").strip()),
                 "hg": int(r["FTHG"]), "ag": int(r["FTAG"]),
                 "hst": int(r["HST"]), "ast": int(r["AST"])}
        except (KeyError, ValueError):
            continue
        if m["date"] == datetime.min:
            continue
        m["odds"], m["season"] = _odds(r), code
        m["close"] = _odds_close(r)
        for key, col in (("hs", "HS"), ("as", "AS"), ("hc", "HC"), ("ac", "AC"),     # total shots, corners
                         ("hf", "HF"), ("af", "AF"), ("hy", "HY"), ("ay", "AY")):     # fouls, yellow cards
            try:
                m[key] = float(r[col])
            except (KeyError, ValueError, TypeError):
                m[key] = 0.0
        out.append(m)
    out.sort(key=lambda m: m["date"])
    return out


def positions(games, teams):
    pts = dict.fromkeys(teams, 0); gd = dict.fromkeys(teams, 0); gf = dict.fromkeys(teams, 0)
    for m in games:
        h, a, hg, ag = m["home"], m["away"], m["hg"], m["ag"]
        gf[h] += hg; gf[a] += ag; gd[h] += hg - ag; gd[a] += ag - hg
        if hg > ag: pts[h] += 3
        elif ag > hg: pts[a] += 3
        else: pts[h] += 1; pts[a] += 1
    order = sorted(teams, key=lambda t: (-pts[t], -gd[t], -gf[t], t))
    return {t: i + 1 for i, t in enumerate(order)}


def teams_of(games):
    return sorted({m["home"] for m in games} | {m["away"] for m in games})


def promoted_prior(seasons, upto):
    """Mean first-season (attack, defence) multiple of the league average for
    promoted sides, from seasons strictly before index `upto`."""
    atk, dfn = [], []
    for i in range(1, upto):
        prev, cur = set(teams_of(seasons[i - 1])), seasons[i]
        avg = sum(m["hg"] + m["ag"] for m in cur) / (2 * len(cur))
        for t in set(teams_of(cur)) - prev:
            g = [m for m in cur if t in (m["home"], m["away"])]
            gf = sum(m["hg"] if m["home"] == t else m["ag"] for m in g)
            ga = sum(m["ag"] if m["home"] == t else m["hg"] for m in g)
            atk.append(gf / len(g) / avg); dfn.append(ga / len(g) / avg)
    return (float(np.mean(atk)), float(np.mean(dfn))) if atk else (0.8, 1.25)


# ═════════════════════════════════════════════════════════════════════════
# OURS (mirrors index.html getTeamRatings / matchXG / teamSigma)
# ═════════════════════════════════════════════════════════════════════════
def ours_prior(seasons, i, teams, promoted, pp, override=None):
    hist = []
    for k, s in enumerate(seasons[i - 3:i]):
        w = PRIOR_DECAY ** (2 - k)
        hist += [(m, w) for m in s]
    atk, dfn, _, _, _ = ratings_solve(hist)
    prior = {}
    for t in teams:
        if override and t in override:          # e.g. Championship-based priors
            prior[t] = [override[t][0], override[t][1]]
        elif t in promoted or t not in atk:
            prior[t] = [pp[0], pp[1]]
        else:
            prior[t] = [atk[t], dfn[t]]
    # production rescales the 20 so both average LEAGUE_AVG
    ma = np.mean([v[0] for v in prior.values()]); md = np.mean([v[1] for v in prior.values()])
    return {t: (v[0] / ma * LEAGUE_AVG, v[1] / md * LEAGUE_AVG) for t, v in prior.items()}


def sot_rate(games):
    g = sum(m["hg"] + m["ag"] for m in games); s = sum(m["hst"] + m["ast"] for m in games)
    return g / s if s else 0.3


def ours_ratings(prior, played, teams, promoted, sot_r=None):
    """(atk, def, results-weight) per team in goals/game."""
    by = {t: [] for t in teams}
    for m in played:
        by[m["home"]].append(m); by[m["away"]].append(m)
    out = {}
    for t in teams:
        g = by[t]; n = len(g); ba, bd = prior[t]
        if not n:
            out[t] = (ba, bd, 0.0); continue
        a = d = wt = 0.0
        for k, m in enumerate(g):
            home = m["home"] == t
            gf, ga = (m["hg"], m["ag"]) if home else (m["ag"], m["hg"])
            if sot_r:
                sf, sa = (m["hst"], m["ast"]) if home else (m["ast"], m["hst"])
                gf = W_GOALS * gf + (1 - W_GOALS) * sot_r * sf
                ga = W_GOALS * ga + (1 - W_GOALS) * sot_r * sa
            w = 1 + (k / (n - 1) if n > 1 else 0)
            a += gf * w; d += ga * w; wt += w
        cap = CAP_PROMOTED if t in promoted else CAP
        x = min(1.0, n / 10); bl = cap * x * x * (3 - 2 * x)
        out[t] = (ba * (1 - bl) + a / wt * bl, bd * (1 - bl) + d / wt * bl, bl)
    return out


def ours_xg(ha, hd, aa, ad, damp=DAMP):
    hm, am = LEAGUE_AVG * HOME_ATK, LEAGUE_AVG * AWAY_ATK
    hx = np.maximum(0.05, ha / LEAGUE_AVG * ad * HOME_ATK)
    ax = np.maximum(0.05, aa / LEAGUE_AVG * hd * AWAY_ATK)
    return hm * (hx / hm) ** damp, am * (ax / am) ** damp


# ═════════════════════════════════════════════════════════════════════════
# DIXON-COLES JOINT FIT
# ═════════════════════════════════════════════════════════════════════════
def dc_fit(hist, cutoff, prior_mult, lam, half_life=HALF_LIFE, w_goals=W_GOALS, iters=150, fit_rho=True):
    """Weighted multiplicative Poisson fit with a gamma-style shrinkage prior:
    each team carries `lam` pseudo-games against an average side in which it
    performs exactly at its prior. Returns ratings as multiples of average."""
    names = sorted({m["home"] for m in hist} | {m["away"] for m in hist} | set(prior_mult))
    ix = {t: k for k, t in enumerate(names)}; T = len(names)
    hi = np.array([ix[m["home"]] for m in hist]); ai = np.array([ix[m["away"]] for m in hist])
    days = np.array([(cutoff - m["date"]).days for m in hist], float)
    w = 0.5 ** (days / half_life)
    hg = np.array([m["hg"] for m in hist], float); ag = np.array([m["ag"] for m in hist], float)
    hst = np.array([m["hst"] for m in hist], float); ast = np.array([m["ast"] for m in hist], float)
    r = (w * (hg + ag)).sum() / max(1e-9, (w * (hst + ast)).sum())
    yh = w_goals * hg + (1 - w_goals) * r * hst
    ya = w_goals * ag + (1 - w_goals) * r * ast

    pa = np.ones(T); pd = np.ones(T)
    for t, (a, d) in prior_mult.items():
        pa[ix[t]], pd[ix[t]] = a, d
    atk, dfn = pa.copy(), pd.copy()
    mu_h = (w * yh).sum() / w.sum(); mu_a = (w * ya).sum() / w.sum()
    bc = lambda idx, v: np.bincount(idx, v, minlength=T)
    sy_a = bc(hi, w * yh) + bc(ai, w * ya)       # goals scored, fixed
    sy_d = bc(ai, w * yh) + bc(hi, w * ya)       # goals conceded, fixed
    for _ in range(iters):
        m0 = (mu_h + mu_a) / 2
        den_a = bc(hi, w * mu_h * dfn[ai]) + bc(ai, w * mu_a * dfn[hi]) + lam * m0
        atk = (sy_a + lam * m0 * pa) / den_a
        den_d = bc(ai, w * mu_h * atk[hi]) + bc(hi, w * mu_a * atk[ai]) + lam * m0
        dfn = (sy_d + lam * m0 * pd) / den_d
        mu_h = (w * yh).sum() / (w * atk[hi] * dfn[ai]).sum()
        mu_a = (w * ya).sum() / (w * atk[ai] * dfn[hi]).sum()
    se_a = 1 / np.sqrt(den_a * atk); se_d = 1 / np.sqrt(den_d * dfn)

    # low-score rho on real (integer) scores, given the fitted rates
    lh = mu_h * atk[hi] * dfn[ai]; la = mu_a * atk[ai] * dfn[hi]
    best, rho = -1e18, 0.0
    for c in (np.arange(-0.25, 0.1001, 0.01) if fit_rho else ()):
        tau = np.ones_like(lh)
        tau = np.where((hg == 0) & (ag == 0), 1 - lh * la * c, tau)
        tau = np.where((hg == 0) & (ag == 1), 1 + lh * c, tau)
        tau = np.where((hg == 1) & (ag == 0), 1 + la * c, tau)
        tau = np.where((hg == 1) & (ag == 1), 1 - c, tau)
        if (tau <= 0).any():
            continue
        ll = (w * np.log(tau)).sum()
        if ll > best:
            best, rho = ll, float(c)
    return {"ix": ix, "atk": atk, "dfn": dfn, "mu_h": mu_h, "mu_a": mu_a,
            "rho": rho if fit_rho else RHO_FIXED, "se_a": se_a, "se_d": se_d}


def hist_weight(cutoff, y, half_life=HALF_LIFE, games=38):
    """Effective games one team's previous 3 seasons would carry at `cutoff`
    under the half-life, with each season's 38 games spread evenly from mid
    August to late May. Mirrored by histWeight() in index.html."""
    tot = 0.0
    for k in (1, 2, 3):
        a, b = datetime(y - k, 8, 16), datetime(y - k + 1, 5, 20)
        for j in range(games):
            d = a + (b - a) * (j / (games - 1))
            tot += 0.5 ** ((cutoff - d).days / half_life)
    return tot


def metric_rates(games):
    """Goals per unit of each blend component over a set of games — the anchors the
    fit shrinks each component's rate toward: shots on target, off-target shots, corners."""
    g = sum(m["hg"] + m["ag"] for m in games)
    sot = sum(m["hst"] + m["ast"] for m in games)
    off = sum(max(m["hs"] - m["hst"], 0) + max(m["as"] - m["ast"], 0) for m in games)
    cor = sum(m["hc"] + m["ac"] for m in games)
    sh = sum(m["hs"] + m["as"] for m in games)
    fo = sum(m["hf"] + m["af"] for m in games)
    ca = sum(m["hy"] + m["ay"] for m in games)
    return {"sot": g / sot if sot else 0.3, "offt": g / off if off else 0.05, "corners": g / cor if cor else 0.1,
            "shots": g / sh if sh else 0.1, "foulswon": g / fo if fo else 0.1, "cards": g / ca if ca else 0.5}


def dcp_fit(played, cutoff, y, prior_mult, promoted, mu0, r0, lam=5.0, iters=150, w_goals=W_GOALS,
            w_goals_def=None, k_home=1.0, lam_ha=None, half_life=APP_HALF_LIFE, hist_mult=APP_HIST_MULT,
            blend=None, r0s=None):
    """The DC fit as the app runs it: THIS season's games only, with the
    seasons before summarised by the pre-season prior, which carries as many
    pseudo-games as those seasons would weigh (hist_weight). Each team is
    pulled toward  (lam·1 + lam_h·prior) / (lam + lam_h);  promoted sides get
    lam toward their promoted prior and no history. Home/away rates and the
    goals-per-SoT rate are shrunk to last season's the same way. Mirrored
    by dcFit() in index.html.

    Home-advantage options (defaults reproduce the app exactly):
      k_home  multiplies the pseudo-matches anchoring the league home/away
              rates to mu0: 0 = this season's rates alone, large = fixed at mu0.
      lam_ha  per-team home advantage: each side gets a home-scoring factor hA
              and a home-conceding factor hD, shrunk to 1 with lam_ha
              pseudo-games. None = one league-wide home advantage.
      half_life  days for a game's weight to halve (this season and history).
      hist_mult  multiplies the history pseudo-games (the prior's weight).
      blend   {component: weight} over goals, sot, offt (off-target shots),
              corners, shots (total), foulswon and cards, summing to 1: each game's rate = Σ weight · (goals, or the
              component × its goals-per-unit league rate, shrunk to r0s like the
              SoT rate is). None = the usual goals / shots-on-target blend."""
    teams = sorted(prior_mult)
    ix = {t: k for k, t in enumerate(teams)}; T = len(teams)
    lh_ = hist_weight(cutoff, y, half_life, games=2 * (T - 1)) * hist_mult   # games a side plays: 38 in a 20-team league, 46 in 24
    lam_h = np.array([0.0 if t in promoted else lh_ for t in teams])
    p_a = np.array([prior_mult[t][0] for t in teams]); p_d = np.array([prior_mult[t][1] for t in teams])
    tgt_a = np.where(lam_h > 0, (lam * 1 + lam_h * p_a) / (lam + lam_h), p_a)
    tgt_d = np.where(lam_h > 0, (lam * 1 + lam_h * p_d) / (lam + lam_h), p_d)
    L = lam + lam_h
    mu_h0, mu_a0 = mu0
    K = lh_ * (T / 2)                  # league-level pseudo-matches (T teams, 2 per match: 10 for 20 teams)
    if played:
        hi = np.array([ix[m["home"]] for m in played]); ai = np.array([ix[m["away"]] for m in played])
        w = 0.5 ** (np.array([(cutoff - m["date"]).days for m in played], float) / half_life)
        hg = np.array([m["hg"] for m in played], float); ag = np.array([m["ag"] for m in played], float)
        hst = np.array([m["hst"] for m in played], float); ast = np.array([m["ast"] for m in played], float)
    else:
        hi = ai = np.zeros(0, int); w = hg = ag = hst = ast = np.zeros(0)
    g0 = mu_h0 + mu_a0
    r = ((w * (hg + ag)).sum() + K * g0) / ((w * (hst + ast)).sum() + K * g0 / r0)
    # w_goals blends the rate that feeds ATTACK ratings; w_goals_def (default:
    # the same) the rate that feeds DEFENCE ratings. League rates use the mean.
    wd = w_goals if w_goals_def is None else w_goals_def
    yh = w_goals * hg + (1 - w_goals) * r * hst            # attack side
    ya = w_goals * ag + (1 - w_goals) * r * ast
    yhd = wd * hg + (1 - wd) * r * hst                     # defence side
    yad = wd * ag + (1 - wd) * r * ast
    if blend is not None:                                  # general blend overrides both sides
        hs_ = np.array([m["hs"] for m in played], float) if played else np.zeros(0)
        as_ = np.array([m["as"] for m in played], float) if played else np.zeros(0)
        hc_ = np.array([m["hc"] for m in played], float) if played else np.zeros(0)
        ac_ = np.array([m["ac"] for m in played], float) if played else np.zeros(0)
        arr = lambda k: np.array([m[k] for m in played], float) if played else np.zeros(0)
        hf_, af_, hy_, ay_ = arr("hf"), arr("af"), arr("hy"), arr("ay")
        # a side's "output" in each stat: what it produced (shots, corners) or won (the opponent's fouls / cards)
        comps = {"sot": (hst, ast), "offt": (np.maximum(hs_ - hst, 0), np.maximum(as_ - ast, 0)), "corners": (hc_, ac_),
                 "shots": (hs_, as_), "foulswon": (af_, hf_), "cards": (ay_, hy_)}
        yh = blend.get("goals", 0.0) * hg; ya = blend.get("goals", 0.0) * ag
        for k, (mh, ma_) in comps.items():
            wk = blend.get(k, 0.0)
            if wk:
                rk = ((w * (hg + ag)).sum() + K * g0) / ((w * (mh + ma_)).sum() + K * g0 / r0s[k])
                yh = yh + wk * rk * mh; ya = ya + wk * rk * ma_
        yhd, yad = yh, ya
    bc = lambda idx, v: np.bincount(idx, v, minlength=T)
    sy_a = bc(hi, w * yh) + bc(ai, w * ya); sy_d = bc(ai, w * yhd) + bc(hi, w * yad)
    y_home_att, y_away_def = yh, yad                       # per-team home factors
    yh, ya = (yh + yhd) / 2, (ya + yad) / 2
    Kh = K * k_home
    hA, hD = np.ones(T), np.ones(T)
    atk, dfn, mu_h, mu_a = tgt_a.copy(), tgt_d.copy(), mu_h0, mu_a0
    for _ in range(iters):
        m0 = (mu_h + mu_a) / 2
        eA, eD = hA[hi], hD[hi]
        den_a = bc(hi, w * mu_h * dfn[ai] * eA) + bc(ai, w * mu_a * dfn[hi] * eD) + L * m0
        atk = (sy_a + L * m0 * tgt_a) / den_a
        den_d = bc(ai, w * mu_h * atk[hi] * eA) + bc(hi, w * mu_a * atk[ai] * eD) + L * m0
        dfn = (sy_d + L * m0 * tgt_d) / den_d
        if lam_ha:
            hA = (bc(hi, w * y_home_att) + lam_ha * m0) / (bc(hi, w * mu_h * atk[hi] * dfn[ai]) + lam_ha * m0)
            hD = (bc(hi, w * y_away_def) + lam_ha * m0) / (bc(hi, w * mu_a * atk[ai] * dfn[hi]) + lam_ha * m0)
            eA, eD = hA[hi], hD[hi]
        mu_h = ((w * yh).sum() + Kh * mu_h0) / ((w * atk[hi] * dfn[ai] * eA).sum() + Kh) if (w.sum() or Kh) else mu_h0
        mu_a = ((w * ya).sum() + Kh * mu_a0) / ((w * atk[ai] * dfn[hi] * eD).sum() + Kh) if (w.sum() or Kh) else mu_a0
    return {"ix": ix, "atk": atk, "dfn": dfn, "mu_h": mu_h, "mu_a": mu_a, "rho": RHO_FIXED,
            "hA": hA, "hD": hD,
            "se_a": 1 / np.sqrt(den_a * atk), "se_d": 1 / np.sqrt(den_d * dfn)}


RHO_FIXED = -0.05   # the published long-run fit; ours came out -0.055 over 18 seasons
# dcp goals weights: single games use W_MATCH, season sims W_SEASON (the app's
# two models). Both default to W_GOALS; set with --w-match / --w-season.
W_MATCH = W_SEASON = W_GOALS


FLAT_LAMBDA = 2.5     # the app's neutral-start shrinkage (pseudo-games toward exactly 1.0 / 1.0)


def flat_fit(seasons, i, cutoff, teams, w_goals, half_life=APP_HALF_LIFE, lam=FLAT_LAMBDA):
    """The app's current rating fit: every team starts at a neutral 1/1 and is rated from
    real results alone — this season's games before `cutoff` and the three seasons
    before it, each weighted by age. No hand-built prior of any kind. Mirrors
    dcFitFlat() in index.html."""
    return dc_fit(dc_window(seasons, i, cutoff), cutoff, {t: (1.0, 1.0) for t in teams}, lam,
                  half_life=half_life, w_goals=w_goals, fit_rho=False)


def dc_window(seasons, i, cutoff):
    hist = []
    for s in seasons[max(0, i - DC_SEASONS):i + 1]:
        hist += [m for m in s if m["date"] < cutoff]
    return hist


def dc_priors(teams, promoted, pp):
    return {t: (pp if t in promoted else (1.0, 1.0)) for t in teams}


# ═════════════════════════════════════════════════════════════════════════
# SINGLE-GAME PROBABILITIES
# ═════════════════════════════════════════════════════════════════════════
def _pmf(lam):
    return np.exp(-lam + _K * math.log(max(lam, 1e-9)) - _LGK)


SCORE_LL = {}   # model -> list of exact-score log-losses (single games)


def outcome_probs(lh, la, rho, boosts, tag=None, score=None):
    M = score_matrix(lh, la, rho, boosts)
    if tag is not None:
        SCORE_LL.setdefault(tag, []).append(-math.log(max(M[min(score[0], MAXG), min(score[1], MAXG)], 1e-12)))
    hw = np.tril(M, -1).sum(); dr = np.trace(M)
    return hw, dr, 1 - hw - dr


def score_matrix(lh, la, rho, boosts):
    M = np.outer(_pmf(lh), _pmf(la))
    if rho:
        M[0, 0] *= max(0.0, 1 - lh * la * rho); M[0, 1] *= max(0.0, 1 + lh * rho)
        M[1, 0] *= max(0.0, 1 + la * rho);      M[1, 1] *= max(0.0, 1 - rho)
    if boosts:
        M[2, 2] *= TWO_TWO; M[0, 1] *= ZERO_ONE
    return M / M.sum()


def rps3(p, out):
    o = {"H": (1, 0, 0), "D": (0, 1, 0), "A": (0, 0, 1)}[out]
    c1 = p[0] - o[0]; c2 = p[0] + p[1] - o[0] - o[1]
    return (c1 * c1 + c2 * c2) / 2


def result(m):
    return "H" if m["hg"] > m["ag"] else "A" if m["ag"] > m["hg"] else "D"


# ═════════════════════════════════════════════════════════════════════════
# SEASON SIMULATION (vectorised over sims)
# ═════════════════════════════════════════════════════════════════════════
def simulate(teams, played, remaining, atk, dfn, xg, rng, boosts, drift=0.0, home_adj=None):
    """atk/dfn: [S, T] strengths. xg(ha, hd, aa, ad) -> (lh, la). Returns
    finishing positions [S, T], 1 = top."""
    S, T = atk.shape; ix = {t: k for k, t in enumerate(teams)}
    pts = np.zeros((S, T)); gd = np.zeros((S, T)); gf = np.zeros((S, T))
    for m in played:
        h, a, hg, ag = ix[m["home"]], ix[m["away"]], m["hg"], m["ag"]
        gf[:, h] += hg; gf[:, a] += ag; gd[:, h] += hg - ag; gd[:, a] += ag - hg
        if hg > ag: pts[:, h] += 3
        elif ag > hg: pts[:, a] += 3
        else: pts[:, h] += 1; pts[:, a] += 1
    if drift and remaining:
        d0 = remaining[0]["date"]
        wk = [(m["date"] - d0).days // 7 for m in remaining]
        W = max(wk) + 1
        cum_a = np.cumsum(rng.normal(0, drift, (S, W, T)), axis=1)
        cum_d = np.cumsum(rng.normal(0, drift, (S, W, T)), axis=1)
    for n, m in enumerate(remaining):
        h, a = ix[m["home"]], ix[m["away"]]
        ha, hd, aa, ad = atk[:, h], dfn[:, h], atk[:, a], dfn[:, a]
        if drift:
            k = wk[n]
            ha = ha * np.exp(cum_a[:, k, h]); hd = hd * np.exp(cum_d[:, k, h])
            aa = aa * np.exp(cum_a[:, k, a]); ad = ad * np.exp(cum_d[:, k, a])
        lh, la = xg(ha, hd, aa, ad)
        if home_adj is not None:                 # per-team home factors (hA, hD)
            lh = lh * home_adj[0][h]; la = la * home_adj[1][h]
        hg = rng.poisson(lh); ag = rng.poisson(la)
        if boosts:   # production's exact mixture (sampleScoreFast)
            e = np.exp(-lh - la)
            w22 = (TWO_TWO - 1) * e * lh * lh * la * la / 4
            w01 = (ZERO_ONE - 1) * e * la
            u = rng.random(S) * (1 + w22 + w01)
            is22 = u < w22; is01 = (~is22) & (u < w22 + w01)
            hg = np.where(is22, 2, np.where(is01, 0, hg))
            ag = np.where(is22, 2, np.where(is01, 1, ag))
        gf[:, h] += hg; gf[:, a] += ag; gd[:, h] += hg - ag; gd[:, a] += ag - hg
        hw = hg > ag; aw = ag > hg; dr = ~(hw | aw)
        pts[:, h] += 3 * hw + dr; pts[:, a] += 3 * aw + dr
    key = pts * 1e6 + (gd + 500) * 1e3 + gf + rng.random((S, T)) * 0.5
    order = np.argsort(-key, axis=1)
    pos = np.empty_like(order)
    pos[np.arange(S)[:, None], order] = np.arange(1, T + 1)
    return pos


def strengths_ours(teams, rat, promoted, second, frac_left, S, rng):
    sig_scale = 0.85 + 0.45 * frac_left
    ba = np.array([rat[t][0] for t in teams]); bd = np.array([rat[t][1] for t in teams])
    # production fades the multiplier by the prior's remaining share (1 - weight)
    mult = np.array([1 + ((PROMOTED_SIGMA if t in promoted else THIN_PRIOR_SIGMA if t in second
                           else 1.0) - 1) * (1 - rat[t][2]) for t in teams])
    sf = SIGMA_FORM * mult * sig_scale; si = SIGMA_IND * mult * sig_scale
    T = len(teams)
    form = np.exp(rng.standard_normal((S, T)) * sf)
    atk = ba * form * np.exp(rng.standard_normal((S, T)) * si)
    dfn = bd / form * np.exp(rng.standard_normal((S, T)) * si)
    return atk, dfn


def strengths_fit(base_a, base_d, se_a, se_d, S, rng):
    T = len(base_a)
    atk = base_a * np.exp(rng.standard_normal((S, T)) * DOUBT * se_a)
    dfn = base_d * np.exp(rng.standard_normal((S, T)) * DOUBT * se_d)
    return atk, dfn


# ═════════════════════════════════════════════════════════════════════════
# REPLAY
# ═════════════════════════════════════════════════════════════════════════
def checkpoint(season_games, cutoff):
    played = [m for m in season_games if m["date"] < cutoff]
    remaining = [m for m in season_games if m["date"] >= cutoff]
    return played, remaining


def run(seasons, test_idx, models, sims, lam, seed, single_games=True):
    res = {cp: {m: {"pit": [], "rps": [], "rel": [], "top5": []} for m in models + ["even", "table"]}
           for cp in ("nov", "mar")}
    games_rps = {m: [] for m in models + ["book", "even", "season", "odds"]}
    rhos = []

    for i in test_idx:
        S_games = seasons[i]; code = S_games[0]["season"]; y = start_year(code)
        teams = teams_of(S_games)
        prev = set(teams_of(seasons[i - 1])); prev2 = set(teams_of(seasons[i - 2]))
        promoted = set(teams) - prev
        second = (set(teams) & prev) - prev2
        pp = promoted_prior(seasons, i)
        prior = ours_prior(seasons, i, teams, promoted, pp)
        dcp = dc_priors(teams, promoted, pp)
        sot_prev = sot_rate(seasons[i - 1])
        prior_mult = {t: (v[0] / LEAGUE_AVG, v[1] / LEAGUE_AVG) for t, v in prior.items()}
        last = seasons[i - 1]
        mu0 = (np.mean([m["hg"] for m in last]), np.mean([m["ag"] for m in last]))
        dcp_ctx = (prior_mult, promoted, mu0, sot_prev, y)
        actual = positions(S_games, teams)
        t0 = time.time()

        for cp, cutoff in (("nov", datetime(y, 11, 1)), ("mar", datetime(y + 1, 3, 1))):
            played, remaining = checkpoint(S_games, cutoff)
            frac_left = len(remaining) / len(S_games)
            need_dc = any(m.startswith("dc") or m in ("ours+sigma", "ours+both") for m in models)
            fit = dc_fit(dc_window(seasons, i, cutoff), cutoff, dcp, lam) if need_dc else None
            if fit: rhos.append(fit["rho"])

            for name in models:
                rng = np.random.default_rng([seed, i, 0 if cp == "nov" else 1, ALL_MODELS.index(name)])
                if name.startswith("ours"):
                    use_sot = name in ("ours+sot", "ours+both")
                    rat = ours_ratings(prior, played, teams, promoted, sot_prev if use_sot else None)
                    if name in ("ours+sigma", "ours+both"):
                        ba = np.array([rat[t][0] for t in teams]); bd = np.array([rat[t][1] for t in teams])
                        sa = np.array([fit["se_a"][fit["ix"][t]] for t in teams])
                        sd = np.array([fit["se_d"][fit["ix"][t]] for t in teams])
                        atk, dfn = strengths_fit(ba, bd, sa, sd, sims, rng); drift = DRIFT
                    else:
                        atk, dfn = strengths_ours(teams, rat, promoted, second, frac_left, sims, rng)
                        drift = 0.0
                    pos = simulate(teams, played, remaining, atk, dfn, ours_xg, rng, True, drift)
                elif name.startswith("dcp") or name == "flat":
                    f = (flat_fit(seasons, i, cutoff, teams, W_SEASON) if name == "flat"
                         else dcp_fit(played, cutoff, y, prior_mult, promoted, mu0, sot_prev, lam,
                                      w_goals=W_SEASON))
                    ba = np.array([f["atk"][f["ix"][t]] for t in teams])
                    bd = np.array([f["dfn"][f["ix"][t]] for t in teams])
                    sa = DOUBT * np.array([f["se_a"][f["ix"][t]] for t in teams])
                    sd = DOUBT * np.array([f["se_d"][f["ix"][t]] for t in teams])
                    if name == "dcp":           # week-by-week random walk
                        drift = DRIFT
                    else:                       # drift folded into one per-team offset
                        extra = DRIFT ** 2 * (len(remaining) / 10) / 3
                        sa = np.sqrt(sa ** 2 + extra); sd = np.sqrt(sd ** 2 + extra); drift = 0.0
                    atk = ba * np.exp(rng.standard_normal((sims, len(teams))) * sa)
                    dfn = bd * np.exp(rng.standard_normal((sims, len(teams))) * sd)
                    mh, ma = f["mu_h"], f["mu_a"]
                    xg = lambda ha, hd, aa, ad: (mh * ha * ad, ma * aa * hd)
                    pos = simulate(teams, played, remaining, atk, dfn, xg, rng,
                                   name == "dcp+boost", drift)
                else:
                    ba = np.array([fit["atk"][fit["ix"][t]] for t in teams])
                    bd = np.array([fit["dfn"][fit["ix"][t]] for t in teams])
                    sa = np.array([fit["se_a"][fit["ix"][t]] for t in teams])
                    sd = np.array([fit["se_d"][fit["ix"][t]] for t in teams])
                    atk, dfn = strengths_fit(ba, bd, sa, sd, sims, rng)
                    mh, ma = fit["mu_h"], fit["mu_a"]
                    if name == "dc+damp":
                        xg = lambda ha, hd, aa, ad: (mh * (ha * ad) ** DAMP, ma * (aa * hd) ** DAMP)
                    else:
                        xg = lambda ha, hd, aa, ad: (mh * ha * ad, ma * aa * hd)
                    pos = simulate(teams, played, remaining, atk, dfn, xg, rng, False, DRIFT)
                _score(res[cp][name], pos, teams, actual, rng)

            # baselines: an even guess, and the table as it stood
            now = positions(played, teams)
            for t in teams:
                a = actual[t]
                res[cp]["even"]["rps"].append(_pos_rps(np.full(20, 1 / 20), a))
                onehot = np.zeros(20); onehot[now[t] - 1] = 1
                res[cp]["table"]["rps"].append(_pos_rps(onehot, a))

        if single_games:
            _single_games(seasons, i, S_games, teams, promoted, prior, dcp, sot_prev,
                          models, lam, games_rps, dcp_ctx)
        print(f"  {code[:2]}/{code[2:]}  done in {time.time() - t0:5.1f}s", file=sys.stderr)
    return res, games_rps, rhos


def _pos_rps(dist, actual):
    F = np.cumsum(dist); O = (np.arange(1, 21) >= actual).astype(float)
    return float(((F - O) ** 2)[:-1].sum() / 19)


def _score(bucket, pos, teams, actual, rng):
    S = pos.shape[0]
    for k, t in enumerate(teams):
        a = actual[t]; col = pos[:, k]
        below = (col < a).mean(); eq = (col == a).mean()
        bucket["pit"].append(below + rng.random() * eq)
        dist = np.bincount(col, minlength=21)[1:] / S
        bucket["rps"].append(_pos_rps(dist, a))
        bucket["rel"].append(((col >= 18).mean(), a >= 18))
        bucket["top5"].append(((col <= 5).mean(), a <= 5))


def _single_games(seasons, i, S_games, teams, promoted, prior, dcp, sot_prev, models, lam, out,
                  dcp_ctx):
    y = start_year(S_games[0]["season"])
    tests = [m for m in S_games if m["date"] >= datetime(y, 11, 1)]
    weeks = {}
    for m in tests:
        weeks.setdefault((m["date"] - timedelta(days=m["date"].weekday())).date(), []).append(m)
    for wk, games in sorted(weeks.items()):
        cutoff = datetime(wk.year, wk.month, wk.day)
        played = [m for m in S_games if m["date"] < cutoff]
        rat = ours_ratings(prior, played, teams, promoted)
        rat_s = ours_ratings(prior, played, teams, promoted, sot_prev)
        fit = dc_fit(dc_window(seasons, i, cutoff), cutoff, dcp, lam) \
            if any(m in ("dc", "dc+damp") for m in models) else None
        pm, prom, mu0, r0, y = dcp_ctx
        fitp = dcp_fit(played, cutoff, y, pm, prom, mu0, r0, lam, w_goals=W_MATCH) \
            if any(m.startswith("dcp") for m in models) else None
        fitf = flat_fit(seasons, i, cutoff, teams, W_MATCH) if "flat" in models else None
        for m in games:
            o = result(m); h, a = m["home"], m["away"]
            if m["odds"]:
                out["book"].append(rps3(m["odds"], o))
            out["even"].append(rps3((1 / 3, 1 / 3, 1 / 3), o))
            out["season"].append(i)
            out["odds"].append(1 if m["odds"] else 0)   # which games the bookmaker scores cover
            for name in models:
                if name.startswith("ours"):
                    r = rat_s if name in ("ours+sot", "ours+both") else rat
                    lh, la = ours_xg(r[h][0], r[h][1], r[a][0], r[a][1])
                    p = outcome_probs(float(lh), float(la), DC_RHO_OURS, True, name, (m["hg"], m["ag"]))
                elif name == "flat":
                    ih, ia = fitf["ix"][h], fitf["ix"][a]
                    lh = fitf["mu_h"] * fitf["atk"][ih] * fitf["dfn"][ia]
                    la = fitf["mu_a"] * fitf["atk"][ia] * fitf["dfn"][ih]
                    p = outcome_probs(lh, la, RHO_FIXED, False, name, (m["hg"], m["ag"]))
                elif name.startswith("dcp"):
                    ih, ia = fitp["ix"][h], fitp["ix"][a]
                    lh = fitp["mu_h"] * fitp["atk"][ih] * fitp["dfn"][ia]
                    la = fitp["mu_a"] * fitp["atk"][ia] * fitp["dfn"][ih]
                    p = outcome_probs(lh, la, RHO_FIXED, name == "dcp+boost", name, (m["hg"], m["ag"]))
                else:
                    ih, ia = fit["ix"][h], fit["ix"][a]
                    lh = fit["mu_h"] * fit["atk"][ih] * fit["dfn"][ia]
                    la = fit["mu_a"] * fit["atk"][ia] * fit["dfn"][ih]
                    if name == "dc+damp":
                        lh = fit["mu_h"] * (lh / fit["mu_h"]) ** DAMP
                        la = fit["mu_a"] * (la / fit["mu_a"]) ** DAMP
                    p = outcome_probs(lh, la, fit["rho"], False)
                out[name].append(rps3(p, o))


# ═════════════════════════════════════════════════════════════════════════
# REPORT
# ═════════════════════════════════════════════════════════════════════════
def _per_season(games_rps, name):
    tags = np.array(games_rps["season"]); v = np.array(games_rps[name])
    return np.array([v[tags == s].mean() for s in sorted(set(tags))])


def _paired(d, w=10):
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return f"{d.mean():>+{w}.4f}{d.mean() / se if se else 0:>6.1f}{(d < 0).sum():>5}/{len(d):<2}"


def report(res, games_rps, models, rhos, n_seasons):
    for cp, label in (("nov", "From 1 November"), ("mar", "From 1 March")):
        print(f"\n══ {label} — {n_seasons} seasons ══")
        print(f"{'model':<12}{'outer 10ths':>12}{'top':>7}{'bottom':>8}{'finish RPS':>12}")
        for name in models:
            b = res[cp][name]; u = np.array(b["pit"])
            top = (u < 0.1).mean(); bot = (u >= 0.9).mean()
            print(f"{name:<12}{(top + bot) * 100:>11.1f}%{top * 100:>6.1f}%{bot * 100:>7.1f}%"
                  f"{np.mean(b['rps']):>12.4f}")
        print(f"{'even guess':<12}{'':>12}{'':>7}{'':>8}{np.mean(res[cp]['even']['rps']):>12.4f}")
        print(f"{'table now':<12}{'':>12}{'':>7}{'':>8}{np.mean(res[cp]['table']['rps']):>12.4f}")
        print("  honest forecast: 20% in the outer tenths, 10% each end")

        print(f"\n  Relegation reliability ({label}) — said / happened (teams)")
        print(f"  {'chance given':<14}" + "".join(f"{n:>20}" for n in models))
        for lo, hi, lab in REL_BINS:
            row = f"  {lab:<14}"
            for name in models:
                pts = [(p, h) for p, h in res[cp][name]["rel"] if lo <= p < hi]
                row += (f"{np.mean([p for p, _ in pts]) * 100:>6.0f}/{np.mean([h for _, h in pts]) * 100:>3.0f}%"
                        f" ({len(pts):>4})" if pts else f"{'—':>20}")
            print(row)

    if "ours" in models and len(models) > 1:
        print(f"\n══ Paired against ours, blocked by season (Δ<0 = better than ours) ══")
        print(f"{'model':<12}{'Nov ΔRPS':>10}{'t':>6}{'better':>8}"
              f"{'Mar ΔRPS':>11}{'t':>6}{'better':>8}{'games ΔRPS':>12}{'t':>6}{'better':>8}")
        base_g = _per_season(games_rps, "ours")
        for name in models:
            if name == "ours":
                continue
            row = f"{name:<12}"
            for cp in ("nov", "mar"):
                a = np.array(res[cp][name]["rps"]).reshape(n_seasons, -1).mean(1)
                b = np.array(res[cp]["ours"]["rps"]).reshape(n_seasons, -1).mean(1)
                row += _paired(a - b)
            if games_rps["season"]:
                row += _paired(_per_season(games_rps, name) - base_g, w=12)
            print(row)
        print("  t = mean season difference / its standard error; |t| > 2 is worth trusting")

    if games_rps["even"]:
        print(f"\n══ Single games from 1 November (refit weekly) ══")
        print(f"{'model':<12}{'RPS':>9}{'games':>8}")
        for name in models + ["book", "even"]:
            v = games_rps[name]
            if v:
                print(f"{name:<12}{np.mean(v):>9.4f}{len(v):>8}")
        print("  bookmakers: B365 (or best available) odds, margin removed")
        if SCORE_LL:
            print(f"\n  Exact-score log-loss (lower is better)")
            for name, v in SCORE_LL.items():
                print(f"  {name:<12}{np.mean(v):>9.4f}{len(v):>8}")
            SCORE_LL.clear()
    if rhos:
        print(f"\nDC fitted rho: mean {np.mean(rhos):+.3f}  range {min(rhos):+.2f}..{max(rhos):+.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default="", help="test seasons, e.g. 2324,2425 (default 0809-2526)")
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--lam", default="5", help="DC shrinkage pseudo-games; comma list to sweep")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--no-games", action="store_true", help="skip single-game RPS")
    ap.add_argument("--w-match", type=float, default=W_GOALS, help="dcp goals weight, single games")
    ap.add_argument("--w-season", type=float, default=W_GOALS, help="dcp goals weight, season sims")
    args = ap.parse_args()
    global W_MATCH, W_SEASON
    W_MATCH, W_SEASON = args.w_match, args.w_season

    tests = args.seasons.split(",") if args.seasons else [code_for(y) for y in range(2008, 2026)]
    first = min(start_year(c) for c in tests) - DC_SEASONS
    codes = [code_for(y) for y in range(first, 2026)]
    print(f"Loading {len(codes)} seasons ({codes[0]}–{codes[-1]})…", file=sys.stderr)
    seasons = [load_season(c) for c in codes]
    idx = [codes.index(c) for c in tests]
    models = [m for m in args.models.split(",") if m]

    for lam in [float(x) for x in args.lam.split(",")]:
        print(f"\n################ DC shrinkage lam={lam:g} pseudo-games, {args.sims} sims ################")
        res, games, rhos = run(seasons, idx, models, args.sims, lam, args.seed, not args.no_games)
        report(res, games, models, rhos, len(idx))


if __name__ == "__main__":
    main()
