#!/usr/bin/env python3
"""
goal_dist.py — does a better goals distribution help single-game forecasts?

The fit gives each game two scoring rates (λ_home, λ_away). Today they feed
independent Poissons with a Dixon-Coles low-score correction. Alternatives:

  poisson   independent Poisson goals + Dixon-Coles ρ            (production)
  nbinom    negative binomial goals (variance λ + k·λ²: scores more spread out
            than Poisson allows) + ρ
  bivpois   bivariate Poisson: both sides share a common Poisson(c) component,
            which correlates their goals (more draws, more big games) + ρ

Each family's parameters are chosen on the FIT seasons (2008/09–2019/20) by
ranked probability score, then scored ONCE on the held-out seasons
(2020/21–2025/26). The rates are fitted once per game; only the distribution
built from them changes, so a sweep costs seconds.

Usage:  python3 goal_dist.py
"""

import math

import numpy as np

import blend_sweep as bs
import method_compare as mc

K = mc.MAXG + 1                          # goals 0..10
HELD_FROM = 2020
_LG = np.array([math.lgamma(i + 1) for i in range(K)])


def collect(ctxs, w=0.60):
    cols = {"y": [], "lh": [], "la": [], "hg": [], "ag": [], "o": []}
    for ctx in ctxs:
        for cut, played, games in ctx["weeks"]:
            f = bs._fit(ctx, played, cut, w)
            for m in games:
                ih, ia = f["ix"][m["home"]], f["ix"][m["away"]]
                cols["lh"].append(f["mu_h"] * f["atk"][ih] * f["dfn"][ia] * f["hA"][ih])
                cols["la"].append(f["mu_a"] * f["atk"][ia] * f["dfn"][ih] * f["hD"][ih])
                cols["y"].append(ctx["y"]); cols["hg"].append(min(m["hg"], K - 1))
                cols["ag"].append(min(m["ag"], K - 1)); cols["o"].append("HDA".index(mc.result(m)))
    return {k: np.array(v) for k, v in cols.items()}


def pois(lam):                           # (n, K)
    lam = np.maximum(lam, 1e-6)[:, None]
    return np.exp(-lam + np.arange(K) * np.log(lam) - _LG)


def nbinom(lam, k):                      # mean lam, variance lam + k lam^2
    if k < 1e-9:
        return pois(lam)
    r = 1.0 / k
    lam = np.maximum(lam, 1e-6)[:, None]; n = np.arange(K)
    lg = np.array([math.lgamma(r + i) for i in range(K)]) - math.lgamma(r) - _LG
    return np.exp(lg + r * np.log(r / (r + lam)) + n * np.log(lam / (r + lam)))


def joint(family, lh, la, p1, p2):
    """(n, K, K) probabilities of each scoreline before the low-score correction."""
    if family == "poisson":
        return pois(lh)[:, :, None] * pois(la)[:, None, :]
    if family == "nbinom":
        return nbinom(lh, p1)[:, :, None] * nbinom(la, p1)[:, None, :]
    if family == "bivpois":                       # shared component c keeps each mean fixed
        c = np.minimum(p1, 0.9 * np.minimum(lh, la))
        A, B, C = pois(lh - c), pois(la - c), pois(c)
        J = np.zeros((len(lh), K, K))
        for k in range(K):
            a = np.zeros_like(A); b = np.zeros_like(B)
            a[:, k:] = A[:, :K - k]; b[:, k:] = B[:, :K - k]
            J += C[:, k][:, None, None] * a[:, :, None] * b[:, None, :]
        return J
    raise ValueError(family)


def probabilities(d, family, p1, rho):
    lh, la = d["lh"], d["la"]
    J = joint(family, lh, la, p1, None)
    if rho:
        t = np.ones_like(J[:, :2, :2])
        t[:, 0, 0] = np.maximum(0, 1 - lh * la * rho); t[:, 0, 1] = np.maximum(0, 1 + lh * rho)
        t[:, 1, 0] = np.maximum(0, 1 + la * rho);      t[:, 1, 1] = 1 - rho
        J[:, :2, :2] *= t
    J /= J.sum(axis=(1, 2), keepdims=True)
    i, j = np.tril_indices(K, -1), np.triu_indices(K, 1)
    P = np.stack([J[:, i[0], i[1]].sum(1), np.einsum("nii->n", J), J[:, j[0], j[1]].sum(1)], axis=1)
    ll = -np.log(np.maximum(J[np.arange(len(lh)), d["hg"], d["ag"]], 1e-12))
    return P, ll


def rps(P, o):
    c = np.cumsum(P, axis=1) - np.cumsum(np.eye(3)[o], axis=1)
    return (c[:, 0] ** 2 + c[:, 1] ** 2) / 2


def score(d, mask, family, p1, rho):
    sub = {k: v[mask] for k, v in d.items()}
    P, ll = probabilities(sub, family, p1, rho)
    return rps(P, sub["o"]), ll


def _se(x):
    return x.std(ddof=1) / math.sqrt(len(x)) if x.any() else 0.0


def main():
    d = collect(bs.build_contexts())
    fit, held = d["y"] < HELD_FROM, d["y"] >= HELD_FROM
    print(f"{fit.sum()} fit games, {held.sum()} held-out games")
    base_fit, base_ll_fit = score(d, fit, "poisson", 0.0, mc.RHO_FIXED)
    families = {
        "poisson": [(0.0, rho) for rho in (-0.15, -0.10, -0.05, -0.025, 0.0)],
        "nbinom":  [(k, rho) for k in (0.0, 0.02, 0.05, 0.10, 0.15, 0.25) for rho in (-0.10, -0.05, 0.0)],
        "bivpois": [(c, rho) for c in (0.0, 0.02, 0.05, 0.08, 0.12, 0.18) for rho in (-0.10, -0.05, 0.0)],
    }
    chosen = {}
    for fam, grid in families.items():
        print(f"\n══ {fam}: FIT seasons (Δ vs production, ×1e4, negative = better) ══")
        print(f"{'param':>8}{'rho':>7}{'RPS':>10}{'Δ ×1e4':>9}{'±SE':>7}{'exact-score LL':>16}")
        res = {}
        for p1, rho in grid:
            r, ll = score(d, fit, fam, p1, rho)
            res[(p1, rho)] = (r, ll)
            dd = r - base_fit
            print(f"{p1:>8.3f}{rho:>7.3f}{r.mean():>10.5f}{dd.mean() * 1e4:>+9.2f}{_se(dd) * 1e4:>7.2f}{ll.mean():>16.5f}")
        chosen[fam] = min(res, key=lambda k: res[k][0].mean())
        print(f"   best on fit: param {chosen[fam][0]}, rho {chosen[fam][1]}")

    print(f"\n══ HELD-OUT ({held.sum()} games, never used for choosing) ══")
    pr, pll = score(d, held, "poisson", 0.0, mc.RHO_FIXED)
    print(f"{'family (chosen on fit)':<34}{'RPS':>10}{'Δ vs production':>17}{'±SE':>9}{'exact-score LL':>16}")
    print(f"{'poisson, rho -0.05 (production)':<34}{pr.mean():>10.5f}{'':>17}{'':>9}{pll.mean():>16.5f}")
    for fam, (p1, rho) in chosen.items():
        if fam == "poisson" and (p1, rho) == (0.0, mc.RHO_FIXED):
            continue
        r, ll = score(d, held, fam, p1, rho)
        dd = r - pr
        print(f"{f'{fam} p={p1} rho={rho}':<34}{r.mean():>10.5f}{dd.mean():>+17.6f}{_se(dd):>9.6f}{ll.mean():>16.5f}")


if __name__ == "__main__":
    main()
