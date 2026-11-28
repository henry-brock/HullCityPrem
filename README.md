# Hull City — Premier League 2026/27 Predictor

A season simulator and analysis app built around one question: **do Hull City stay up?**

Local Flask app + single-file frontend (vanilla JS, no build step). Match results,
fixtures and Opta stats are pulled from public APIs; everything else — ratings,
simulations, player ratings, scoreline modelling — is derived here.

**Stack:** Python 3 / Flask backend, single-file HTML/CSS/JS frontend, Monte Carlo
simulation in Web Workers, no external JS dependencies.

---

## What it does

- **Forecast page** — a one-page summary: the table now or *Predicted* (expected
  points, the range they could finish in, each team's chance of the title, a
  top-5 finish and relegation, from 20,000 simulated seasons), then the next round
  of games with each result's chance.
- **The model page** (a sub-tab of Forecast) — how the forecasts are made and how
  honest they have been: where teams really finished within their simulated range,
  relegation and top-5 chances against what happened, ranked probability scores
  against the bookmakers, the live team ratings, and how much of a finishing or
  keeping gap lasts. Held-out seasons are shown by default. The figures come from
  `python3 model_report.py`, which replays every season once and saves
  `cache/model_report.json`; the page only reads it (re-run after a model change). `--extras-only` adds the few
  fields that need no simulation to an existing report without re-running it.
- **Live league table** that folds in in-progress scores, animating each result
  onto the standings one at a time.
- **Monte Carlo season simulation** (200,000 seasons, parallelised across cores)
  giving every club's title / European / relegation odds and a full
  finishing-position distribution.
- **Survival model** — the headline question — with the points total that has
  historically been enough to stay up, and each rival's relegation odds
  conditional on Hull surviving.
- **Match predictor** — Dixon-Coles bivariate Poisson with Premier League-specific
  scoreline calibration, giving win/draw/loss, the most likely scoreline, and a
  full score grid.
- **Live tab** — in-play win/draw/loss re-projected from the score and the minutes
  left (stoppage time included), plus a per-match 1–10 player rater.
- **Player ratings** scored against positional peers across all 20 squads, not
  just teammates.
- **Points-deduction support** (e.g. an FFP sanction) that flows through the table,
  projections and every simulated season.
- An **ops panel** on a separate loopback IP for refreshing data and restarting
  the app without taking it down.

---

## Running it

```bash
python3 server.py start      # http://localhost:8080
python3 server.py stop
python3 server.py            # interactive menu
```

`data.json` and the cache folders are created on first run.

---

## The model

Team ratings come from a **Dixon-Coles joint fit**: every side's attack and
defence, plus the league's home and away scoring rates, fitted together on this
season's games so each result is judged against who it came against.

```
home xG = μ_home × atk_H × def_A        away xG = μ_away × atk_A × def_H
```

- Each game counts as a **blend of goals and shots on target** (converted at the
  league's goals-per-SoT rate): shot volume repeats, finishing doesn't. There
  are **two models**, identical except for that blend:

  | Model | Goals : SoT | Drives |
  |---|---|---|
  | Match | 60 : 40 | match predictor, score grid, Live tab, full-time panel, strength table |
  | Season | 40 : 60 | season simulation, survival, projections, what-if, simulate season |

  Chosen with a **fit/test split** (tune on 2008/09–2019/20, judge once on
  2020/21–2025/26). Weights fine-tuned to 0.1% (60.7% / 15.4%) and temperature or
  noise-scale tweaks all looked better on the fit seasons and did no better — or
  worse — on the test seasons, so the round blends stay (`blend_sweep.py`,
  `calibrate.py`).
- **Every team starts at exactly 1.0 attack / 1.0 defence** — no hand-built prior of
  any kind (no composite, no promoted-side prior). Ratings come purely from real
  results: this season's games **and the three seasons before it** (served by
  `/api/history`), each game counting **half as much every 240 days**, every team
  pulled toward 1/1 by 2.5 pseudo-games. Clubs in that history that have since
  left the league are rated too, so results against them count properly.
  Starting everyone at 1/1 on *this season's* results alone throws away last season
  and is much worse (single-game RPS +69×10⁻⁴, t = 8); keeping the real history is
  what makes a neutral start work.
- **What the neutral start costs, and why it was chosen anyway.** Replayed over 18
  seasons it ties the hand-built-prior fit on average accuracy held out (single games
  +2.2 ± 4.4 ×10⁻⁴, finishing positions −6.0 ± 12). It **understates newly promoted
  sides' relegation risk**: from 1 November it predicted 39.5% for the 54 promoted
  sides against 44.4% that really went down (52.7% against 61.1% held out), because
  promoted sides are usually weaker than average and it no longer knows that. And a
  promoted side with no history reads very uncertain early on: a good first result can
  look like a top-five side for a few weeks (Hull's top-5 chance read 35% after
  matchweek 1). On this season's results Hull's relegation chance is about 26% with
  the neutral start against about 34% from the hand-built priors. It was chosen to
  avoid carrying any prior's bias; `START_MODE` in `index.html` switches to the older
  prior-based fit (`'prior'`) or to a neutral start with promoted sides on one shared
  prior (`'neutral_promoted'`, 44.5% predicted against 44.4% actual) in one line.
- A fixed low-score correction ρ = −0.05.
- Half-life and shrinkage were chosen on the fit seasons (`neutral_start.py`):
  240 days / 2.5 pseudo-games were best, and shorter or longer memory, or heavier
  shrinkage, was worse. ρ, drift and the share of uncertainty simulated stayed where
  they were.

Season simulations draw each side's strengths from **the fit's own
uncertainty** (×0.6) plus ~1% a week of drift, so a team rated on few or
old games is less predictable than one with a long recent record — promoted
sides, with no history, start widest and tighten as they play.

Pre-season priors — the **composite z-index** (eight correlated attacking metrics
averaged into one index per side, mapped to goals/game; it beat the previous
opponent-adjusted ratings in all three leave-one-season-out folds) and the shared
promoted-side prior — are no longer used in the default fit, which starts every team
at 1/1. They remain in the `'prior'` fit that `START_MODE` can switch back to, and in
`prior_backtest.py`.

**Validation** (`method_compare.py`): Premier League seasons replayed from
1 November and 1 March, scored the way a published Dixon-Coles methodology
scores itself (the figures below are for the hand-built-prior fit; the neutral start
ties it, see above, and The model page in the app shows both side by side). The honest
numbers are the **held-out** ones — 2020/21–2025/26,
seasons that played no part in choosing anything:

| Held out, 2020/21–2025/26 | Previous model | Dixon-Coles, two models |
|---|---|---|
| Where teams finished, RPS from 1 Nov (lower is better) | 0.0881 | **0.0840** — better in 4/6 seasons |
| Where teams finished, RPS from 1 Mar | 0.0532 | **0.0526** — better in 5/6 |
| Single games from 1 Nov, RPS (bookmakers 0.2002) | 0.2066 | **0.2044** — better in 5/6 |
| Exact-score log-loss | 2.9838 | **2.9699** |
| Real finishes in the outer tenths, 1 Nov / 1 Mar (honest = 20%) | 19.2% / 22.5% | 22.5% / 19.2% |

Over all 18 seasons (2008/09–2025/26) the fit was better in 14–16 of them,
depending on the measure.

**Forward test.** The replay only covers past seasons, so the app also tests
itself on the live one. On every visit the match model's prediction for each
unplayed fixture goes to `forward.json` through `/api/forward`, and the server
freezes it as soon as that result is recorded. Each full simulation also logs
every team's finishing distribution, kept once per games-played count and
scored when the season ends. Settings → *Model check* scores the frozen
predictions against the bookmakers. It also shows a reconstruction of every game
so far, re-predicted from only the results before it: 0.2096 against the
bookmakers' 0.2088 over the first 110 games, on a season the model was never
tuned on. After any model change, its *Rebuild Hull odds history* button
re-simulates the season as it stood after each matchweek, so the trend chart
uses one model. The trend keeps **one point per matchweek** (the fixture list's
gameweek, not games played ÷ 10, so postponements don't shift it): a run during
a week replaces that week's point, shown as in progress, e.g. "GW12 (3/10)",
and the run once all 10 games are played settles it.

**Tried and rejected** (fit/test split; each did no better, or worse, on the
held-out seasons for both models):

- Separate goals:SoT blends for attack and defence (`att_def_sweep.py`).
- **Beating the bookmakers** (`market_blend.py`): a geometric blend of the model with
  the market never beat the market alone on the held-out seasons — against
  Pinnacle's closing line the best weight on the model was about 5%, and the model
  trails the closing line by 0.0063 RPS (the whole gain from the old model to the
  current one was 0.0022). The model holds no information the market lacks.
- Other goal distributions (`goal_dist.py`): negative binomial is worse at every
  setting; bivariate Poisson improved the fit seasons but not the held-out ones and
  made exact scores worse.
- Squad market value as a prior (`value_check.py`, from the CC0
  transfermarkt-datasets tables, kept local and uncommitted): beyond the model's own
  prior it cuts established clubs' error slightly (t = −2.5) but does nothing
  demonstrable for newly promoted sides, where the data is thinnest, and any gain
  fades as results replace the prior. Not worth building.
- Opta chance quality — shots in the box, big chances (`opta_check.py`): no better
  than shots on target at predicting the rest of a season (three seasons of Opta, so
  low power).
- Other stats in the goals / shots-on-target blend (`blend_metrics.py`, four divisions
  pooled): total shots and corners at 5–30% make no measurable difference (5% is
  within noise, more is worse); fouls won and yellow cards drawn hurt at every
  weight and in every division (t up to 9.7). The search kept only corners at 5%,
  which held out as nothing (pooled −0.23 ± 0.30 ×1e-4, divisions disagree).
- **Neutral 1/1 start** (`neutral_start.py`, `promoted_check.py`; `START_MODE` in `index.html`):
  starting every team at exactly 1.0 attack / 1.0 defence and rating it from the real
  results of this season and the three before (served by `/api/history`, half-life 240
  days, shrinkage 2.5) ties the prior-based fit on average accuracy held out (single
  games +2.2 ± 4.4 ×1e-4, finishing −6.0 ± 12). But it **understates newly promoted
  sides' relegation risk**: from 1 November it predicted 39.5% for the 54 promoted
  sides in 18 seasons against 44.4% that really went down (52.7% against 61.1% held
  out). Starting promoted sides on one shared prior instead gives 44.5% against 44.4%.
  Hull's relegation chance on the same 113 results: 34% (prior-based, deployed), 26%
  (neutral), 33% (neutral, promoted on a shared prior). `START_MODE` selects between
  `'prior'` (deployed), `'neutral'` and `'neutral_promoted'`.
- **Found, not yet adopted — settings tuned on four divisions** (`multi_div.py`): tuning
  the shared settings on the Premier League, Championship, League One and League Two
  together (about five times the games) gave a 180-day half-life, shrinkage 2.5, prior
  weight ×0.5 and a 50/50 goals : shots-on-target blend. Held out, single games
  improve in all four divisions (pooled t = −3.5; Premier League alone −0.0004 RPS,
  not significant), but the season model does not benefit, so adopting it means
  separate settings per model.
- Starting every side at league average instead of its own prior
  (`prior_sweep.py`). Much worse for both models (t = 8.1 single games, 5.2
  final positions). With only this season's games in the browser, the prior
  is the model's only memory of previous seasons, so removing it discards
  them. (A model fed several seasons of actual results can start flat; that
  version scored the same as this one.)
- Home advantage (`home_sweep.py`). The league home/away rates are fitted each
  season, pulled toward last season's with a weight that fades as games are
  played. Alternatives tested: anchoring to a 3-season average, anchors from
  free to fixed, and per-team home advantage. A fixed home rate was worst held
  out (+0.0008 single-game RPS): home advantage moves too much between seasons
  (home/away goals 1.01 with no crowds in 2020/21, 1.06–1.35 since), so the
  rate has to adapt. Letting it run free with no anchor was worse on the fit
  seasons too.

Mismatch damping and the 2–2/0–1 scoreline boosts were dropped: on top of the
fit, damping made single games worse (0.1993 → 0.2019) and the boosts made both
W/D/L and exact-score log-loss worse over 18 seasons, and again held out. (The boost machinery is
kept at ×1 for re-testing.)

All of it lives in one `matchXG()` the predictor, Live tab, projections and every
simulation call, so they cannot disagree about how good a team is.

---

## Data sources

| Source | Used for | Notes |
|---|---|---|
| **Pulse** (`footballapi.pulselive.com`) | live results, ~165 Opta stats/team/match, player season stats, fixtures | needs `Origin: https://www.premierleague.com`; ids serialise as floats |
| football-data.co.uk | settled results + bookmaker odds | lags by days; only source with odds |
| ESPN | Championship team/player stats | only populates advanced stats for the live season |
| Wikipedia | squad fallback | last resort |

Results merge cheapest-detail-first: Pulse for speed, football-data overlaid for odds.
Already-stored matches are backfilled with any field they lack.

**No data ships with the repo.** Everything above is fetched into local, git-ignored
caches (`cache/`, `Newcache/`, `data.json`) on first run, and is regenerable by
running the scrapers. The third-party data stays subject to its providers' terms;
only the code here is MIT-licensed.

---

## Layout

**Backend**

| File | Purpose |
|---|---|
| `app.py` / `server.py` | Flask API and process manager |
| `pulse_results.py` | live results + match stats |
| `pulse_players.py` / `pl_players.py` | Hull and all-league player season stats |
| `player_rater.py` | position-aware player ratings vs league peers |
| `derived_stats.py` | ratio metrics (chance suppression, engagement, value from the ball) |
| `style_fingerprint.py` | live playing-style fingerprints incl. PPDA press label |
| `newcache_builder.py` | per-match Opta archive |
| `scraper.py` / `fixture_scraper.py` | football-data results, official fixtures |
| `ratings.py`, `derive_priors.py`, `promoted_analyzer.py` | prior derivation |

**Validation**

| File | Purpose |
|---|---|
| `blend_sweep.py` | narrows the goals : SoT blend for each model on fit seasons, scores it on held-out seasons |
| `calibrate.py` | temperature (match) and noise-scale (season) adjustments, fit/test split |
| `att_def_sweep.py` | separate attack / defence blends, fit/test split (rejected) |
| `home_sweep.py` | home-advantage anchor and per-team home advantage, fit/test split (rejected) |
| `prior_sweep.py` | where sides start: own prior, league average, shared or Championship-based promoted priors |
| `champ_prior.py` | the Championship-based promoted prior, rebuilt walk-forward for any past season |
| `market_blend.py` | blends the model with the bookmakers' odds (pre-match and closing) to test whether it knows anything the market doesn't |
| `blend_metrics.py` | tests extra stats (shots, corners, fouls won, cards) in the goals / shots-on-target blend on four divisions |
| `neutral_start.py` | starts every team at 1/1 and rates it from real results (this season + three before) instead of hand-built priors, fit/test split |
| `promoted_check.py` | do the starting-point variants misjudge newly promoted sides? (predicted vs actual relegation) |
| `pl_vs_others.py` | does a change help the Premier League at other divisions' expense? (`--tune-on E0,E1` tunes for the PL + Championship) |
| `multi_div.py` | tunes the shared single-game settings on four divisions, fit/test split |
| `goal_dist.py` | alternative goal distributions (negative binomial, bivariate Poisson), fit/test split |
| `value_check.py` | does squad market value add to the prior? (needs the local transfermarkt tables) |
| `opta_check.py` | does Opta chance quality beat shots on target at predicting the rest of a season? |
| `param_sweep.py` | half-life, shrinkage, prior weight, ρ, drift and uncertainty share, by coordinate descent, fit/test split |
| `model_report.py` | writes the replay behind the app's *The model* page (calibration, reliability, scores, gap persistence), all seasons and held-out |
| `method_compare.py` | replays 18 PL seasons: the live Dixon-Coles fit vs the previous model, calibration, RPS, relegation reliability, single games vs bookmakers |
| `prior_backtest.py` | scores pre-season priors on a held-out season |
| `backtest.py` | match- and table-level walk-forward of the **previous** blend model, on-field skill benchmark |
| `scoreline_backtest.py` | out-of-sample test of scoreline calibration (damping, 2–2/0–1 boosts) |
| `newcache_probe.py` / `stat_sweep.py` | rank candidate metrics by out-of-sample predictiveness |
| `tune.py` | parameter search |

> **Note:** `backtest.py --bench` and `--table` do **not** read `PRIORS` — they rate
> teams from observed results only. Prior changes must be validated with
> `prior_backtest.py` across all three folds.

---

## Method

Most ideas tested here were rejected, and the rejections are the useful part:

- **Shot volume repeats; shot efficiency does not.** Goals-allowed-per-shot-faced has
  a split-half repeatability of r=0.038 against 0.769 for shots faced. Teams that
  overperform their process regress.
- **Defensive-action counts are confounded.** Tackles, interceptions and clearances
  all correlate *positively* with goals conceded — they measure pressure faced, not
  defensive quality.
- **Combine stats by averaging, not regression.** At ~34 team-seasons a greedy
  multi-feature fit overfits; a z-scored composite of the same stats generalises.
- **Group before weighting.** Opta splits passing into ~33 columns and clearances
  into 4, so a flat average across raw stats weights passing eight times more by
  accident.
- **A single fold is not evidence.** Three separate candidates looked like clear
  improvements on one held-out season and reversed on another.

---

## Status

Built during the 2026/27 season, so several pages are sparse until enough matches
are played. Ratings shrink toward average by minutes or matches seen rather than
hiding behind a threshold, so early-season numbers read as uncertain instead of wrong.

---

## License

[MIT](LICENSE) — covers the source only. Third-party football data is not included
or redistributed; see the note under **Data sources**.
