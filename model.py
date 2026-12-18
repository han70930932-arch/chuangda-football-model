"""Chuangda football total-goals model — clean open-source implementation.

Core ideas
----------
* Total goals are modelled as Poisson(lambda).  The headline quantity is
  P(total goals in {3, 4}).
* lambda fuses a team-history estimate with a market-implied estimate.
  The history estimate is shrunk toward a league prior with a Bayesian
  pseudo-count (beta = 8 matches), so small samples cannot dominate.
* Fusion ("Variant D"): for full/partial data quality the market component
  enters linearly; for insufficient data it enters via an inverse blend.
  Full-quality weights are model 0.6 / market 0.4, and the fused lambda is
  clamped to market_lambda * [0.88, 1.12].
* Selection window for the 3-4 goals pick: lambda in [2.85, 3.80).
* Half-time draw pick: the match with the lowest lambda (sweet spot
  lambda < 2.5); P(half-time draw) is computed from a first-half Poisson
  split (first half carries ~45% of expected goals, split by team share).
* "Scheme F": one 3-4 goals pick and one half-time-draw pick per day.

This is a clean re-implementation of the published method for research and
education.  It contains no credentials, no private data and no live feeds.
It is NOT betting advice.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

BETA = 8.0                 # Bayesian shrinkage pseudo-count (matches)
LEAGUE_PRIOR_LAMBDA = 2.65  # prior mean total goals
SELECTION_WINDOW = (2.85, 3.80)
HT_SWEET_SPOT = 2.5
FIRST_HALF_SHARE = 0.45


def poisson_pmf(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


def p_total_3_4(lam: float) -> float:
    """P(total goals == 3 or 4) under Poisson(lambda)."""
    return poisson_pmf(3, lam) + poisson_pmf(4, lam)


def shrunk_lambda(goals_for: float, goals_against: float, matches: int,
                  prior: float = LEAGUE_PRIOR_LAMBDA, beta: float = BETA) -> float:
    """Bayesian-shrunk expected total goals for one team's matches."""
    if matches <= 0:
        return prior
    observed = (goals_for + goals_against) / matches
    return (matches * observed + beta * prior) / (matches + beta)


def model_lambda(home: "TeamForm", away: "TeamForm") -> float:
    """Average of the two teams' shrunk total-goals rates."""
    return 0.5 * (shrunk_lambda(home.goals_for, home.goals_against, home.matches)
                  + shrunk_lambda(away.goals_for, away.goals_against, away.matches))


def fuse_lambda(model_lam: float, market_lam: float, quality: str = "full") -> float:
    """Variant D fusion of model and market lambda.

    quality: "full" | "partial" -> linear blend; "insufficient" -> inverse blend.
    Result is clamped to market_lam * [0.88, 1.12].
    """
    if quality in ("full", "partial"):
        w_model = 0.6 if quality == "full" else 0.4
        fused = w_model * model_lam + (1.0 - w_model) * market_lam
    elif quality == "insufficient":
        # Inverse blend: harmonic-style pull toward the market.
        fused = 1.0 / (0.25 / model_lam + 0.75 / market_lam)
    else:
        raise ValueError(f"unknown quality: {quality!r}")
    lo, hi = 0.88 * market_lam, 1.12 * market_lam
    return min(max(fused, lo), hi)


def p_half_time_draw(lam: float, home_share: float = 0.55) -> float:
    """P(level score at half time).

    First-half goals ~ Poisson(lam * FIRST_HALF_SHARE), split between the
    teams by home_share; sum over equal first-half scores 0..6.
    """
    lam_h = lam * FIRST_HALF_SHARE * home_share
    lam_a = lam * FIRST_HALF_SHARE * (1.0 - home_share)
    return sum(poisson_pmf(k, lam_h) * poisson_pmf(k, lam_a) for k in range(7))


@dataclass
class TeamForm:
    name: str
    matches: int
    goals_for: float
    goals_against: float


@dataclass
class Match:
    home: TeamForm
    away: TeamForm
    market_lambda: float
    quality: str = "full"   # full | partial | insufficient

    @property
    def lam(self) -> float:
        return fuse_lambda(model_lambda(self.home, self.away),
                           self.market_lambda, self.quality)

    @property
    def p34(self) -> float:
        return p_total_3_4(self.lam)

    @property
    def p_ht_draw(self) -> float:
        return p_half_time_draw(self.lam)


def pick_total_3_4(matches: list[Match]) -> Match | None:
    """Highest P(3-4) inside the selection window; None if empty."""
    lo, hi = SELECTION_WINDOW
    candidates = [m for m in matches if lo <= m.lam < hi and m.quality != "insufficient"]
    return max(candidates, key=lambda m: m.p34, default=None)


def pick_half_time_draw(matches: list[Match]) -> Match | None:
    """Lowest-lambda match (half-time draw list is sorted by lambda asc)."""
    return min(matches, key=lambda m: m.lam, default=None)


def scheme_f(matches: list[Match]) -> dict:
    """Scheme F: one 3-4 goals pick + one half-time-draw pick per day."""
    return {"total_3_4": pick_total_3_4(matches),
            "half_time_draw": pick_half_time_draw(matches)}
