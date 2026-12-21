"""
Small statistics helpers.

WHY CONFIDENCE INTERVALS?
  A win rate measured from 100 games is only an ESTIMATE of the true win rate.
  If player A wins 55 of 100 games, is A really better, or was it luck? A 95%
  confidence interval gives a range the true win rate probably lies in. If the
  interval includes 50%, we cannot claim either player is stronger.

  We use the Wilson score interval, which behaves well for small samples and
  for win rates near 0% or 100% (unlike the simple "p +/- 2 sqrt(p(1-p)/n)").
"""
import math


def wilson_interval(wins, games, z=1.96):
    """95% Wilson score interval (low, high) for a win rate, as fractions."""
    if games == 0:
        return 0.0, 1.0
    p = wins / games
    denom = 1 + z * z / games
    centre = (p + z * z / (2 * games)) / denom
    half = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)
