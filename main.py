"""Undervisited Radar: rank the eligible games likeliest to pass 100,000 visits within 30 days.

Model: a log-linear regression predicts each game's visits over the next 30 days from its cleaned recent
level and growth (shrunk toward the platform's drift when the game has few days live), the platform's weekly
drift and its engagement; a normal error turns that into a breakout probability, calibrated per kind of week.
The platform drift tells the kind of week: an empty week gets the empty list, any other the list length that
maximises the expected pass rate over the three bars, counting on the kind's fewest breakouts from the rules.
"""
import json
import math
import os
from itertools import product
from pathlib import Path

ELIGIBLE = 25000
TARGET = 100000
SPIKE_JUMP = 5.0  # day-over-day jump no real breakout shows (max 2.4x); spike traps jump 15x+
SHRINK = 8.0  # prior weight (in sum of squared day offsets) of the drift on a game's growth; 14 days weigh 227.5
BARS = (0.2, 0.4, 0.6)
# Fewest breakouts per kind of week (rules): nothing broke out, quiet 2-4, normal 4-8, viral 11-18.
KIND_FEWEST = (0, 2, 4, 11)

# Fitted on p01..p12 by analysis/fit.py (regression on every eligible game's 30-day visits); coef follows
# features(), shift and the probit sigma are calibrated on the breakout labels.
PARAMS = {
    "coef": [5.7163, 0.0476, 0.7738, -0.067, 1.0559, 0.7894, 6.5117, 0.3284, -0.0141, 0.4451, 4.0208, 0.1715, 0.2957],
    "sigma": 0.95,
    "shift": [-2.0, -0.2, 0.05, 0.15],  # per kind of week
    "drift_cuts": [-0.018, -0.0031, 0.0137],  # empty | quiet | normal | viral
}


def log_line(dv):
    """Mean, centre day, and sums of squares and cross products of log(visits + 1) against days 0..n-1."""
    ys = [math.log(x + 1) for x in dv]
    n = len(ys)
    xm = (n - 1) / 2
    ym = sum(ys) / n
    return ym, xm, sum((i - xm) ** 2 for i in range(n)), sum((i - xm) * (y - ym) for i, y in enumerate(ys))


def jumps(dv):
    return next((i for i in range(1, len(dv)) if dv[i - 1] >= 20 and dv[i] >= SPIKE_JUMP * dv[i - 1]), None)


def platform_drift(games):
    """Interquartile mean daily log-slope of every game live all days with no spike: the week's kind shows here."""
    slopes = sorted(
        sxy / sxx
        for _, _, sxx, sxy in (log_line(g["daily_visits"]) for g in games
                               if min(g["daily_visits"]) > 0 and jumps(g["daily_visits"]) is None)
    )
    q = len(slopes) // 4
    mid = slopes[q:len(slopes) - q]
    return sum(mid) / len(mid) if mid else 0.0


def trend(dv, drift):
    """Recent log-level (fitted at the last day), daily log-growth, live days and spike flag of a series.

    The growth is the least-squares slope shrunk toward the platform drift: a game two days old has a slope
    from one day's noise, one live all 14 days keeps nearly its own.
    """
    first = next((i for i, x in enumerate(dv) if x > 0), len(dv) - 1)
    live = dv[first:]
    spike = jumps(live)
    if spike is not None:
        live = live[:spike]  # judge the game on its days before the spike
    ym, xm, sxx, sxy = log_line(live)
    growth = (sxy + SHRINK * drift) / (sxx + SHRINK)
    return ym + growth * xm, max(-0.3, min(0.5, growth)), len(live), float(spike is not None)


def features(game, drift):
    level, growth, n_live, spike = trend(game["daily_visits"], drift)
    fav = math.log(game["favorites"] / max(game["visits"], 1) + 0.005)
    sess = math.log(game["avg_session_min"] + 1)
    launch = 1.0 if n_live <= 5 else 0.0
    own = [level, growth, fav, sess]
    return ([1.0, drift * 100, growth * drift * 100, spike, launch]
            + [(1 - launch) * f for f in own] + [launch * f for f in own])


def breakout_probs(games, drift, kind, params):
    coef, sigma, shift = params["coef"], params["sigma"], params["shift"][kind]
    out = []
    for g in games:
        if g["visits"] >= ELIGIBLE:
            continue
        mu = shift + sum(c * f for c, f in zip(coef, features(g, drift)))
        z = (mu - math.log(TARGET - g["visits"])) / sigma
        out.append((0.5 * math.erfc(-z / math.sqrt(2)), g["id"]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def expected_pass(probs, n_true):
    """Mean over the bars of P(score >= bar) for picks hitting independently, n_true breakouts in all."""
    k = len(probs)
    total = 0.0
    for hits in product((0, 1), repeat=k):
        w = 1.0
        gain = 0.0
        for i, (h, p) in enumerate(zip(hits, probs)):
            w *= p if h else 1 - p
            gain += h / math.log2(i + 2)
        ideal = sum(1 / math.log2(i + 2) for i in range(max(k, min(max(n_true, sum(hits)), 10))))
        total += w * sum(gain / ideal >= b - 1e-9 for b in BARS)
    return total / len(BARS)


def rank(snapshot, params=PARAMS):
    games = snapshot["games"]
    drift = platform_drift(games)
    kind = sum(drift >= c for c in params["drift_cuts"])
    scored = breakout_probs(games, drift, kind, params)
    if kind == 0 or not scored:
        return []
    fewest = KIND_FEWEST[kind]
    n_max = min(10, len(scored))
    best_k, best = min(fewest, n_max), -1.0
    for k in range(best_k, n_max + 1):  # up to the kind's fewest breakouts a pick costs nothing
        e = expected_pass([p for p, _ in scored[:k]], fewest)
        if e > best + 1e-12:
            best_k, best = k, e
    return [gid for _, gid in scored[:best_k]]


def main():
    src = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    dst = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    for path in sorted(src.glob("*.in")):
        out = dst / (path.stem + ".out")
        out.write_text(json.dumps(rank(json.loads(path.read_text(encoding="utf-8")))) + "\n", encoding="utf-8")
        out.chmod(0o644)


if __name__ == "__main__":
    main()
