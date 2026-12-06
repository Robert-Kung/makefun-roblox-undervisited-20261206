"""Undervisited Radar: rank the eligible games likeliest to pass 100,000 visits within 30 days.

A regression predicts each game's log visits over the next 30 days, a normal error makes that a breakout
chance, and the platform's drift tells the kind of week, which sets how many to list.
"""
import json
import math
import os
from itertools import product
from pathlib import Path

ELIGIBLE = 25000
TARGET = 100000
SPIKE_JUMP = 5.0  # breakouts never jump 2.5x in a day, one-day spikes jump 15x
FADE = 1500  # launches opening this high only fade
SHRINK = 7.0  # pull of the drift on a game's growth
FEWEST = (0, 2, 4, 11)  # breakouts in an empty, quiet, normal and viral week, at least
BARS = (0.2, 0.4, 0.6)

# Fitted on p01..p12 by analysis/fit.py.
PARAMS = {
    "coef": [6.211, 0.025, 0.741, -0.107, 0.025, 0.672, 7.098, 0.305, 0.061],
    "sigma": 0.95,
    "shift": [-2.0, -0.2, 0.0, 0.1],
    "drift_cuts": [-0.018, -0.0031, 0.0137],
}


def log_line(dv):
    ys = [math.log(x + 1) for x in dv]
    n = len(ys)
    xm = (n - 1) / 2
    ym = sum(ys) / n
    return ym, xm, sum((i - xm) ** 2 for i in range(n)), sum((i - xm) * (y - ym) for i, y in enumerate(ys))


def jumps(dv):
    return next((i for i in range(1, len(dv)) if dv[i - 1] >= 20 and dv[i] >= SPIKE_JUMP * dv[i - 1]), None)


def start(dv):
    return next((i for i, x in enumerate(dv) if x), 0)


def platform_drift(games):
    slopes = sorted(sxy / sxx for _, _, sxx, sxy in (log_line(g["daily_visits"]) for g in games
                                                       if min(g["daily_visits"]) and not jumps(g["daily_visits"])))
    q = len(slopes) // 4
    mid = slopes[q:len(slopes) - q]
    return sum(mid) / len(mid) if mid else 0.0


def features(game, drift):
    live = game["daily_visits"][start(game["daily_visits"]):]
    spike = jumps(live)
    if spike:
        live = live[:spike]
    ym, xm, sxx, sxy = log_line(live)
    growth = (sxy + SHRINK * drift) / (sxx + SHRINK)
    level = ym + growth * xm
    growth = max(-0.3, min(0.5, growth))
    fav = math.log(game["favorites"] / max(game["visits"], 1) + 0.005)
    sess = math.log(game["avg_session_min"] + 1)
    return [1.0, drift * 100, growth * drift * 100, float(bool(spike)), float(len(live) <= 5), level, growth, fav, sess]


def breakout_probs(games, drift, kind, params):
    out = []
    for g in games:
        dv = g["daily_visits"]
        if g["visits"] >= ELIGIBLE or start(dv) and dv[start(dv)] >= FADE:
            continue
        mu = params["shift"][kind] + sum(c * f for c, f in zip(params["coef"], features(g, drift)))
        z = (mu - math.log(TARGET - g["visits"])) / params["sigma"]
        out.append((0.5 * math.erfc(-z / math.sqrt(2)), g["id"]))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def expected_pass(probs, n_true):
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
    return total


def rank(snapshot, params=PARAMS):
    games = snapshot["games"]
    drift = platform_drift(games)
    kind = sum(drift >= c for c in params["drift_cuts"])
    scored = breakout_probs(games, drift, kind, params)
    if kind == 0 or not scored:
        return []
    fewest = FEWEST[kind]
    n_max = min(10, len(scored))
    best_k, best = min(fewest, n_max), -1.0
    for k in range(best_k, n_max + 1):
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
