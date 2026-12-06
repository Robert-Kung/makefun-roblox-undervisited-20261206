import json
import math
import os
from itertools import product

COEF = (6.211, 0.025, 0.741, -0.107, 0.025, 0.672, 7.098, 0.305, 0.061)
CUTS = (-0.018, -0.0031, 0.0137)
WEEKS = ((-0.2, 2), (0, 4), (0.1, 11))


def trend(dv):
    live = dv[next((i for i, x in enumerate(dv) if x), 0):]
    spike = next((i for i in range(1, len(live)) if live[i - 1] >= 20 and live[i] >= 5 * live[i - 1]), 0)
    if spike:
        live = live[:spike]
    ys = [math.log(x + 1) for x in live]
    n = len(ys)
    xm = (n - 1) / 2
    ym = sum(ys) / n
    sxx = sum((i - xm) ** 2 for i in range(n))
    sxy = sum((i - xm) * (y - ym) for i, y in enumerate(ys))
    return live, spike, xm, ym, sxx, sxy


def expected_pass(probs, need):
    ideal = sum(1 / math.log2(i + 2) for i in range(min(max(len(probs), need), 10)))
    total = 0.0
    for hits in product((0, 1), repeat=len(probs)):
        w = 1.0
        gain = 0.0
        for i, (h, p) in enumerate(zip(hits, probs)):
            w *= p if h else 1 - p
            gain += h / math.log2(i + 2)
        total += w * sum(gain / ideal >= b - 1e-9 for b in (0.2, 0.4, 0.6))
    return total


def rank(snap):
    games = [(g, *trend(g["daily_visits"])) for g in snap["games"]]
    slopes = sorted(sxy / sxx for g, live, spike, xm, ym, sxx, sxy in games if min(g["daily_visits"]) and not spike)
    q = len(slopes) // 4
    mid = slopes[q:len(slopes) - q]
    drift = sum(mid) / len(mid) if mid else 0.0
    kind = sum(drift >= c for c in CUTS)
    if not kind:
        return []
    shift, fewest = WEEKS[kind - 1]
    scored = []
    for g, live, spike, xm, ym, sxx, sxy in games:
        if g["visits"] < 25000 and (g["daily_visits"][0] or live[0] < 1500):
            slope = (sxy + 7 * drift) / (sxx + 7)
            level = ym + slope * xm
            slope = max(-0.3, min(0.5, slope))
            x = (1, drift * 100, slope * drift * 100, bool(spike), xm <= 2, level, slope,
                 math.log(g["favorites"] / max(g["visits"], 1) + 0.005), math.log(g["avg_session_min"] + 1))
            mu = shift + sum(c * f for c, f in zip(COEF, x))
            z = (mu - math.log(100000 - g["visits"])) / 0.95
            scored.append((-0.5 * math.erfc(-z / math.sqrt(2)), g["id"]))
    scored.sort()
    probs = [-p for p, _ in scored[:10]]
    best = -1.0
    for k in range(min(fewest, len(probs)), len(probs) + 1):
        e = expected_pass(probs[:k], fewest)
        if e > best + 1e-12:
            size, best = k, e
    return [i for _, i in scored[:size]]


src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
for name in os.listdir(src):
    if name.endswith(".in"):
        out = f"{dst}/{name[:-3]}.out"
        with open(f"{src}/{name}", "rb") as f:
            snap = json.load(f)
        with open(out, "w") as f:
            print(json.dumps(rank(snap)), file=f)
        os.chmod(out, 0o644)
