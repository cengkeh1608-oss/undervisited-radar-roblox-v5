#!/usr/bin/env python3
"""Undervisited Radar: rank games likely to pass 100k visits in 30 days.

Ensemble breakout probability: WLOG*logistic + (1-WLOG)*ridge(log final
visits) mapped through Phi. Coefficients fitted on the 12 public practice
snapshots. Platform drift (median log-slope of established games) gates
none-weeks to an empty list; list length is chosen by seeded Monte Carlo
maximising the exact expected points of the scoring bars. Stdlib only.
"""
import json
import math
import os
import random

MU = [8.06029, 4.72752, 4.71223, 4.62482, 4.44536, 0.123526, 0.179148, 0.0162936, 0.099921, 0.0856048, 0.0666352, -3.32153, -2.61343, -1.76506, 0.0524672, 0.220088, 13.8987, 2.73027, 0.626185, 0.409529, 3.65168, 0.256344, -0.00104295, 0.0945142, 0.242159, 0.143878, 1.59289, 0.350917, 0.852258, 0.000625952, -0.00160305, 0.0396026, -0.000601442, 0.180191, 0.825609, -1.3809, 1.14961, 0.109277, 0.141335, 3.30631, 0.0993209, 0.384169, 40.0564, 0.196782, 4.92807, -2.35976, 0.0708382, 2.77716, 0.246005, 8.04578, 0.0188022]
SD = [1.31499, 1.57101, 1.54611, 1.50224, 1.42948, 0.204319, 0.414739, 0.101134, 0.167301, 0.127134, 0.0947136, 1.54071, 1.244, 2.07511, 0.029847, 0.0634687, 7.74814, 2.20486, 0.212581, 0.173186, 1.48091, 0.436614, 0.0184698, 0.253027, 0.655662, 0.372468, 1.21418, 0.265911, 0.287697, 0.0825292, 0.0288841, 0.500568, 0.0111076, 0.414548, 0.313389, 2.48655, 0.490516, 0.23241, 0.298292, 1.52723, 0.189925, 0.846643, 195.985, 0.622788, 1.60838, 1.42939, 0.12223, 0.559718, 0.255202, 0.0714767, 0.0874001]
WL = [-6.71191, 0.0351249, 1.01657, 0.276181, 0.219507, 0.055567, -0.587671, -0.306627, 0.183367, -0.0565465, -0.103002, -0.446309, 0.281134, 0.218409, 0.000778772, -0.214446, 0.551481, 0.186237, -0.0429502, 0.48239, 0.401157, -0.823274, -0.31473, 0.584235, 0.00684776, 0.126137, 0.209975, 0.315229, 0.286683, -0.867972, 0.1715, -0.168649, -0.18716, 0.321735, -0.332797, -0.136009, 0.0425708, -0.0771051, 0.157771, -0.780373, -0.282306, -0.0303779, 0.12312, -0.0815098, -0.386956, 0.495103, 0.27044, 0.0265975, -0.359742, -0.0211661, -0.0594191, -0.382413]
WR = [9.04955, 0.00167249, 0.764861, -0.312773, -0.289228, -0.292359, -0.457077, -0.235537, -0.272833, 0.215534, 0.0403946, -0.0344271, 0.0798508, 0.384172, 0.00439311, -0.127869, 0.170572, 0.0356193, 0.0678721, 0.211319, 0.149511, -0.0190375, -0.0347086, 0.0222466, -0.0401733, -0.0849316, 0.277891, 0.0922428, 0.302176, -0.657857, -0.00188495, -0.0473125, 0.0467644, 0.0719204, -0.236636, -0.0977543, -0.0152047, -0.331658, 0.0871371, -0.368199, 0.00650645, 0.0265512, -0.055423, 0.0752582, -0.271419, 0.157884, 0.967031, -0.0380334, -0.000875208, -0.23957, -0.207261, -0.0737719]
SIGMA = 0.482949
WLOG = 0.5
LOG100K = math.log(100000.0)
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
WPREF = [0.0]
for _w in W:
    WPREF.append(WPREF[-1] + _w)
SIMS = 1500


def clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def drift_of(games):
    est = [g for g in games if (g.get("visits") or 0) >= 25000 and g.get("daily_visits")]
    if not est:
        est = [g for g in games if g.get("daily_visits")]
    if not est:
        return 0.0
    slopes = []
    for g in est:
        d = g["daily_visits"]
        slopes.append(ols_slope(list(range(len(d))), [math.log(x + 1.0) for x in d]))
    slopes.sort()
    m = len(slopes)
    return slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def proj_ratio(V, r3, slope, drift, halflife):
    rate = max(r3, 0.0)
    tot = float(V)
    for k in range(1, 31):
        g = drift + (slope - drift) * (0.5 ** (k / halflife))
        rate *= math.exp(clip(g, -0.7, 0.7))
        tot += rate
    return tot / 100000.0


def features(g, drift):
    d = [float(x) for x in (g.get("daily_visits") or [])] or [0.0]
    n = len(d)
    V = float(g.get("visits") if g.get("visits") is not None else sum(d))
    F = float(g.get("favorites") or 0)
    S = float(g.get("avg_session_min") or 0)
    A = float(g.get("days_since_release") or 1)
    r1 = d[-1]
    r3 = sum(d[-3:]) / len(d[-3:])
    r7 = sum(d[-7:]) / len(d[-7:])
    r14 = sum(d) / n
    need = max((100000.0 - V) / 30.0, 1.0)
    xs = list(range(n))
    slope_all = ols_slope(xs, [math.log(x + 1.0) for x in d])
    d7 = d[-7:]
    slope7 = ols_slope(list(range(len(d7))), [math.log(x + 1.0) for x in d7])
    d4 = d[-4:]
    slope4 = ols_slope(list(range(len(d4))), [math.log(x + 1.0) for x in d4])
    r3prev = sum(d[-6:-3]) / len(d[-6:-3]) if n >= 6 else r7
    nz = [(i, math.log(x)) for i, x in enumerate(d) if x > 0]
    slope_nz = ols_slope([i for i, _ in nz], [y for _, y in nz]) if len(nz) >= 2 else 0.0
    fav = F / max(V, 1.0)
    staying = 0.5 * min(fav / 0.1, 2.0) + 0.5 * min(S / 12.0, 2.0)
    mx = max(d)
    spike = mx / (r14 + 1.0)
    fade = r3 / (mx + 1.0)
    ups = sum(1 for i in range(1, n) if d[i] > d[i - 1]) / max(n - 1, 1)
    nzfrac = sum(1 for x in d if x > 0) / n
    pf = proj_ratio(V, r3, slope7, drift, 4.0)
    ps = proj_ratio(V, r3, slope7, drift, 14.0)
    pflat = (V + 30.0 * r7) / 100000.0
    if slope_nz > 0.01:
        t_need = clip(math.log(need / max(r3, 1.0)) / slope_nz, 0.0, 60.0)
    else:
        t_need = 60.0
    lpf = clip(math.log(max(pf, 1e-6)), -6, 3)
    lps = clip(math.log(max(ps, 1e-6)), -6, 3)
    return [
        math.log1p(V), math.log1p(r1), math.log1p(r3), math.log1p(r7), math.log1p(r14),
        slope_all, slope7, slope_nz,
        clip(r3 / need, 0, 5), clip(r7 / need, 0, 5), clip(r14 / need, 0, 5),
        clip(math.log(max(r3 / need, 1e-6)), -6, 3),
        clip(math.log(max(pflat, 1e-6)), -6, 3), lpf,
        fav, math.sqrt(fav), S,
        clip(spike, 0, 10), fade, ups,
        math.log1p(A), 1.0 if A < 14 else 0.0,
        drift,
        slope7 * fav * 10.0, slope7 * S / 10.0, slope7 * staying,
        r3 / (r14 + 1.0), sum(d[-3:]) / (sum(d) + 1.0), nzfrac,
        slope7 * drift * 10.0, (r7 / need) * drift * 10.0, lpf * drift * 10.0,
        fav * drift * 10.0, slope7 - drift,
        t_need / 60.0, lps, r3 / (r7 + 1.0), clip(r1 / need, 0, 5),
        clip(max(d[-3:]) / need, 0, 5), clip(math.log(need / (r3 + 1.0)), -3, 6),
        slope_all * staying, lps - lpf,
        r3 / (r3prev + 1.0), slope4, math.log1p(max(d[-3:])),
        clip(math.log(max(proj_ratio(V, r3, slope_nz, drift, 7.0), 1e-6)), -6, 3),
        clip(r7 / need, 0, 5) * staying,
        clip((100000.0 - V) / max(r3, 1.0) / 60.0, 0, 3),
        V / 25000.0, math.log(need), slope7 * (V / 25000.0),
    ]


def phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def breakout_prob(feat):
    sl = WL[0]
    mr = WR[0]
    for j in range(len(feat)):
        zz = (feat[j] - MU[j]) / SD[j]
        sl += WL[j + 1] * zz
        mr += WR[j + 1] * zz
    pl = 1.0 / (1.0 + math.exp(-clip(sl, -30, 30)))
    pr = phi((mr - LOG100K) / SIGMA)
    return WLOG * pl + (1.0 - WLOG) * pr


def choose_list(probs, drift):
    if drift <= -0.017 or not probs:
        return []
    p_none = 1.0 / (1.0 + math.exp(clip(300.0 * (drift + 0.017), -30, 30)))
    rng = random.Random(777)
    rand = rng.random
    top = [g for g, _ in probs[:10]]
    lmax = len(top)
    exp_pts = [0.0] * 11
    sims = 0
    tries = 0
    wpref = WPREF
    w = W
    while sims < SIMS and tries < 20000:
        tries += 1
        brk = set()
        add = brk.add
        for gid, p in probs:
            if rand() < p:
                add(gid)
        if not brk:
            continue
        sims += 1
        nb = len(brk)
        if nb > 10:
            nb = 10
        earned = 0.0
        for L in range(0, lmax + 1):
            if L > 0 and top[L - 1] in brk:
                earned += w[L - 1]
            den = wpref[L if L > nb else nb]
            s = earned / den if den > 0 else 0.0
            exp_pts[L] += 2 * (s >= 0.2) + 2 * (s >= 0.4) + 2 * (s >= 0.6)
    best_l, best_v = 0, -1.0
    for L in range(0, lmax + 1):
        v = (p_none * (5.0 if L == 0 else 0.0)
             + (1.0 - p_none) * (exp_pts[L] / sims if sims else 0.0))
        if v > best_v + 1e-12:
            best_v, best_l = v, L
    return top[:best_l]


def answer_for(snap):
    games = snap.get("games") if isinstance(snap, dict) else None
    if not isinstance(games, list):
        return []
    drift = drift_of(games)
    probs = []
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        V = g.get("visits")
        if V is None:
            V = sum(g.get("daily_visits") or [])
        try:
            V = float(V)
        except (TypeError, ValueError):
            continue
        if V >= 25000:
            continue
        probs.append((gid, breakout_prob(features(g, drift))))
    probs.sort(key=lambda t: (-t[1], t[0]))
    return choose_list(probs, drift)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(out_dir, exist_ok=True)
    except OSError:
        pass
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        case = name[:-3]
        ranked = []
        try:
            with open(os.path.join(in_dir, name), "rb") as fh:
                snap = json.loads(fh.read().decode("utf-8-sig"))
            ranked = answer_for(snap)
        except Exception:
            ranked = []
        try:
            with open(os.path.join(out_dir, case + ".out"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    main()
