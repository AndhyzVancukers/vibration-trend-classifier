"""Vibration Trend Classification and Onset Estimation.

Reads one case (a JSON line with `timestamps` and `values`) from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes one JSON line with `label` and
`onset_time` to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log10 amplitude space, Python 3.13 standard library only):
  1. Split off low "floor" readings logged during inactive periods: the largest
     gap between sorted log-values, accepted only when the low cluster is small,
     sits near the global minimum and lies well below the active median.
  2. Drop isolated single-reading glitches (a point far from both neighbours
     while the neighbours agree).
  3. Rules A/B for insufficient_data: fewer than 15 active readings, or the
     active span under 14 days.
  4. Scan for a departure from the local baseline (previous 12 active readings,
     median-of-3 smoothed series). Each candidate is validated: the elevation
     must appear right after the candidate and persist, and it must not be a
     recurring-level switch (big alternating jumps) or a restart transient.
  5. Classify the post-onset shape: a drop back toward the baseline is a spike;
     a level that keeps climbing through the post quartiles is a sustained
     rise; anything else that stays up is a step. A change that fails the
     confirmation counts (6 pre-onset readings spanning 10 days, 7 post-onset
     spanning 14 days) is insufficient_data instead.
  6. Onset: for steps and spikes the split inside a +-15 day window that
     minimises the two-mean squared error; for rises a walk back from the end
     of the series to the last reading still at baseline level.
"""
import json
import math
import os
import statistics
from pathlib import Path


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def smed(xs, cap=400):
    """Median of xs, sampled down to at most cap elements (speed on big series)."""
    if not xs:
        return float("nan")
    if len(xs) > cap:
        step = len(xs) / cap
        xs = [xs[int(j * step)] for j in range(cap)]
    return statistics.median(xs)


def mad(xs, c=None):
    if not xs:
        return 0.0
    c = med(xs) if c is None else c
    return med([abs(x - c) for x in xs])


def split_floor(v):
    """Return the indices of active readings, dropping low floor readings."""
    n = len(v)
    lv = sorted(math.log10(max(x, 1e-12)) for x in v)
    if n < 4:
        return list(range(n))
    gaps = []
    for i in range(min(n - 1, int(n * 0.9))):
        gaps.append((lv[i + 1] - lv[i], i))
    gaps.sort(reverse=True)
    for g, i in gaps:
        if g < 0.15:
            break
        low, high = lv[: i + 1], lv[i + 1:]
        cap = 0.9 if g >= 0.5 else 0.7
        if len(low) < 0.03 * n or len(low) > cap * n:
            continue
        if med(low) - lv[0] > 0.4:
            continue
        if low[-1] > med(high) - math.log10(1.0 / 0.6):
            continue
        thr = (lv[i] + lv[i + 1]) / 2.0
        return [k for k, x in enumerate(v) if math.log10(max(x, 1e-12)) > thr]
    return list(range(n))


def deglitch(y):
    """Drop isolated single-point spikes; neighbours must agree with each other."""
    n = len(y)
    if n < 5:
        return list(range(n))
    keep = []
    for i in range(n):
        lo = y[i - 1] if i > 0 else y[i]
        hi = y[i + 1] if i < n - 1 else y[i]
        if min(abs(y[i] - lo), abs(y[i] - hi)) > 0.35 and abs(lo - hi) < 0.2:
            continue
        keep.append(i)
    return keep


def smooth3(y):
    n = len(y)
    out = []
    for i in range(n):
        a = y[i - 1] if i > 0 else y[i]
        b = y[i]
        c = y[i + 1] if i < n - 1 else y[i]
        out.append(med([a, b, c]))
    return out


def shape_stats(ct, cy, k, noise):
    pre, post = cy[:k], cy[k:]
    pn = len(post)
    q = max(3, min(8, pn // 4))
    early, late = post[:q], post[-q:]
    qs = []
    for s in range(4):
        seg = post[s * pn // 4: (s + 1) * pn // 4] or post[-1:]
        qs.append(smed(seg))
    incs = [qs[s + 1] - qs[s] for s in range(3)]
    t0 = ct[k]
    loc = [cy[j] for j in range(k, len(cy)) if 7 <= ct[j] - t0 <= 21]
    pre_med = smed(pre)
    d2loc = (smed(loc) - pre_med) if len(loc) >= 3 else float("nan")
    near = [cy[j] for j in range(k, len(cy)) if ct[j] - t0 <= 7]
    dnear = (smed(near) - pre_med) if len(near) >= 3 else float("nan")
    return dict(
        d1=med(early) - pre_med, d2=med(late) - pre_med,
        d3=med(late) - med(early), d2loc=d2loc, dnear=dnear, noise=noise,
        incs=incs,
        pre_n=k, post_n=pn,
        pre_span=ct[k - 1] - ct[0] if k > 0 else 0.0,
        post_span=ct[-1] - ct[k],
    )


def classify_shape(st):
    """Return the change label, or None if the candidate is not a real change."""
    d1, d2, d3 = st["d1"], st["d2"], st["d3"]
    if d3 < -0.10:
        # Spike-shaped: a real elevation that returns near the baseline.
        if d1 > 0.10 and -0.05 < d2 < 0.20:
            return "spike_recovery"
        return None
    incs = st["incs"]
    nbig = sum(1 for x in incs if x > 0.04)
    if d3 > 0.10 and (nbig >= 2 or incs[2] > 0.05):
        return "sustained_rise"
    return "step_stable"


def local_step_onset(ct, cy, i, half=15.0):
    """Onset of a step/spike: split in [ct[i]-half, ct[i]+half] minimising two-mean SSE."""
    lo_t, hi_t = ct[i] - half, ct[i] + half
    idx = [j for j in range(len(cy)) if lo_t <= ct[j] <= hi_t]
    if len(idx) < 6:
        return (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[i]
    sub_t = [ct[j] for j in idx]
    sub_y = [cy[j] for j in idx]
    s = [0.0]
    s2 = [0.0]
    for x in sub_y:
        s.append(s[-1] + x)
        s2.append(s2[-1] + x * x)
    n = len(sub_y)
    best = (float("inf"), None)
    for m in range(3, n - 2):
        sse1 = s2[m] - s[m] * s[m] / m
        sse2 = (s2[n] - s2[m]) - (s[n] - s[m]) ** 2 / (n - m)
        if sse1 + sse2 < best[0]:
            best = (sse1 + sse2, m)
    if best[1] is None:
        return (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[i]
    m = best[1]
    return (sub_t[m - 1] + sub_t[m]) / 2.0


def walkback_onset(ct, sm, i):
    """Onset of a rise: walk back from the end to the last baseline-level reading."""
    cand_t = ct[i]
    pre = [(ct[j], sm[j]) for j in range(i) if ct[j] <= cand_t - 7]
    if len(pre) < 5:
        pre = [(ct[j], sm[j]) for j in range(i)]
    if not pre:
        return (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[i]
    vals = sorted(p[1] for p in pre)
    base = vals[int(0.7 * (len(vals) - 1))]
    thr = base + 0.04
    n = len(sm)
    for j in range(n - 1, 0, -1):
        if sm[j] <= thr:
            ok = True
            for jj in (j - 1, j - 2):
                if jj >= 0 and sm[jj] > thr + 0.05:
                    ok = False
                    break
            if ok:
                if j + 1 < n:
                    return (ct[j] + ct[j + 1]) / 2.0
                return ct[j]
    return (ct[i - 1] + ct[i]) / 2.0 if i > 0 else ct[i]


def best_split(y):
    n = len(y)
    s = [0.0]
    for x in y:
        s.append(s[-1] + x)
    best = (0.0, -1)
    for k in range(6, n - 6):
        m1 = s[k] / k
        m2 = (s[n] - s[k]) / (n - k)
        if abs(m2 - m1) > abs(best[0]):
            best = (m2 - m1, k)
    return best


def classify(t, v):
    if len(t) != len(v) or len(t) < 4:
        return "insufficient_data", None
    act = split_floor(v)
    if len(act) < 15:
        return "insufficient_data", None
    at = [t[k] for k in act]
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    y = [math.log10(max(v[k], 1e-12)) for k in act]
    keep = deglitch(y)
    ct = [at[k] for k in keep]
    cy = [y[k] for k in keep]
    n = len(cy)
    sm = smooth3(cy)
    diffs = [cy[j + 1] - cy[j] for j in range(n - 1)]
    noise = med([abs(x) for x in diffs]) if diffs else 0.02
    cands = []
    for i in range(6, n - 2):
        pre = cy[max(0, i - 12): i]
        if len(pre) < 6:
            continue
        pm = med(pre)
        delta = max(0.045, 0.6 * (max(pre) - min(pre)))
        if sm[i] > pm + delta:
            nxt = cy[i: i + 5]
            if len(nxt) >= 3 and med(nxt) > pm + delta * 0.7:
                if not cands or ct[i] - ct[cands[-1]] > 2.0:
                    cands.append(i)
    unconfirmed = False
    for i in cands:
        st = shape_stats(ct, cy, i, noise)
        if st["pre_n"] < 6 or st["pre_span"] < 10:
            continue
        # A recurring operating level switching back and forth is not a change.
        ep = cy[i: i + 10]
        ed = [ep[j + 1] - ep[j] for j in range(len(ep) - 1)]
        big_alt = sum(1 for j in range(len(ed) - 1)
                      if ed[j] * ed[j + 1] < 0 and abs(ed[j]) > 0.08 and abs(ed[j + 1]) > 0.08)
        if big_alt >= 2:
            continue
        preL = med(cy[max(0, i - 25): i])
        madL = mad(cy[max(0, i - 25): i], preL)
        post5 = med(cy[i: i + 5])
        nz = st["noise"]
        early_ok = st["d1"] >= max(0.05, 2.0 * nz)
        abrupt_ok = (post5 - preL) >= max(0.06, 1.5 * madL)
        d2loc = st["d2loc"]
        late_ok = (not math.isnan(d2loc)) and d2loc >= max(0.05, 2.0 * nz)
        if not (early_ok and (abrupt_ok or late_ok)):
            # Gradual-rise path: near plus late elevation with a rising shape.
            dn = st["dnear"]
            if not (late_ok and (not math.isnan(dn)) and dn >= max(0.03, 1.0 * nz)
                    and st["d2"] >= max(0.08, 2.0 * nz) and st["d3"] > 0.08):
                continue
        lab = classify_shape(st)
        if lab is None:
            continue
        if st["post_n"] < 7 or st["post_span"] < 14:
            unconfirmed = True
            continue
        if lab == "sustained_rise":
            onset = walkback_onset(ct, sm, i)
        else:
            onset = local_step_onset(ct, cy, i)
        return lab, onset
    shift, k = best_split(cy)
    if k > 0 and abs(shift) > 0.08:
        st = shape_stats(ct, cy, k, noise)
        ep = cy[k: k + 10]
        ed = [ep[j + 1] - ep[j] for j in range(len(ep) - 1)]
        big_alt = sum(1 for j in range(len(ed) - 1)
                      if ed[j] * ed[j + 1] < 0 and abs(ed[j]) > 0.08 and abs(ed[j + 1]) > 0.08)
        lab = classify_shape(st)
        if lab is not None and big_alt < 2 and max(st["d1"], st["d2"]) >= max(0.05, 2.0 * st["noise"]):
            if st["post_n"] < 7 or st["post_span"] < 14 or st["pre_n"] < 6 or st["pre_span"] < 10:
                unconfirmed = True
            else:
                if lab == "sustained_rise":
                    onset = walkback_onset(ct, sm, k)
                else:
                    onset = local_step_onset(ct, cy, k)
                return lab, onset
    if unconfirmed:
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    in_files = sorted(in_dir.glob("*.in"))
    for in_file in in_files:
        try:
            data = json.loads(in_file.read_text(encoding="utf-8"))
            t = [float(x) for x in data["timestamps"]]
            v = [float(x) for x in data["values"]]
            label, onset = classify(t, v)
            if onset is not None:
                onset = min(max(onset, t[0]), t[-1])
        except Exception:
            label, onset = "no_change", None
        out_file = out_dir / (in_file.stem + ".out")
        out_file.write_text(
            json.dumps({"label": label, "onset_time": onset}) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
