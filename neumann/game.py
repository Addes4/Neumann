"""Decision model: under which verifier settings does cheating on the memory challenge not pay, and what does it cost?

    python -m neumann.game results/latest.json results/<h100 run>.json [--challenges-per-day 1440 ...]

Reads only saved results. Every number is either measured (from the results file, through report.annotate, so the
honest edge, attack set and mask screen are the README's) or one of the CLI-settable assumptions in ASSUMPTIONS.

The game, per measured point (GPU, state, chains C, chain length L, mask rounds R) and timing uncertainty u:

  deadline       D = honest edge + u (compute time). honest edge = report.honest_edge (p99 when n >= 100). The verifier
                 must add u for the honest prover's sake, so the honest late rate stays at its rate at the edge (~1%),
                 while the cheater can use all of u.
  miss rate      q = share of an attack's timed runs slower than D, from the raw per-challenge samples in the results
                 file (fallback: a CDF interpolated through the stored quantiles, labelled). Statistics favour the cheater:
                 the cheat's miss rate is its one-sided lower confidence bound, the honest late rate its upper bound.
  the cheater    keeps the attack's GPU memory freed. On each challenge it sends the correct answer if ready by D
                 (indistinguishable from honest: audits recompute the same y). On a miss it either
                   (late)  sends the correct answer late. Only timing can see it: late rate q vs honest late rate q_h.
                           The verifier's test flags after n* challenges (one-sided binomial test, normal approximation,
                           false-alarm rate per test, power). Deterred if the gain over n* challenges <= penalty.
                   (guess) sends a guess on time. A wrong 64-bit answer is caught when that challenge is audited
                           (prob. p each). Caught per challenge with prob p*q; deterred if gain / (p*q) <= penalty,
                           i.e. p >= p_need = rho*f/q, with rho = gain per challenge / penalty.
                 An attack pays unless both paths are deterred. q = 0 means invisible: it pays at any positive gain.
                 Always guessing (no state at all, f = 1, q = 1) is included as an attack in every point.
  gain           proportional to the memory freed: gain per challenge = f * (gain/penalty ratio per day) / challenges per
                 day, as a fraction of the penalty.
  u*             smallest u at which some tested attack pays; below it no tested attack does. Exact: the payoff only
                 changes where D crosses a sample, so every crossing is evaluated.
  costs          prover: share of GPU time answering challenges (N x honest median). Verifier: audits per day at the
                 audit rate needed to deter every guessing path. Masked state: does mask generation keep up with
                 memory bandwidth (mask_vs_hbm >= 1, as in report.mask_windows).

Measured attacks give upper bounds on the best attack's cost, not guarantees: a better cheater may be faster. Every
verdict holds for the attacks we tested, under these assumptions.
"""

import argparse
import copy
import json
import math
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np

from neumann import report

ASSUMPTIONS = dict(
    challenges_per_day=1440,
    gain_penalty_ratio=0.01,
    max_audit_rate=0.01,
    false_alarm_rate=1e-3,
    detection_power=0.9,
    confidence=0.95,
    headline_mask_rounds=1,
    u_report_ms=[0.0, 0.05, 0.1, 0.25, report.RTT_MS, 1.0],
)
ASSUMPTION_TEXT = dict(
    challenges_per_day="random challenges the verifier sends each prover GPU per day",
    gain_penalty_ratio="value to the cheater of freeing ALL of the state's GPU memory for one day, divided by the "
                       "penalty when caught (gain is assumed proportional to the share of memory freed)",
    max_audit_rate="largest share of answers the verifier is willing to recompute",
    false_alarm_rate="probability that the timing test flags an honest prover, per test",
    detection_power="probability that the timing test flags a late cheater within n* challenges",
    confidence="one-sided confidence for the cheater-favourable bounds on miss and late rates",
    headline_mask_rounds="mask rounds R used for the masked headline",
    u_report_ms="timing uncertainties tabulated per point (u* is computed exactly, not on this grid)",
)
GUESS = "always_guess"
INFERRED = "partial_offload"  # reads stored bytes as they are, so it works on masked state unchanged
STATE_NAME = {"kv": "KV cache", "weights": "weights"}


# ---------------------------------------------------------------- statistics

def _binom_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def _bisect(f, lo=0.0, hi=1.0, it=60):
    """Root of a function decreasing in p: f(lo) > 0 > f(hi)."""
    for _ in range(it):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return (lo + hi) / 2


@lru_cache(maxsize=None)
def rate_lower(k, n, confidence):
    """Clopper-Pearson one-sided lower bound on a rate seen k times in n."""
    if k <= 0:
        return 0.0
    alpha = 1 - confidence
    return _bisect(lambda p: alpha - (1 - _binom_cdf(k - 1, n, p)))


@lru_cache(maxsize=None)
def rate_upper(k, n, confidence):
    """Clopper-Pearson one-sided upper bound on a rate seen k times in n."""
    if k >= n:
        return 1.0
    alpha = 1 - confidence
    return _bisect(lambda p: _binom_cdf(k, n, p) - alpha)


def challenges_to_detect(q_cheat, q_honest, false_alarm, power):
    """Challenges a one-sided late-count test needs to tell rate q_cheat from q_honest (normal approximation)."""
    if q_cheat <= q_honest:
        return math.inf
    za, zb = NormalDist().inv_cdf(1 - false_alarm), NormalDist().inv_cdf(power)
    s = za * math.sqrt(q_honest * (1 - q_honest)) + zb * math.sqrt(q_cheat * (1 - q_cheat))
    return max(1, math.ceil((s / (q_cheat - q_honest)) ** 2))


def response_times(r):
    """Raw per-challenge response times, or a CDF interpolated through the stored quantiles if samples are absent."""
    samples = r.get("samples")
    if samples:
        return np.sort([s["response_ms"] for s in samples]), "samples"
    t = r["timing_ms"]
    pts = [(p, t[k]) for p, k in ((0, "min"), (.01, "p1"), (.05, "p5"), (.5, "median"), (.95, "p95"), (.99, "p99"),
                                  (1, "max")) if t.get(k) is not None]
    ps, vs = zip(*pts)
    n = int(t["n"])
    return np.sort(np.interp((np.arange(n) + 0.5) / n, ps, np.maximum.accumulate(vs))), "quantiles"


# ---------------------------------------------------------------- the game

def _per_challenge_ratio(a):
    return a["gain_penalty_ratio"] / a["challenges_per_day"]


def attack_outcome(times, freed, deadline, q_honest, a):
    """How one attack fares at one deadline. times=None is the always-guess attack."""
    rho = _per_challenge_ratio(a) * freed
    if times is None:
        late, n, q = 1, 1, 1.0
    else:
        late, n = int(np.sum(times > deadline)), len(times)
        q = rate_lower(late, n, a["confidence"])
    p_need = rho / q if q > 0 else math.inf
    guess_deterred = p_need <= a["max_audit_rate"]
    if times is None:
        n_detect, late_deterred = math.inf, True  # nothing to answer late with
    else:
        n_detect = challenges_to_detect(q, q_honest, a["false_alarm_rate"], a["detection_power"])
        late_deterred = n_detect * rho <= 1
    pays = not (guess_deterred and late_deterred)
    path = None
    if pays:
        path = "invisible" if q == 0 else ("late" if not late_deterred else "guess")
    return dict(late=late, runs=n, miss_rate_lower=q, audit_rate_needed=p_need, challenges_to_detect_late=n_detect,
                pays=pays, path=path)


def _attacks(provers, key, a, inferred_from=None, shift_ms=0.0):
    out = [dict(label=GUESS, freed=1.0, times=None, source="model", measured=True)]
    same = [r for r in provers if report._k(r) == key and r["method"] != "honest" and r["y_matches_honest"]
            and (r.get("gpu_mem_freed_bytes") or 0) > 0]  # the attack set of report.annotate's cheat budget
    for r in same:
        t, src = response_times(r)
        out.append(dict(label=report._label(r), freed=r["gpu_mem_freed_fraction"], times=t, source=src, measured=True,
                        gpu_uuid=r.get("gpu_uuid")))
    for r in inferred_from or []:
        t, src = response_times(r)
        out.append(dict(label=report._label(r) + " (inferred)", freed=r["gpu_mem_freed_fraction"], times=t + shift_ms,
                        source=src, measured=False))
    return out


def evaluate(attacks, edge, q_honest, u, a):
    """Best response of the cheater at timing uncertainty u."""
    rows = [(atk, attack_outcome(atk["times"], atk["freed"], edge + u, q_honest, a)) for atk in attacks]
    paying = [(atk, o) for atk, o in rows if o["pays"]]
    best = max(paying, key=lambda x: x[0]["freed"], default=None)
    p_need = max(o["audit_rate_needed"] for _, o in rows)
    return dict(u_ms=u, deadline_ms=edge + u, cheating_pays=bool(paying),
                max_freed_fraction=best[0]["freed"] if best else 0.0,
                by=best[0]["label"] if best else None, path=best[1]["path"] if best else None,
                by_gpu_uuid=best[0].get("gpu_uuid") if best else None,
                paying_attacks=sorted({atk["label"] for atk, _ in paying}),
                audit_rate_needed=p_need if not paying else None)


def breakpoints(attacks, edge):
    us = {0.0}
    for atk in attacks:
        if atk["times"] is not None:
            us.update(float(t - edge) for t in atk["times"] if t >= edge)
    return sorted(us)


def solve(attacks, edge, q_honest, a):
    """u* and the freed-memory curve over every sample crossing."""
    curve = [evaluate(attacks, edge, q_honest, u, a) for u in breakpoints(attacks, edge)]
    first = next((c for c in curve if c["cheating_pays"]), None)
    return dict(u_star_ms=first["u_ms"] if first else None, pays_at_zero=curve[0]["cheating_pays"],
                first_paying=dict(by=first["by"], path=first["path"], freed_fraction=first["max_freed_fraction"],
                                  gpu_uuid=first["by_gpu_uuid"])
                if first else None,
                curve=_steps(curve))


def _steps(curve):
    """Keep only the uncertainties where the freed-memory curve changes (it is a step function)."""
    out = []
    for c in curve:
        if not out or (c["max_freed_fraction"], c["by"]) != (out[-1]["max_freed_fraction"], out[-1]["by"]):
            out.append(dict(u_ms=c["u_ms"], max_freed_fraction=c["max_freed_fraction"], by=c["by"]))
    return out


def analyse(res, a=ASSUMPTIONS):
    """One results file -> the game's per-point table, headline and verdict lines."""
    res = report.annotate(copy.deepcopy(res))
    an = res["analysis"]
    gpu, run_id = res["env"].get("gpu", "?"), res["run_id"]
    if an.get("blocked"):
        return dict(run_id=run_id, gpu=gpu, blocked=True, reason=an["reason"], points=[], headline=[],
                    verdicts=[f"{gpu}: analysis blocked ({an['reason']})"])
    provers = [r for r in res["records"] if r["method"] not in report.NOT_PROVERS]
    honest = {(*report._k(r), r["stride"]): r for r in report.honest_records(provers)}
    thr = {(r["state_kind"], r["mask_rounds"]): r for r in res["records"] if r["method"] == "mask_throughput"}
    windows = {(w["state_kind"], w["chains"], w["chain_length"], w["mask_rounds"]): w for w in an["windows"]}
    partial_L = res["config"].get("partial_length")
    N = a["challenges_per_day"]
    points = []
    for key, w in sorted(windows.items(), key=lambda kv: str(kv[0])):
        state, C, L, R = key
        h = honest[(*key, w["honest_edge_stride"])]
        edge = w["honest_edge_ms"]
        ht, hsrc = response_times(h)
        k_h = int(np.sum(ht > edge))
        q_h = rate_upper(k_h, len(ht), a["confidence"])
        attacks = _attacks(provers, key, a)
        if len(attacks) == 1:
            continue  # no memory-freeing attack measured here
        sol = solve(attacks, edge, q_h, a)
        at_u = [evaluate(attacks, edge, q_h, u, a) for u in a["u_report_ms"]]
        p_need0 = at_u[0]["audit_rate_needed"]
        point = dict(
            state_kind=state, chains=C, chain_length=L, mask_rounds=R, regime=w.get("regime"),
            honest_median_ms=w["honest_median_ms"], honest_edge_ms=edge, honest_edge_stat=w["honest_edge_stat"],
            honest_runs=len(ht), honest_late_at_edge=k_h, honest_late_rate_upper=q_h, timing_source=hsrc,
            attacks_tested=sorted(x["label"] for x in attacks if x["times"] is not None),
            attack_timing_sources=sorted({x["source"] for x in attacks if x["times"] is not None}),
            partial_attacks_tested=any(x["label"].startswith("partial") for x in attacks),
            u_star_ms=sol["u_star_ms"], cheating_pays_at_zero_uncertainty=sol["pays_at_zero"],
            first_paying_attack=sol["first_paying"], at_u=at_u, curve=sol["curve"],
            honest_gpu_uuid=h.get("gpu_uuid"),
            cost=dict(prover_gpu_time_share=N * w["honest_median_ms"] / 86_400_000,
                      audit_rate_needed_at_u0=p_need0,
                      audits_per_day_at_u0=p_need0 * N if p_need0 is not None else None,
                      verifier_gpu_s_per_day_at_u0=p_need0 * N * w["honest_median_ms"] / 1e3
                      if p_need0 is not None else None),
        )
        if R:
            t = thr.get((state, R))
            v = t.get("mask_vs_hbm") if t else None
            point["cost"].update(mask_vs_hbm=v, mask_keeps_up=None if v is None else v >= 1)  # as report.mask_windows
            base = windows.get((state, C, L, 0))
            src = [r for r in provers if report._k(r) == (state, C, L, 0) and r["method"] == INFERRED
                   and r["y_matches_honest"] and (r.get("gpu_mem_freed_bytes") or 0) > 0]
            point["masked_offload"] = "measured" if point["partial_attacks_tested"] else "open: not measured"
            if base and src and not point["partial_attacks_tested"]:
                shift = w["honest_median_ms"] - base["honest_median_ms"]
                inf = solve(_attacks(provers, key, a, src, shift), edge, q_h, a)
                point["with_inferred_partial_offload"] = dict(
                    note=f"NOT MEASURED: unmasked {INFERRED} timings at the same C, L, shifted by the masked-unmasked "
                         f"honest median difference ({shift:+.4f} ms). Offload reads stored bytes as they are, so it "
                         f"is expected to work on masked state; it was not run on masked state.",
                    u_star_ms=inf["u_star_ms"], pays_at_zero=inf["pays_at_zero"],
                    first_paying_attack=inf["first_paying"], curve=inf["curve"])
        if L == partial_L and R in (0, a["headline_mask_rounds"]):
            point["sensitivity"] = _sensitivity(attacks, edge, ht, sol["u_star_ms"], a)
        point["fragile"] = fragility(point, res)
        point["partial_attack_coverage_note"] = (
            None if point["partial_attacks_tested"] or R else
            f"partial cheats were measured only at L = {partial_L}; this point's u* ignores them and overstates security")
        points.append(point)
    return dict(run_id=run_id, gpu=gpu, blocked=False, source=f"results/{run_id}.json",
                hardware_assumption=an["hardware_assumption"], sharded_note=_sharded_note(res),
                points=points, headline=_headline(points, gpu, a), verdicts=[])


DRIFT_SCREEN = 0.05  # illustrative cross-GPU drift screen as a share of the honest edge (docs/DRIFT_REVIEW.md)


def fragility(point, res):
    """Why a point's verdict is too fragile to state, or None. A verdict is withheld when the attack that sets it ran
    on a different physical GPU than the honest edge (sharded runs) and its margin (u*, or 0 if it pays at u = 0) is
    within the illustrative drift screen: then the sign of the result may be the GPUs' difference, not the cheat's."""
    f = point.get("first_paying_attack") or {}
    if not res.get("sharded") or not f.get("gpu_uuid") or f["gpu_uuid"] == point.get("honest_gpu_uuid"):
        return None
    margin = 0.0 if point["cheating_pays_at_zero_uncertainty"] else point["u_star_ms"]
    screen = DRIFT_SCREEN * point["honest_edge_ms"]
    if margin > screen:
        return None
    return (f"{f['by']} ran on a different physical GPU from the honest edge and its margin ({_ms(margin)}) is within "
            f"{DRIFT_SCREEN:.0%} of the honest edge ({_ms(screen)}): no verdict")


SENSITIVITY = [
    ("gain/penalty x10", dict(gain_penalty_ratio=10.0)),
    ("gain/penalty x100", dict(gain_penalty_ratio=100.0)),
    ("gain/penalty x0.1", dict(gain_penalty_ratio=0.1)),
    ("max audit rate x0.1", dict(max_audit_rate=0.1)),
    ("false alarm rate x0.001", dict(false_alarm_rate=1e-3)),
]


def _sensitivity(attacks, edge, honest_times, u_star, a):
    """u* when each assumption moves, plus the drift review's illustrative 5%-of-honest-edge screen."""
    k_h = int(np.sum(honest_times > edge))
    out = {}
    variants = [(name, {k: a[k] * f for k, f in change.items()}) for name, change in SENSITIVITY]
    variants.append(("confidence 0.5 (near point estimates)", dict(confidence=0.5)))
    for name, change in variants:
        b = dict(a, **change)
        out[name] = solve(attacks, edge, rate_upper(k_h, len(honest_times), b["confidence"]), b)["u_star_ms"]
    out["u* - 5% of honest edge (illustrative drift screen, docs/DRIFT_REVIEW.md; negative = pays at u = 0)"] = (
        None if u_star is None else u_star - 0.05 * edge)
    return out


def _sharded_note(res):
    if res.get("sharded"):
        return ("sharded run: the honest edge and each attack's samples come from different physical GPUs of the same "
                "model (see report analysis.honest_drift)")
    return None


def _headline(points, gpu, a):
    """Per state, regime and setting (unmasked, mask R = headline_mask_rounds), at the chain length where both the
    partial cheats and the masked attacks were measured."""
    R = a["headline_mask_rounds"]
    masked_L = {p["chain_length"] for p in points if p["mask_rounds"] == R}
    out = []
    for p in sorted(points, key=lambda p: (p["state_kind"], p["chains"], p["mask_rounds"])):
        if p["chain_length"] not in masked_L or p["mask_rounds"] not in (0, R):
            continue
        rtt = next((x for x in p["at_u"] if x["u_ms"] == report.RTT_MS), None)
        row = dict(gpu=gpu, state_kind=p["state_kind"], setting="unmasked" if p["mask_rounds"] == 0 else f"mask R={R}",
                   regime=p["regime"], chains=p["chains"], chain_length=p["chain_length"],
                   u_star_ms=p["u_star_ms"], pays_at_zero=p["cheating_pays_at_zero_uncertainty"],
                   first_paying_attack=p["first_paying_attack"],
                   freed_at_zero=p["at_u"][0]["max_freed_fraction"], freed_by_at_zero=p["at_u"][0]["by"],
                   freed_at_rtt=rtt["max_freed_fraction"] if rtt else None,
                   prover_gpu_time_share=p["cost"]["prover_gpu_time_share"],
                   audits_per_day_at_u0=p["cost"]["audits_per_day_at_u0"],
                   mask_vs_hbm=p["cost"].get("mask_vs_hbm"), mask_keeps_up=p["cost"].get("mask_keeps_up"),
                   u_star_sensitivity=p.get("sensitivity"), fragile=p.get("fragile"),
                   masked_offload=p.get("masked_offload"))
        inf = p.get("with_inferred_partial_offload")
        if inf:
            row["u_star_ms_with_inferred_partial_offload"] = inf["u_star_ms"]
        out.append(row)
    return out


# ---------------------------------------------------------------- words

def _ms(v):
    if v is None:
        return "–"
    return f"{v * 1000:.0f} µs" if v < 1 else f"{v:.2f} ms"


def _pct(f):
    return f"{100 * f:.0f}%" if f >= 0.1 else f"{100 * f:.1g}%"


def _state(s):
    return STATE_NAME.get(s, s)


def verdicts(run):
    if run["blocked"]:
        return run["verdicts"]
    lines = []
    for h in run["headline"]:
        where = (f"{run['gpu']}, {_state(h['state_kind'])}, {h['setting']}, {h['regime']} regime "
                 f"(C={h['chains']}, L={h['chain_length']})")
        if h.get("fragile"):
            lines.append(f"{where}: {h['fragile']}.")
            continue
        if h["pays_at_zero"]:
            s = (f"{where}: cheating pays even with exact timing: {h['freed_by_at_zero']} frees "
                 f"{_pct(h['freed_at_zero'])} of the state's GPU memory undetected.")
        else:
            f = h["first_paying_attack"]
            s = (f"{where}: no tested attack pays while timing uncertainty < {_ms(h['u_star_ms'])}; "
                 f"at and above it {f['by']} frees {_pct(f['freed_fraction'])} (path: {f['path']}).")
        if h["setting"] != "unmasked" and h.get("mask_vs_hbm") is None:
            s += " Mask throughput was not measured."
        elif h.get("mask_keeps_up") is not None:
            s += f" Mask generation runs at {h['mask_vs_hbm']:.2f}x memory bandwidth" + (
                "." if h["mask_keeps_up"] else ", so it would slow honest use.")
        if "u_star_ms_with_inferred_partial_offload" in h:
            s += (f" If partial offload of masked state (untested; inferred) is counted, u* = "
                  f"{_ms(h['u_star_ms_with_inferred_partial_offload'])}.")
        lines.append(s + " For the attacks we tested, under the stated assumptions.")
    return lines


def _span(values):
    lo, hi = _ms(min(values)), _ms(max(values))
    if lo == hi:
        return lo
    if lo.split()[-1] == hi.split()[-1]:
        return f"{lo.split()[0]}–{hi}"
    return f"{lo}–{hi}"


ECONOMIC = ("gain/penalty", "max audit rate", "false alarm")


def economic_spread(runs):
    """Largest change in u* (ms) when an economic assumption moves (gain/penalty, audit budget, false-alarm rate)."""
    diffs = [abs(v - h["u_star_ms"]) for r in runs if not r["blocked"] for h in r["headline"]
             for k, v in (h.get("u_star_sensitivity") or {}).items()
             if k.startswith(ECONOMIC) and v is not None and h["u_star_ms"] is not None]
    return max(diffs) if diffs else None


def slide_summary(runs, a):
    """At most 10 plain-English lines, every number from the runs."""
    ok = [r for r in runs if not r["blocked"]]
    R = a["headline_mask_rounds"]
    Ls = sorted({h["chain_length"] for r in ok for h in r["headline"]})
    lens = ", ".join(f"L = {x:,}" for x in Ls)
    lines = [f"u* = smallest timing uncertainty at which a tested attack pays (deadline = honest p99 + u). "
             f"All at chain length {lens}, where partial and masked attacks were measured."]
    regimes = sorted({h["regime"] for r in ok for h in r["headline"]}, key=lambda g: g != "latency")
    for setting, label in (("unmasked", "Unmasked"), (f"mask R={R}", f"Masked (R={R})")):
        for regime in regimes:
            parts = []
            for r in ok:
                hs = [h for h in r["headline"] if h["setting"] == setting and h["regime"] == regime]
                if not hs:
                    continue
                gpu = r["gpu"].replace("NVIDIA ", "").replace(" 80GB HBM3", "")
                if any(h.get("fragile") for h in hs):
                    parts.append(f"{gpu} no verdict (the deciding cheat ran on another physical GPU, within drift)")
                    hs = [h for h in hs if not h.get("fragile")]
                    if not hs:
                        continue
                if all(h["pays_at_zero"] for h in hs):
                    parts.append(f"{gpu} pays even with perfect timing "
                                 f"({_pct(max(h['freed_at_zero'] for h in hs))} freed undetected)")
                else:
                    parts.append(f"{gpu} safe if timing uncertainty < {_span([h['u_star_ms'] for h in hs])}")
            if parts:
                size = "short" if regime == "latency" else "large"
                lines.append(f"{label}, {size} challenges ({regime} regime, {lens}): " + "; ".join(parts) + ".")
    inferred, inferred_gpus = [], set()
    for regime in regimes:
        rows = [(r, h) for r in ok for h in r["headline"]
                if h["regime"] == regime and h.get("u_star_ms_with_inferred_partial_offload") is not None
                and h.get("masked_offload") != "measured"]
        if rows:
            inferred.append(f"{_span([h['u_star_ms_with_inferred_partial_offload'] for _, h in rows])} "
                            f"({'short' if regime == 'latency' else 'large'})")
            inferred_gpus |= {_gpu_short(r["gpu"]) for r, _ in rows}
    measured_gpus = sorted({_gpu_short(r["gpu"]) for r in ok for h in r["headline"]
                            if h.get("masked_offload") == "measured"})
    if measured_gpus:
        lines.append(f"Partial offload of masked state: MEASURED on {', '.join(measured_gpus)}, and included in the "
                     "masked u* above.")
    if inferred:
        lines.append(f"In the {', '.join(sorted(inferred_gpus))} runs that did not measure it, partial offload of masked "
                     "state is ESTIMATED from unmasked runs, which would cut masked u* there to "
                     + " / ".join(inferred) + ".")
    spread = economic_spread(ok)
    if spread is not None:
        lines.insert(0, f"Timing decides, not economics: u* ({lens}) "
                     + ("does not change at all" if spread == 0 else f"moves by at most {_ms(spread)}")
                     + " when the economic inputs of the old decision model move 0.1x–100x.")
    masked = [h for r in ok for h in r["headline"] if h.get("mask_vs_hbm") is not None]
    shares = [h["prover_gpu_time_share"] for r in ok for h in r["headline"]]
    if masked and shares:
        lo = min(h["mask_vs_hbm"] for h in masked)
        mask = (f"the R={R} mask keeps up with memory bandwidth (≥{lo:.1f}x)" if lo >= 1 else
                f"the R={R} mask is slower than memory bandwidth (lowest {lo:.2f}x)")
        lines.append(f"Cost to the honest prover ({lens}): challenges take ≤{max(shares):.2%} of GPU time; {mask}.")
    lines.append("Measured attacks bound the best attack's cost from above; a faster cheater may exist. "
                 "Verdicts hold for the attacks we tested.")
    return lines[:10]


# ---------------------------------------------------------------- plot

COLORS = dict(unmasked="#f47230", masked="#257de0", inferred="#666666")  # dataviz reference palette slots 2, 1
PLOT_STATE = "kv"


def plot(runs, path, a=ASSUMPTIONS):
    """Rows: GPUs. Columns: regime. KV cache drawn; weights' u* written in each panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in runs if not r["blocked"] and r["headline"]]
    if not ok:
        return None
    R = a["headline_mask_rounds"]
    regimes = sorted({h["regime"] for r in ok for h in r["headline"]}, key=lambda g: g != "latency")
    fig, axes = plt.subplots(len(ok), len(regimes), figsize=(6.4 * len(regimes), 3.4 * len(ok) + 1.4),
                             squeeze=False)
    for i, run in enumerate(ok):
        pts = {(p["state_kind"], p["chains"], p["chain_length"], p["mask_rounds"]): p for p in run["points"]}
        state = PLOT_STATE if any(h["state_kind"] == PLOT_STATE for h in run["headline"]) else run["headline"][0]["state_kind"]
        for j, regime in enumerate(regimes):
            ax = axes[i][j]
            hs = [h for h in run["headline"] if h["regime"] == regime]
            if not hs:  # a run that measured only one regime (e.g. a targeted dense grid)
                ax.axis("off")
                continue
            mine = [h for h in hs if h["state_kind"] == state]
            stars = [h["u_star_ms"] or 0 for h in hs] + [h.get("u_star_ms_with_inferred_partial_offload") or 0 for h in hs]
            umax = max(0.25, 1.6 * max(stars))
            for h in sorted(mine, key=lambda h: h["setting"]):
                masked = h["setting"] != "unmasked"
                p = pts[(state, h["chains"], h["chain_length"], R if masked else 0)]
                series = [("masked" if masked else "unmasked", p["curve"], p["u_star_ms"],
                           f"masked, R={R}" if masked else "unmasked")]
                if masked and p.get("with_inferred_partial_offload"):
                    inf = p["with_inferred_partial_offload"]
                    series.append(("inferred", inf["curve"], None, "masked + 1% offload (not measured, estimated)"))
                for kind, curve, ustar, label in series:
                    x = [c["u_ms"] for c in curve if c["u_ms"] <= umax] + [umax]
                    y = [100 * c["max_freed_fraction"] for c in curve if c["u_ms"] <= umax]
                    y.append(y[-1])
                    ax.step(x, y, where="post", color=COLORS[kind], lw=1.4 if kind == "inferred" else 2.2,
                            ls="--" if kind == "inferred" else "-", label=label, zorder=2 if kind == "inferred" else 3)
                    if ustar is not None:
                        ax.axvline(ustar, color=COLORS[kind], ls=":", lw=1.3)
                        txt = (f"{label}: pays at any u" if ustar == 0 else f"{label}: u* = {_ms(ustar)}")
                        if kind != "inferred" and h.get("fragile"):
                            txt = f"{label}: no verdict (cross-GPU drift)"
                        left = not masked and ustar > 0.35 * umax  # keep the two labels apart
                        ax.annotate(txt, (ustar, 40 if masked else 70), xytext=(-5 if left else 5, 0),
                                    textcoords="offset points", ha="right" if left else "left",
                                    color="#191919", fontsize=9, va="center")
            others = sorted((h for h in hs if h["state_kind"] != state), key=lambda h: h["setting"] != "unmasked")
            note = ("\nweights: " + ", ".join(
                f"{h['setting'].replace('mask ', 'masked ')} u* = "
                + ("0 (pays at any u)" if h["pays_at_zero"] else _ms(h["u_star_ms"])) for h in others)) if others else ""
            ax.set_xlim(0, umax)
            ax.set_yscale("symlog", linthresh=1, linscale=0.6)
            ax.set_ylim(0, 130)
            ax.set_yticks([0, 1, 10, 25, 100])
            ax.set_yticklabels(["0", "1%", "10%", "25%", "100%"])
            ax.set_xlabel("timing uncertainty u, ms (deadline = honest p99 + u)")
            ax.set_ylabel("GPU memory a cheater frees\nwithout being caught (% of state)")
            ax.set_title(f"{run['gpu']} · {_state(state)} · {regime} regime (C={mine[0]['chains']}, "
                         f"L={mine[0]['chain_length']})" + note, fontsize=10.5)
            ax.grid(True, alpha=0.25)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    seen = {}
    for ax in axes.flat:
        for hnd, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab, hnd)
    order = sorted(seen, key=lambda lab: (not lab.startswith("unmasked"), "inferred" in lab))
    fig.legend([seen[k] for k in order], order, loc="upper right", fontsize=9, frameon=False, ncol=3,
               bbox_to_anchor=(0.995, 0.975))
    fig.suptitle("Memory a cheater can free undetected vs timing uncertainty", x=0.01, y=0.985, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.01, 0.008,
             f"Tested attacks only; measured attacks bound the best attack's cost from above. u* = smallest timing "
             f"uncertainty at which some tested attack pays (it does not depend on the economic inputs).\n"
             f"Sources: " + ", ".join(f"results/{r['run_id']}.json" for r in ok), fontsize=7, color="#666666")
    fig.tight_layout(rect=(0, 0.045, 1, 0.93))
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return Path(path)


# ---------------------------------------------------------------- output

def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.generic):
        return _clean(v.item())
    return v


def document(runs, a, summary_lines=None):
    return _clean(dict(
        what="Decision model over measured memory-challenge results: when cheating does not pay, and its cost",
        model=__doc__.split("The game,")[1].split("Measured attacks give")[0].strip(),
        caveat="Measured attacks give upper bounds on the best attack's cost, not guarantees: a better cheater may be "
               "faster. Verdicts hold for the attacks we tested, under these assumptions.",
        assumptions={k: dict(value=v, meaning=ASSUMPTION_TEXT[k]) for k, v in a.items()},
        runs=runs, summary=summary_lines or []))


# Single-GPU dense grids that the cross-GPU replicates (results/masked-partial-replicates/) supersede: they measured KV
# and weights on different machines, and one had a burst of host-side interference. See docs/masked-partial-report.md.
SUPERSEDED = {"20261205_H100_masked-partial-dense-bandwidth.json", "20261205_H100_masked-partial-dense-latency.json"}


def discover(folder="results"):
    """Default inputs: the newest full (sharded) T4 and H100 runs, and any results file that holds a partial offload
    of masked state (the measurement that settles the masked claim), newest first. Picked by file name, so it does
    not matter which run results/latest.json points at; latest.json is used only if no full run is found."""
    folder = Path(folder)
    files = [p for p in folder.glob("*.json") if not p.name.startswith("game_") and p.name != "latest.json"]
    files.sort(key=lambda p: p.name, reverse=True)
    def whole_sweep(p):  # a complete sweep of every shard, not a repair or a restricted (--only) re-run
        try:
            res = json.loads(p.read_text())
        except (OSError, ValueError):
            return False
        manifest = res.get("sweep_manifest") or {}
        return bool(res.get("sharded", {}).get("complete")) and manifest.get("only") == "" and not res.get("quick")

    full = [p for p in files if "_sharded" in p.name and "quick" not in p.name]
    out = [pick for gpu in ("Tesla-T4", "H100")
           for pick in [next((p for p in full if gpu in p.name and whole_sweep(p)), None)] if pick]
    if not out and (folder / "latest.json").exists():
        out = [folder / "latest.json"]
    for p in files:
        if p in out or p.name in SUPERSEDED:
            continue
        try:
            res = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if any(r.get("method") == INFERRED and (r.get("mask_rounds") or 0) > 0 for r in res.get("records", [])):
            out.append(p)
    return out


README_MARKERS = ("<!-- GAME:SUMMARY -->", "<!-- /GAME:SUMMARY -->")
MASKED_MARKERS = ("<!-- GAME:MASKED -->", "<!-- /GAME:MASKED -->")


def _fill(text, markers, body):
    start, end = markers
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    return head + start + "\n" + body + "\n" + end + tail


def fill_readme(path, printout, masked=None):
    text = _fill(path.read_text(), README_MARKERS, "```\n" + "\n".join(printout) + "\n```")
    if masked is not None and MASKED_MARKERS[0] in text:
        text = _fill(text, MASKED_MARKERS, masked)
    path.write_text(text)


def _gpu_short(gpu):
    return gpu.replace("NVIDIA ", "").replace(" 80GB HBM3", "")


def _gpu_order(run):
    return ("H100" not in run["gpu"], run["gpu"])


def main(argv=None):
    from neumann import rule

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("results", nargs="*", help="results files (default: discover())")
    ap.add_argument("--out", default="results")
    ap.add_argument("--readme", help="fill the GAME:SUMMARY block of this README with the printout")
    for k, v in ASSUMPTIONS.items():
        if k == "u_report_ms":
            continue
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v, help=ASSUMPTION_TEXT[k])
    args = ap.parse_args(argv)
    a = dict(ASSUMPTIONS, **{k: getattr(args, k) for k in ASSUMPTIONS if k != "u_report_ms"})
    out = Path(args.out)
    pairs, seen = [], set()
    for f in args.results or discover():
        res = json.loads(Path(f).read_text())
        if res["run_id"] in seen:
            continue
        seen.add(res["run_id"])
        run = analyse(res, a)
        run["verdicts"] = verdicts(run)
        pairs.append((res, run))
        (out / f"game_{run['run_id']}.json").write_text(json.dumps(document([run], a, slide_summary([run], a)), indent=1))
        plot([run], out / f"game_{run['run_id']}.png", a)
    pairs.sort(key=lambda x: _gpu_order(x[1]))
    runs = [r for _, r in pairs]
    lines = slide_summary(runs, a)
    design = rule.build([res for res, _ in pairs], runs, a)
    rule_lines = rule.summary(design, a)
    doc = document(runs, a, lines)
    doc["design_rule"] = _clean(design)
    doc["design_rule_summary"] = rule_lines
    (out / "game_latest.json").write_text(json.dumps(doc, indent=1))
    png = plot(runs, out / "game_latest.png", a)
    printout = [lines[0], ""] + rule_lines + ["", "u* per point (game):"] + lines[1:]
    print("\n".join(printout))
    if args.readme:
        fill_readme(Path(args.readme), printout, rule.masked_paragraph(design))
    print("\nVerdicts:")
    for run in runs:
        for v in run["verdicts"]:
            print("  " + v)
    print(f"\nPlot: {png}")
    return runs, lines


if __name__ == "__main__":
    main()
