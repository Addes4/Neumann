"""Design scenarios from measured numbers: median-fit offload shares, conditional spot checks, and their costs.
Not a game-theory model: game.py shows u* does not move when the economic assumptions
move 0.1-100x, so timing decides, and this module turns the measured timings into a rule.

    python -m neumann.game            # runs this too; writes results/game_latest.json["design_rule"]

Every number carries a tag:
  measured   from a saved results file (raw samples or stored medians)
  sourced    from a cited public source (URL in SOURCES)
  spec       from a vendor specification (URL in SOURCES)
  assumed    an editable input in this file (JITTER_MS, DESIGN)
  estimated  computed from the above with a stated model; not measured

The rule, per measured point (GPU, state, chains C, chain length L, mask rounds R):
  slack          honest edge - honest median (measured). The honest prover's typical answer arrives this early.
  budget(u)      slack + u, where u is the timing uncertainty the verifier must allow for its location.
  hideable(u)    sampled offload share whose median extra time fits budget(u). This does not establish a p95
                 deadline-pass rate or a limit on stronger attacks. Three numbers:
                   measured   largest sampled offload share whose median extra time fits
                   estimated  piecewise-linear through (0, 0) and the sampled points
                   serialized transfer estimate = budget * PCIe bandwidth / (C * L * item bytes). Assumes all
                              added transfers are serialized after unchanged honest work, no cache/reuse, a
                              uniform offloaded read fraction, and peak link throughput. Transfers can overlap
                              computation, so this is not a physical or security upper bound.
  spot checks    prover commits to the state (Merkle root) and to per-chain results; after the deadline the verifier
                 opens k random chains. If an assumed fraction g of committed chains is wrong, independent uniform
                 openings detect one with probability 1-(1-g)^k. Aggregate response timings do not establish g.
                 The legacy g = [1-(1-phi)^L] * (1-hideable/phi) is an illustrative scheduler assumption only.
                 Correct openings do not establish where the state was stored; commitments are not implemented.
  accusation     late answers per GPU-day above which the verifier accuses, from the honest late rate's upper bound
                 and a false-accusation target per GPU-day.
"""

import math

import numpy as np

from neumann import report

# ---------------------------------------------------------------- editable inputs (one place)

JITTER_MS = {  # assumed p99 timing uncertainty the verifier must allow, by where it sits (not measured)
    "on site (same rack)": 0.01,
    "same datacentre": 0.1,
    "metro": 1.0,
    "internet": 20.0,
}
DESIGN = dict(  # assumed
    fleet_gpus=10_000,
    openings_per_challenge=1,
    false_accusations_per_fleet_year=1.0,  # target: at most one expected false accusation per year in the fleet
    headline_location="same datacentre",
    price_location="same datacentre",
)
PCIE_GBPS = {  # spec, per direction, x16
    "Tesla T4": (15.75, "PCIe Gen3 x16"),
    "NVIDIA H100 80GB HBM3": (63.0, "PCIe Gen5 x16"),
}
PRICES = dict(  # sourced
    h100_usd_per_gpu_hour=2.92,
    h100_usd_per_gpu_hour_specialist_range=[2.0, 4.0],
    h100_usd_per_gpu_hour_hyperscaler_range=[7.0, 12.0],
    bis_penalty_multiple_of_transaction=2.0,
    applied_materials_penalty_usd=252e6,
    applied_materials_transaction_usd=126e6,
    bis_per_violation_max_usd=None,  # CSIS page refused automated fetch (HTTP 403): not read, so not used
)
SOURCES = dict(
    h100_usd_per_gpu_hour="https://cloudzero.com/blog/h100-gpu-cost/ (Ornn OCPI-H100 index, 1 Oct 2026)",
    h100_ranges="https://tech-insider.org/what-renting-an-nvidia-h100-costs-per-hour-in-2026-and-when-renting-beats-buying/",
    bis_penalty_rule="https://www.csis.org/analysis/trump-administration-ratchets-export-control-penalties "
                     "(greater of per-violation max or 2x transaction value; page not machine-readable, figure not read)",
    applied_materials="https://www.bis.gov/press-release/applied-materials-pay-252-million-penalty-bis-illegally-"
                      "exporting-semiconductor-manufacturing-equipment (12 Feb 2026: ~$252M = twice ~$126M)",
    pcie_t4="https://www.nvidia.com/en-us/data-center/tesla-t4/ (PCIe Gen3 x16)",
    pcie_h100="https://www.nvidia.com/en-us/data-center/h100/ (PCIe Gen5 x16: 128 GB/s both directions)",
)
MASKED_OFFLOAD_IN_PROGRESS = (  # status text for the README until masked partial-offload records exist (edit as needed)
    "Adrian is measuring partial offload of masked state now: H100, host shares 0.1%, 0.25%, 0.5% and 1%, "
    "on branch `masked-partial`")
HASH_BYTES = 32
PRD_OPERATOR_COST = dict(claim_share=0.0004, challenges_per_day=1440, chain_length=1024,
                         text="PRD: 0.04% of GPU time at one challenge per minute, L = 1,024")
HOURS_PER_YEAR = 8760
SERIALIZED_TRANSFER_NOTE = (
    "illustrative incremental-transfer estimate using vendor peak bandwidth; assumes serialized added transfers, "
    "unchanged honest work, uniform offloaded read fraction and no cache/reuse. Transfers can overlap computation; "
    "this is not a physical or security upper bound")
SPOT_CHECK_NOTE = (
    "illustrative scheduler assumption, not a wrong-chain fraction established by timing; assumes authenticated "
    "pre-opening commitments, independent uniform chain openings and that guessed chains are incorrect")


def T(value, tag, note=None):
    out = dict(value=value, tag=tag)
    if note:
        out["note"] = note
    return out


# ---------------------------------------------------------------- offload: how much can be hidden

def offload_records(res, key):
    return [r for r in res["records"] if r["method"] == game_offload() and report._k(r) == key
            and r["y_matches_honest"] and (r.get("gpu_mem_freed_bytes") or 0) > 0]


def game_offload():
    from neumann.game import INFERRED
    return INFERRED


def offload_curve(res, point):
    """[(phi, extra_ms)] for partial offload at this point: best stride per share, minus the honest median. Masked
    points without masked offload records borrow the unmasked records shifted by the honest median difference
    (estimated)."""
    key = (point["state_kind"], point["chains"], point["chain_length"], point["mask_rounds"])
    recs, tag, shift = offload_records(res, key), "measured", 0.0
    if not recs and point["mask_rounds"]:
        recs, tag = offload_records(res, (*key[:3], 0)), "estimated"
        base = [r for r in report.honest_records(res["records"]) if report._k(r) == (*key[:3], 0)]
        hon = [r for r in report.honest_records(res["records"]) if report._k(r) == key]
        if base and hon:
            shift = min(r["timing_ms"]["median"] for r in hon) - min(r["timing_ms"]["median"] for r in base)
    best = {}
    for r in recs:
        phi = r["gpu_mem_freed_fraction"]
        best[phi] = min(best.get(phi, math.inf), r["timing_ms"]["median"] + shift)
    curve = sorted((phi, t - point["honest_median_ms"]) for phi, t in best.items())
    return curve, tag


def hideable(curve, budget_ms):
    """(largest sampled share that fits the envelope, interpolated share) for a time budget.

    A running-maximum envelope conservatively suppresses measured decreases; monotonicity is an analysis
    assumption, not a physical law. The synthetic (0, 0) point represents the honest prover.
    """
    pts, run = [(0.0, 0.0)], 0.0
    for phi, extra in curve:
        run = max(run, extra)
        pts.append((phi, run))
    fit = max((phi for phi, e in pts if e <= budget_ms), default=0.0)
    interp = fit
    for (p0, e0), (p1, e1) in zip(pts, pts[1:]):
        if e0 <= budget_ms < e1:
            interp = p0 + (p1 - p0) * (budget_ms - e0) / (e1 - e0)
            break
    return fit, interp


def serialized_transfer_estimate(budget_ms, gbps, chains, length, item_bytes):
    """Convert extra time into ideal serialized transfer volume; no physical/security bound is implied.

    This assumes a fraction phi of C*L reads each adds item_bytes of link traffic after unchanged honest work.
    Existing kernels can overlap link traffic with computation, and cache/reuse can reduce that traffic.
    """
    return min(1.0, max(0.0, budget_ms / 1e3 * gbps * 1e9 / (chains * length * item_bytes)))


def spec_bound(budget_ms, gbps, chains, length, item_bytes):
    """Deprecated compatibility alias for serialized_transfer_estimate; this is not an upper bound."""
    return serialized_transfer_estimate(budget_ms, gbps, chains, length, item_bytes)


def effective_host_gbps(curve, chains, length, item_bytes):
    """Traffic divided by full-offload response increment: a derived proxy, not a measured link bandwidth."""
    full = [e for phi, e in curve if phi >= 0.999]
    return chains * length * item_bytes / (full[0] / 1e3) / 1e9 if full and full[0] > 0 else None


# ---------------------------------------------------------------- spot checks of committed chains

def guessed_share(phi, phi_hide, length):
    """Legacy illustrative scheduler model; aggregate timing does not force this guessed/wrong-chain fraction."""
    if phi <= phi_hide:
        return 0.0
    return (1 - (1 - phi) ** length) * (1 - phi_hide / phi)


def spot_check_given_wrong_fraction(wrong_chain_share, k, per_day):
    """Conditional sampling probability given an externally assumed/established wrong-chain fraction.

    Assumes authenticated commitments before unpredictable, independent uniform openings. It does not derive
    incorrectness from offloaded memory or response time. In particular correct chains have zero detection chance.
    """
    if not 0 <= wrong_chain_share <= 1:
        raise ValueError("wrong_chain_share must be in [0, 1]")
    if k < 0 or int(k) != k:
        raise ValueError("k must be a nonnegative integer")
    if per_day <= 0:
        raise ValueError("per_day must be positive")
    g = wrong_chain_share
    p = 1.0 if g == 1 and k > 0 else (-math.expm1(k * math.log1p(-g)) if g < 1 else 0.0)
    return dict(wrong_chain_share=g, catch_per_challenge=p,
                expected_challenges_to_catch=(1 / p) if p > 0 else None,
                expected_hours_to_catch=(24 / per_day / p) if p > 0 else None)


def spot_check(phi, phi_hide, length, k, per_day):
    """Legacy scenario: assume the scheduler's guessed-chain fraction is wrong, then calculate sampling cost."""
    g = guessed_share(phi, phi_hide, length)
    return dict(spot_check_given_wrong_fraction(g, k, per_day), cheater_share=phi, guessed_chain_share=g,
                wrong_fraction_source="assumed scheduler model", wrong_fraction_established=False,
                security_bound=False)


def opening_cost(state_bytes, length, item_bytes, k, per_day):
    depth = math.ceil(math.log2(max(2, state_bytes // item_bytes)))
    per_open = length * item_bytes + length * depth * HASH_BYTES  # upper bound: no shared proof nodes
    return dict(merkle_depth=depth, bytes_per_opening=per_open, hashes_per_opening=length * (1 + depth),
                bytes_per_day=per_open * k * per_day, hashes_per_day=length * (1 + depth) * k * per_day)


def leak(state_bytes, length, item_bytes, k, per_day):
    rate = k * per_day * length * item_bytes / state_bytes
    return dict(state_bytes_opened_per_day=k * per_day * length * item_bytes, share_opened_per_day=rate,
                days_to_reveal_1pct=-math.log(0.99) / rate, days_to_reveal_half=math.log(2) / rate)


# ---------------------------------------------------------------- accusation threshold

def _log_binom_pmf(i, n, p):
    return math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)


def binom_sf(m, n, p):
    """P(X >= m), X ~ Binomial(n, p)."""
    if m <= 0:
        return 1.0
    if p <= 0:
        return 0.0
    return min(1.0, sum(math.exp(_log_binom_pmf(i, n, p)) for i in range(m, n + 1)))


def accusation_threshold(n, q, alpha):
    """Smallest m with P(honest GPU has >= m late answers in n) <= alpha."""
    lo, hi = 0, n + 1
    while lo < hi:
        mid = (lo + hi) // 2
        if binom_sf(mid, n, q) <= alpha:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---------------------------------------------------------------- per point and per run

def point_rule(res, run, p, a):
    N, k, fleet = a["challenges_per_day"], DESIGN["openings_per_challenge"], DESIGN["fleet_gpus"]
    gpu = run["gpu"]
    item = res["config"].get("item_bytes", 64)
    state_bytes = next(r["state_bytes"] for r in res["records"] if report._k(r) == (p["state_kind"], p["chains"],
                                                                                  p["chain_length"], p["mask_rounds"]))
    hbm = res["env"].get("gpu_mem_bytes")
    curve, ctag = offload_curve(res, p)
    gbps, link = PCIE_GBPS.get(gpu, (None, None))
    slack = p["honest_edge_ms"] - p["honest_median_ms"]
    eff = effective_host_gbps(curve, p["chains"], p["chain_length"], item)
    inf = p.get("with_inferred_partial_offload")
    u_star, u_tag = p["u_star_ms"], "measured"
    if inf and inf.get("u_star_ms") is not None and (u_star is None or inf["u_star_ms"] < u_star):
        u_star, u_tag = inf["u_star_ms"], "estimated"  # masked offload not measured: count the inferred attack
    by_location = {}
    for loc, u in JITTER_MS.items():
        budget = slack + u
        fit, interp = hideable(curve, budget)
        transfer = serialized_transfer_estimate(budget, gbps, p["chains"], p["chain_length"], item) if gbps else None
        exceeds_transfer = transfer is not None and interp > transfer + 1e-12
        transfer_note = f"{link} at {gbps} GB/s, {item}-byte lines; {SERIALIZED_TRANSFER_NOTE}"
        comparison_note = "comparison only; overlap, cache/reuse or kernel differences can explain larger shares"
        by_location[loc] = dict(
            u_ms=T(u, "assumed"), budget_ms=T(budget, "estimated", "measured slack + assumed u"),
            no_tested_attack_pays=T(u_star is not None and u < u_star and not p.get("fragile"),
                                    "estimated", f"u < u* ({u_tag}; game.py)"),
            hideable_share_measured=T(fit, ctag, "largest sampled offload share whose running-maximum median envelope fits"
                                      if ctag == "measured" else "masked: unmasked offload shifted, not measured"),
            hideable_share=T(interp, "estimated", "median-fit interpolation of the running-maximum sampled envelope; "
                                                 "no tail-pass or stronger-attack guarantee"),
            hideable_share_serialized_transfer_estimate=T(transfer, "estimated", transfer_note),
            exceeds_serialized_transfer_estimate=T(exceeds_transfer, "estimated", comparison_note),
            hideable_share_spec_bound=dict(T(transfer, "estimated", transfer_note), deprecated=True,
                                           replacement="hideable_share_serialized_transfer_estimate"),
            exceeds_spec_bound=dict(T(exceeds_transfer, "estimated", comparison_note), deprecated=True,
                                    replacement="exceeds_serialized_transfer_estimate"),
            hideable_bytes_per_gpu=T(interp * state_bytes, "estimated"),
            fleet_gpu_equivalents=T(interp * fleet, "estimated",
                                    f"{fleet} GPUs x hideable share, if the declared state fills each GPU's memory"),
            fleet_gpu_equivalents_serialized_transfer_estimate=T(
                transfer * fleet if transfer is not None else None, "estimated", SERIALIZED_TRANSFER_NOTE),
            fleet_gpu_equivalents_spec_bound=dict(T(transfer * fleet if transfer is not None else None, "estimated",
                                                    SERIALIZED_TRANSFER_NOTE), deprecated=True,
                                                  replacement="fleet_gpu_equivalents_serialized_transfer_estimate"),
        )
    loc0 = DESIGN["headline_location"]
    phi_h = by_location[loc0]["hideable_share"]["value"]
    phi_c = min(1.0, phi_h + 0.01)
    checks = spot_check(phi_c, phi_h, p["chain_length"], k, N)
    return dict(
        gpu=gpu, source=run.get("source"), state_kind=p["state_kind"], regime=p["regime"], chains=p["chains"], chain_length=p["chain_length"],
        mask_rounds=p["mask_rounds"], fragile=p.get("fragile"), masked_offload=p.get("masked_offload"),
        state_bytes=T(state_bytes, "measured"), gpu_memory_bytes=T(hbm, "measured"),
        honest_median_ms=T(p["honest_median_ms"], "measured"), honest_edge_ms=T(p["honest_edge_ms"], "measured"),
        slack_ms=T(slack, "measured"), u_star_ms=T(p["u_star_ms"], "measured", "game.py, exact over raw samples"),
        u_star_ms_for_location=T(u_star, u_tag, "includes inferred masked offload while that is not measured"),
        offload_curve=T([dict(share=phi, extra_ms=e) for phi, e in curve], ctag), offload_fit_statistic="median",
        effective_host_read_GBps=T(eff, "estimated", "traffic divided by full-offload response increment; "
                                  "overlap/kernel differences included; not measured link bandwidth"),
        by_location=by_location,
        spot_check=dict(
            location=loc0, openings_per_challenge=T(k, "assumed"),
            example=T(checks, "assumed", f"illustrative scheduler example at offload share {phi_c:.2%}; {SPOT_CHECK_NOTE}"),
            wrong_chain_share_lower_bound=T(0.0, "estimated", "no positive wrong-chain fraction follows from the "
                                             "aggregate timing evidence; this is not an estimate of actual cheating"),
            detects_storage_location=False,
            verifier_cost=T(opening_cost(state_bytes, p["chain_length"], item, k, N), "estimated",
                            "Merkle proof per opened line, no shared nodes (upper bound); plus per-chain results "
                            "committed in a second tree"),
            leak_if_verifier_can_unmask=T(leak(state_bytes, p["chain_length"], item, k, N), "estimated",
                                          "each opening reveals L lines; masked state reveals nothing while the "
                                          "mask key stays secret from the verifier"),
        ),
        accusation=_accusation(p, a),
    )


def _accusation(p, a):
    N, fleet = a["challenges_per_day"], DESIGN["fleet_gpus"]
    alpha = DESIGN["false_accusations_per_fleet_year"] / (fleet * 365)
    q_point = p["honest_late_at_edge"] / p["honest_runs"]
    q_up = p["honest_late_rate_upper"]
    m = accusation_threshold(N, q_up, alpha)
    return dict(
        honest_late_rate=T(q_point, "measured", f"{p['honest_late_at_edge']} of {p['honest_runs']} past the edge"),
        honest_late_rate_upper=T(q_up, "measured", f"one-sided {a['confidence']:.0%} Clopper-Pearson bound"),
        false_accusation_target_per_gpu_day=T(alpha, "assumed",
                                             f"{DESIGN['false_accusations_per_fleet_year']:g} per year across "
                                             f"{fleet} GPUs"),
        late_answers_per_day_to_accuse=T(m, "estimated", f"of {N} challenges/day; assumes independent days and "
                                                         "no drift beyond what one run saw"),
        expected_honest_late_per_day=T(N * q_point, "estimated"),
        tolerated_cheater_late_share=T(m / N, "estimated", "a cheater late on fewer of its answers than this "
                                                           "is not accused"),
    )


def operator_cost(res, a):
    """Share of GPU time the honest prover spends on challenges, from measured honest medians."""
    N = a["challenges_per_day"]
    rows = []
    hon = [r for r in report.honest_records(res["records"]) if not r.get("mask_rounds")]
    for C in sorted({r["chains"] for r in hon}):
        for L in sorted({r["chain_length"] for r in hon if r["chains"] == C}):
            if L not in (256, 1024):
                continue
            regime = next(r["regime"] for r in hon if r["chains"] == C)
            # the slowest state's best stride: the share an operator actually pays
            best = max(min(r["timing_ms"]["median"] for r in hon if r["chains"] == C and r["chain_length"] == L
                           and r["state_kind"] == s) for s in {r["state_kind"] for r in hon if r["chains"] == C
                                                               and r["chain_length"] == L})
            rows.append(dict(gpu=res["env"].get("gpu"), regime=regime, chains=C, chain_length=L,
                             honest_median_ms=T(best, "measured"), challenges_per_day=T(N, "assumed"),
                             gpu_time_share=T(N * best / 86_400_000, "estimated", "challenges/day x honest median")))
    return rows


def dollars(rules):
    """A small labelled table: what the hideable share is worth, against the penalty rule."""
    price = PRICES["h100_usd_per_gpu_hour"]
    loc = DESIGN["price_location"]
    rows = []
    for r in rules:
        if "H100" not in r["gpu"] or r["fragile"]:
            continue
        phi = r["by_location"][loc]["hideable_share"]["value"]
        transfer = r["by_location"][loc]["hideable_share_serialized_transfer_estimate"]["value"]
        per_gpu = phi * price * HOURS_PER_YEAR
        rows.append(dict(
            point=f"{r['state_kind']}, {'masked R=' + str(r['mask_rounds']) if r['mask_rounds'] else 'unmasked'}, "
                  f"{r['regime']}",
            location=T(loc, "assumed"), hideable_share=T(phi, "estimated"),
            usd_per_gpu_year=T(per_gpu, "estimated", f"hideable share x ${price}/GPU-hour (sourced) x 8760 h; "
                                                     "assumes value is proportional to memory freed"),
            usd_per_fleet_year=T(per_gpu * DESIGN["fleet_gpus"], "estimated"),
            usd_per_fleet_year_serialized_transfer_estimate=T(
                (transfer or 0) * price * HOURS_PER_YEAR * DESIGN["fleet_gpus"], "estimated", SERIALIZED_TRANSFER_NOTE),
            usd_per_fleet_year_spec_bound=dict(T(
                (transfer or 0) * price * HOURS_PER_YEAR * DESIGN["fleet_gpus"], "estimated", SERIALIZED_TRANSFER_NOTE),
                deprecated=True, replacement="usd_per_fleet_year_serialized_transfer_estimate"),
        ))
    return dict(
        rows=rows,
        penalty=dict(
            rule=T("greater of the per-violation maximum or 2x the transaction value", "sourced",
                   SOURCES["bis_penalty_rule"]),
            example=T(dict(penalty_usd=PRICES["applied_materials_penalty_usd"],
                           transaction_usd=PRICES["applied_materials_transaction_usd"]), "sourced",
                      SOURCES["applied_materials"]),
            break_even_catch_probability=T(1 / PRICES["bis_penalty_multiple_of_transaction"], "estimated",
                                           "if the penalty is 2x the value of the undeclared use G: pays while "
                                           "G - p*2G > 0, i.e. p < 1/2"),
        ),
        price=T(price, "sourced", SOURCES["h100_usd_per_gpu_hour"]),
        price_ranges=T(dict(specialist=PRICES["h100_usd_per_gpu_hour_specialist_range"],
                            hyperscaler=PRICES["h100_usd_per_gpu_hour_hyperscaler_range"]), "sourced",
                       SOURCES["h100_ranges"]),
    )


def build(results, runs, a):
    """results: raw results dicts; runs: game.analyse outputs in the same order."""
    rules, costs = [], []
    for res, run in zip(results, runs):
        if run["blocked"]:
            continue
        headline_keys = {(h["state_kind"], h["chains"], h["chain_length"],
                          0 if h["setting"] == "unmasked" else a["headline_mask_rounds"]) for h in run["headline"]}
        for p in run["points"]:
            if (p["state_kind"], p["chains"], p["chain_length"], p["mask_rounds"]) in headline_keys:
                rules.append(point_rule(res, run, p, a))
        costs += operator_cost(res, a)
    return dict(
        what="Design scenarios: median-fit sampled offload, conditional spot checks, and their costs",
        model=__doc__.split("The rule, per measured point")[1].strip(),
        tags="measured | sourced | spec | assumed | estimated",
        inputs=dict(jitter_ms=JITTER_MS, design=DESIGN, pcie_GBps=PCIE_GBPS, prices=PRICES, sources=SOURCES,
                    serialized_transfer_assumptions=SERIALIZED_TRANSFER_NOTE, spot_check_assumptions=SPOT_CHECK_NOTE),
        points=rules, operator_cost=dict(rows=costs, prd=PRD_OPERATOR_COST), dollars=dollars(rules),
    )


# ---------------------------------------------------------------- words

def _p(x):
    if x is None:
        return "–"
    return f"{100 * x:.2g}%" if x < 0.1 else f"{100 * x:.0f}%"


def _gb(b):
    return f"{b / 1e9:.2g} GB" if b >= 1e8 else f"{b / 1e6:.2g} MB"


def _usd(v):
    return f"${v / 1e6:.3g}M" if v >= 1e6 else f"${v / 1e3:.3g}k" if v >= 1e3 else f"${v:.0f}"


def _short(gpu):
    return gpu.replace("NVIDIA ", "").replace(" 80GB HBM3", "")


def summary(rule, a):
    """Plain lines, headline first. Tags in brackets."""
    if not rule["points"]:
        return ["DESIGN RULE: no point with a measured memory-freeing attack."]
    pts = sorted(rule["points"], key=lambda r: ("H100" not in r["gpu"], r["regime"] != "bandwidth",
                                                 r["state_kind"], r["mask_rounds"]))
    loc = DESIGN["headline_location"]
    u = JITTER_MS[loc]
    fleet = DESIGN["fleet_gpus"]
    lens = ", ".join(f"L = {x:,}" for x in sorted({r["chain_length"] for r in pts}))
    out = [f"DESIGN RULE ({lens}; verifier {loc}, u = {u} ms [assumed]): host-RAM median-fit shares from sampled "
           f"offload curves (no tail-pass or stronger-attack guarantee):"]
    others = {}
    for r in pts:
        L = r["by_location"][loc]
        if "H100" not in r["gpu"]:
            if not r["fragile"]:
                others.setdefault((_short(r["gpu"]), r["regime"]), []).append(
                    (L["hideable_share"]["value"], L["exceeds_serialized_transfer_estimate"]["value"]))
            continue
        name = (f"  {_short(r['gpu'])} {r['state_kind']}, {'masked' if r['mask_rounds'] else 'unmasked'}, "
                f"{r['regime']}")
        if r["fragile"]:
            out.append(f"{name}: no verdict (deciding cheat on another GPU, within drift)")
            continue
        tag = L["hideable_share_measured"]["tag"]
        flag = (" [serialized estimate exceeded; overlap/reuse/kernel differences possible]"
                if L["exceeds_serialized_transfer_estimate"]["value"] else "")
        out.append(f"{name}: {_p(L['hideable_share']['value'])} [est.; measured-fit {_p(L['hideable_share_measured']['value'])} "
                   f"{tag}; serialized-transfer estimate {_p(L['hideable_share_serialized_transfer_estimate']['value'])}] = "
                   f"{_gb(L['hideable_bytes_per_gpu']['value'])}/GPU; {fleet:,} GPUs ≈ "
                   f"{L['fleet_gpu_equivalents']['value']:.0f} GPUs of memory [est.]{flag}")
    for (g, reg), v in others.items():
        out.append(f"  {g} {reg}: {_p(min(x for x, _ in v))}–{_p(max(x for x, _ in v))} [est.]"
                   + (" [serialized estimate exceeded; overlap/reuse/kernel differences possible]"
                      if any(b for _, b in v) else "")
                   + ("; KV unmasked no verdict (cross-GPU drift)" if any(r["fragile"] and _short(r["gpu"]) == g
                                                                          and r["regime"] == reg for r in pts) else ""))
    measured = sorted({_short(r["gpu"]) for r in pts if r["mask_rounds"] and r["masked_offload"] == "measured"})
    estimated = sorted({_short(r["gpu"]) for r in pts if r["mask_rounds"] and r["masked_offload"] != "measured"})
    out.append("Masked + partial offload: "
               + "; ".join(([f"MEASURED on {', '.join(measured)}"] if measured else [])
                           + ([f"ESTIMATED from unmasked offload in the {', '.join(estimated)} runs that did not "
                                "measure it"] if estimated else []))
               + ".")
    h = next((r for r in pts if "H100" in r["gpu"] and r["regime"] == "bandwidth" and not r["fragile"]), pts[0])
    sc = h["spot_check"]
    ex, vc, lk = sc["example"]["value"], sc["verifier_cost"]["value"], sc["leak_if_verifier_can_unmask"]["value"]
    wait = (f"~{ex['expected_hours_to_catch'] * 60:.2g} min" if ex['expected_hours_to_catch'] is not None
            else "no finite expected detection time")
    out.append(f"Illustrative spot-check scenario ({sc['openings_per_challenge']['value']} opening/challenge [assumed]), "
               f"{_short(h['gpu'])} {h['state_kind']} {h['regime']}, L = {h['chain_length']:,}: at offload share "
               f"{_p(ex['cheater_share'])}, ASSUMING {_p(ex['guessed_chain_share'])} of committed chains are wrong, "
               f"expected detection time {wait} [est.]. That wrong-chain fraction is not established by timing. "
               f"Verifier state-opening cost: {_gb(vc['bytes_per_day'])}/GPU-day, {vc['hashes_per_day']:.2g} hashes [est.].")
    out.append("Spot-check limit: authenticated incorrect openings can show incorrectness under assumed commitments; "
               "correct openings do not establish storage location. No positive wrong-chain fraction is established "
               "by the aggregate response-time measurements.")
    out.append("Serialized-transfer estimate: added traffic is assumed to follow unchanged honest work, without "
               "overlap or cache/reuse, at vendor peak link bandwidth. This is not a physical or security bound.")
    out.append(f"Leak if the verifier could unmask: {_p(lk['share_opened_per_day'])} of the state/day; half in "
               f"{lk['days_to_reveal_half']:.0f} days [est.]. Keep the mask key from the verifier.")
    acc = h["accusation"]
    out.append(f"Accuse after {acc['late_answers_per_day_to_accuse']['value']} late answers (at {lens}) in a day of "
               f"{a['challenges_per_day']} [est.] (honest: {_p(acc['honest_late_rate']['value'])} late [measured], "
               f"≤{DESIGN['false_accusations_per_fleet_year']:g} false accusation/yr across {fleet:,} GPUs [assumed]).")
    need = {}
    for r in pts:
        if r["fragile"]:
            continue
        ok = [l for l, v in r["by_location"].items() if v["no_tested_attack_pays"]["value"]]
        k = (_short(r["gpu"]), r["regime"], "masked" if r["mask_rounds"] else "unmasked")
        need.setdefault(k, []).append(ok[-1] if ok else "nowhere")
    order = list(JITTER_MS) + ["nowhere"]
    out.append(f"Where the verifier must sit ({lens}; farthest location where no tested attack pays) [jitter assumed]: " + "; ".join(
        f"{g} {reg} {m}: {max(v, key=order.index)}" for (g, reg, m), v in need.items()) + ".")
    d = rule["dollars"]
    if d["rows"]:
        parts = []
        for reg, size in (("bandwidth", "large"), ("latency", "short")):
            rows = [x for x in d["rows"] if x["point"].endswith(reg)]
            if rows:
                parts.append(f"{size} challenges up to {_usd(max(x['usd_per_fleet_year']['value'] for x in rows))}/yr")
        out.append(f"Dollars, hideable memory across {fleet:,} H100s at ${d['price']['value']}/GPU-h [sourced], verifier "
                   f"{DESIGN['price_location']}, {lens}: " + ", ".join(parts) + " [est.]. The illustrative "
                   "2x-value penalty model breaks even at P(caught) = 50%; these timings do not establish "
                   "P(caught) below or above the fitted offload share.")
    oc = rule["operator_cost"]
    lo = [x for x in oc["rows"] if x["chain_length"] == 256]
    hi = [x for x in oc["rows"] if x["chain_length"] == 1024]
    if lo and hi:
        top = max(hi, key=lambda x: x["gpu_time_share"]["value"])
        prd = oc["prd"]
        match = abs(top["gpu_time_share"]["value"] - prd["claim_share"]) < 0.5 * prd["claim_share"]
        out.append(f"Operator cost at {a['challenges_per_day']}/day [assumed]: ≤{max(x['gpu_time_share']['value'] for x in lo):.2%} "
                   f"of GPU time at L=256; up to {top['gpu_time_share']['value']:.2%} at L=1024 "
                   f"({_short(top['gpu'])}, {top['regime']}) [est. from measured medians]. "
                   + (f"Both hold: the PRD's {prd['claim_share']:.2%} (one challenge per minute, L = 1,024) is the "
                      f"{_short(top['gpu'])} {top['regime']} case; ≤0.01% is L = 256."
                      if match else f"{prd['text']} does not match the measured L=1024 cost."))
    return out


def masked_paragraph(rule):
    """README paragraph on partial offload of masked state, generated from the data so it changes when the
    measurement lands."""
    masked = [r for r in rule["points"] if r["mask_rounds"]]
    measured = [r for r in masked if r["masked_offload"] == "measured"]
    if not measured:
        return ("**Is masked state safe against partial offload? Open.** " + MASKED_OFFLOAD_IN_PROGRESS + ". Until "
                "those records are in a results file, every masked hideable share and masked location verdict above "
                "is an **estimate** from the unmasked offload runs, shifted by the masked–unmasked honest median. "
                "When a results file holds `partial_offload` records with `mask_rounds > 0`, `game.discover()` picks "
                "it up, the estimate is replaced by the measurement, and this paragraph is regenerated.")
    by_gpu = {}
    for r in measured:
        shares = sorted({c["share"] for c in r["offload_curve"]["value"]})
        by_gpu.setdefault(_short(r["gpu"]), (set(), set()))
        by_gpu[_short(r["gpu"])][0].update(shares)
        by_gpu[_short(r["gpu"])][1].add(r["source"] or "?")
    parts = [f"{g} at host shares {', '.join(_p(x) for x in sorted(sh))} ({', '.join(sorted(src))})"
             for g, (sh, src) in by_gpu.items()]
    rest = sorted({_short(r["gpu"]) for r in masked} - set(by_gpu))
    loc = DESIGN["headline_location"]
    rows = "; ".join(f"{_short(r['gpu'])} {r['state_kind']} {r['regime']}: "
                     f"{_p(r['by_location'][loc]['hideable_share']['value'])}" for r in measured)
    return ("**Is masked state safe against partial offload? Measured.** Partial offload of masked state was "
            "measured on " + "; ".join(parts) + ". The masked u* and hideable shares for those points use the "
            f"measurement (hideable with the verifier {loc}: {rows}; interpolated between measured shares)."
            + (f" Still estimated from unmasked runs: {', '.join(rest)}." if rest else ""))
