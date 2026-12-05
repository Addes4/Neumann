"""The README "Start here" table uses the deck's rounded numbers; check each one against the saved results."""

import json
from pathlib import Path

import pytest

README = Path("README.md")
PEER = Path("results/analysis/20261205_peer-partial.json")
REPLICATES = Path("results/analysis/20261205_masked-partial-replicates.json")
CRYPTO = Path("results/crypto-mask/h100-2026-12-05T102125.json")
REMASK = Path("results/analysis/20261205_peer-remask.json")
NEEDED = (PEER, REPLICATES, CRYPTO, REMASK, Path("results/game_latest.json"))

# The Modal image does not upload results/, so these checks only run where the saved results are present.
pytestmark = pytest.mark.skipif(not all(path.exists() for path in NEEDED),
                                reason="saved results not present (results/ is not uploaded to Modal)")


def row(name):
    block = README.read_text().split("<!-- START:HERE", 1)[1].split("<!-- /START:HERE -->", 1)[0]
    return next(line for line in block.splitlines() if line.startswith(f"| **{name}**"))


def h100_windows(masked):
    from scripts.key_findings import sweeps

    _, result = sweeps()["H100"]
    return [w for w in result["analysis"]["windows"] if "gap_ms" in w and bool(w["mask_rounds"]) == masked]


def test_compression_row():
    windows = h100_windows(masked=False)
    longest = max(w["chain_length"] for w in windows)
    (large,) = [w for w in windows if w["chain_length"] == longest and w["regime"] == "bandwidth"
                and w["state_kind"] == "kv"]
    assert round(100 * large["best_full_cheat_freed_fraction"]) == 24
    assert round(large["window_ratio"], 1) == 1.5
    assert "frees 24%" in row("Compression") and "1.5×" in row("Compression")


def test_masking_row():
    (large,) = [w for w in h100_windows(masked=True) if w["regime"] == "bandwidth" and w["state_kind"] == "kv"
                and w["mask_rounds"] == 1]
    assert large["best_full_cheat"].startswith("mask_regen")
    assert round(large["best_full_cheat_p5_ms"] / large["honest_edge_ms"], 1) == 1.8
    chacha = json.loads(CRYPTO.read_text())["records"]["ChaCha8"]["mask_vs_hbm"]
    assert round(100 * chacha) == 125
    assert "1.8×" in row("Masking") and "125%" in row("Masking")


def test_host_ram_row():
    rows = json.loads(REPLICATES.read_text())["containers"]
    gpus = {model: len({r["gpu_uuid"] for r in rows if r["gpu_model"] == model}) for model in ("H100", "H200", "B200")}
    assert gpus == {"H100": 6, "H200": 2, "B200": 2}
    finite = [r for r in rows if r["crossings"]["0.05"]["p95"]["status"] == "finite"]
    top = max(finite, key=lambda r: r["crossings"]["0.05"]["p95"]["share"])
    assert top["gpu_model"] == "B200" and round(100 * top["crossings"]["0.05"]["p95"]["share"]) == 9
    assert top["honest_p99_ms"] > 1.2 * top["honest_median_ms"]  # the slow honest tail that loosened D
    rest = [100 * r["crossings"]["0.05"]["p95"]["share"] for r in finite if r["gpu_uuid"] != top["gpu_uuid"]]
    assert round(max(rest)) == 3
    text = row("Host-RAM offload")
    assert "1–3%" in text and "10 GPUs (6 H100, 2 H200, 2 B200)" in text and "~9%" in text


def test_neighbour_gpu_row():
    from neumann.peer_partial_report import share_value

    rows = json.loads(PEER.read_text())["containers"]

    def strongest(model):
        by_warm = {}
        for r in rows:
            if r["gpu_model"] == model and r["regime"] == "bandwidth" and "busy" in r["modes"]:
                by_warm.setdefault(r["warm"], []).append(r["modes"]["busy"]["crossings_interleaved"]["0.05"]["share"])
        items = max(by_warm.values(), key=lambda found: max(share_value(item) for item in found))
        values = [100 * item["share"] for item in items if item["status"] == "finite"]
        return round(min(values)), round(max(values))

    assert strongest("H100") == (8, 10)
    low, high = strongest("H200")
    assert 19 <= low <= high <= 21
    assert strongest("B200") == (1, 1)
    assert "H100 8–10%, H200 ~20%, B200 ~1%" in row("Neighbour GPU over NVLink")


def test_own_mask_row():
    rows = [r for r in json.loads(REMASK.read_text())["rows"] if r["case"] == "different" and r["mask_rounds"] == 1
            and r["regime"] == "bandwidth" and r["mode"] == "busy"]
    by_gpu = {}
    for r in rows:
        by_gpu.setdefault(r["gpu"], []).append(r)
    assert sorted(by_gpu) == ["H100", "H200"] and all(len(found) == 1 for found in by_gpu.values())  # one pair each
    tight = {gpu: found[0]["crossings"]["D_int+0.05"] for gpu, found in by_gpu.items()}
    assert all(item["status"] == "finite" for item in tight.values())
    assert round(100 * tight["H100"]["share"], 1) == 0.7 and round(100 * tight["H200"]["share"], 1) == 0.9
    for gpu, found in by_gpu.items():  # "a loose deadline still leaks": clearly more passes at D_int + 0.5 ms
        loose = found[0]["crossings"]["D_int+0.5"]
        assert loose["status"] == "above_grid" or loose["share"] > 5 * tight[gpu]["share"]
    assert all(item["last_pass"] == 0.0 and abs(item["next_fail"] - 0.01) < 1e-6 for item in tight.values())  # below 1%
    short = [r["crossings"]["D_int+0.05"]["share"] for r in json.loads(REMASK.read_text())["rows"]
             if r["case"] == "different" and r["mask_rounds"] == 1 and r["regime"] == "latency" and r["mode"] == "busy"]
    assert short and all(round(100 * value) == 2 for value in short)  # "short challenges still leak about 2%"
    text = row("Own mask per GPU")
    assert "0.7% (H100) and 0.9% (H200)" in text and "D_int + 0.05 ms" in text and "one tested pair each" in text
    assert "below the smallest tested share, 1%" in text and "about 2%" in text
