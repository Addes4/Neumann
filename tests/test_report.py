import pytest

from neumann.report import MASK_ATTACKS, annotate, fill_readme, headline, honest_records, markdown, plots, summary


def honest(shard, stride, runs, median):
    return {
        "method": "honest", "state_kind": "kv", "chains": 1280, "chain_length": 256,
        "mask_rounds": 0, "stride": stride, "shard": shard,
        "timing_ms": {"n": runs, "median": median},
    }


def test_honest_baseline_is_not_fastest_duplicate_gpu():
    primary = honest("kv-honest", 1, 200, 1.0)
    duplicate = honest("kv-partial", 1, 200, 0.5)
    assert honest_records([duplicate, primary]) == [primary]
    assert honest_records([primary, duplicate]) == [primary]


def test_adequate_sample_count_preferred_and_layouts_retained():
    few = honest("kv-honest", 4, 30, 0.4)
    enough = honest("kv-partial", 4, 200, 0.5)
    other_layout = honest("kv-honest", 1, 200, 1.0)
    assert honest_records([few, enough, other_layout]) == [enough, other_layout]


def record(method="honest", median=1.0, edge=1.5, stride=1, freed=0, **attributes):
    result = {
        "method": method,
        "family": "honest" if method == "honest" else "compress",
        "state_kind": "kv",
        "model": "test-model",
        "state_bytes": 1000,
        "item_bytes": 16,
        "chains": 1280,
        "chain_length": 256,
        "mask_rounds": 0,
        "stride": stride,
        "gpu_uuid": f"gpu-stride-{stride}",
        "y_matches_honest": True,
        "gpu_mem_freed_bytes": freed,
        "gpu_mem_freed_fraction": freed / 1000,
        "timing_ms": {"n": 200, "median": median, "p5": median, "p95": edge, "p99": edge},
    }
    result.update(attributes)
    return result


def result(records, **attributes):
    value = {"records": records, "env": {"gpu": "test GPU"}, "run_id": "synthetic"}
    value.update(attributes)
    return value


@pytest.mark.parametrize("attributes, message", [
    ({"experimental": True}, "experimental"),
    ({"experimental": True}, "experimental"),
    ({"quick": True}, "quick validation"),
    ({"analysis": {"blocked": True}}, "incompatible"),
    ({"sharded": {"complete": False}}, "incomplete or legacy"),
])
def test_readme_rejects_unreviewable_results(tmp_path, attributes, message):
    readme = tmp_path / "README.md"
    readme.write_text("unchanged")
    with pytest.raises(ValueError, match=message):
        fill_readme(result([], **attributes), readme)
    assert readme.read_text() == "unchanged"


def test_blocked_comparisons_do_not_generate_plots(tmp_path):
    assert plots(result([], analysis={"blocked": True}), tmp_path) == []


@pytest.mark.parametrize("freed", [0, -100])
def test_nonpositive_savings_cannot_select_full_edge_or_budget(freed):
    no_savings = record("compress_cooperative", median=0.1, edge=0.2, freed=freed)
    memory_freeing = record("offload_zerocopy", median=2.0, edge=2.5, freed=500)
    res = annotate(result([record(), no_savings, memory_freeing]))
    window = res["analysis"]["windows"][0]
    assert window["best_full_cheat"] == "offload_zerocopy"
    assert window["gap_ms"] == 0.5
    rows = res["analysis"]["cheat_budget"][0]["rows"]
    assert rows[0]["max_freed_fraction"] == 0.0
    assert rows[0]["max_freed_bytes"] == 0
    assert rows[0]["by"] is None
    assert rows[-1]["by"] == "offload_zerocopy/s1"


def test_only_nonpositive_savings_has_no_full_cheat_and_zero_budget():
    res = annotate(result([record(), record("compress_bulk", median=0.1, edge=0.2, freed=-10)]))
    assert "best_full_cheat" not in res["analysis"]["windows"][0]
    assert all(row["max_freed_bytes"] == 0 and row["by"] is None
               for row in res["analysis"]["cheat_budget"][0]["rows"])


def test_edge_median_and_stride_one_drift_use_separate_baselines():
    stride_one = record(median=1.0, edge=3.0, shard="kv-honest")
    edge_best = record(median=1.5, edge=2.0, stride=32, shard="kv-honest")
    lucky_duplicate = record(median=0.1, edge=0.2, shard="kv-partial")
    cheat = record("compress_perread", median=4.0, edge=5.0, freed=500,
                   honest_paired_ms={"median": 1.2}, extra_ms_paired={"median": 2.8})
    res = annotate(result([lucky_duplicate, stride_one, edge_best, cheat]))
    extra = cheat["extra_ms_vs_honest"]
    assert extra["median"] == 3.0
    assert extra["source"] == "cheater median - fastest honest median"
    assert extra["honest_stride"] == 1
    assert extra["paired_median"] == 2.8
    assert extra["p5_vs_honest_edge"] == 2.0
    assert cheat["slowdown_vs_honest"] == 4.0
    window = res["analysis"]["windows"][0]
    assert window["honest_edge_ms"] == 2.0
    assert window["honest_edge_stride"] == window["honest_stride"] == 32
    assert window["honest_edge_gpu_uuid"] == "gpu-stride-32"
    assert window["honest_drift_stride"] == 1
    assert window["honest_drift_gpu_uuid"] == "gpu-stride-1"
    assert window["honest_drift"] == pytest.approx(0.2)
    assert "designated stride-1" in res["analysis"]["honest_drift"]["definition"]


@pytest.mark.parametrize("field,first,second", [
    ("model", "model-a", "model-b"),
    ("state_bytes", 1000, 2000),
    ("item_bytes", 16, 32),
    ("source_state_sha256", "hash-a", "hash-b"),
    ("mask_seed", 1, 2),
])
def test_incompatible_record_attributes_block_analysis(field, first, second):
    baseline = record(mask_rounds=4, **{field: first})
    cheat = record("mask_regen_cooperative", freed=500, mask_rounds=4, **{field: second})
    res = annotate(result([baseline, cheat]))
    analysis = res["analysis"]
    assert analysis["status"] == "blocked"
    assert analysis["analysis_compatible"] is False
    assert field in analysis["reason"]
    assert analysis["windows"] == analysis["cheat_budget"] == analysis["mask_window"] == []
    assert res["records"] == [baseline, cheat]
    assert "extra_ms_vs_honest" not in cheat
    assert "Analysis blocked" in summary(res)
    assert "Analysis blocked" in headline(res)
    assert "Analysis blocked" in markdown(res)


def test_merge_incompatibility_blocks_reannotation_and_clears_stale_fields():
    cheat = record("offload_zerocopy", median=3.0, edge=4.0, freed=500)
    res = annotate(result([record(), cheat]))
    assert cheat["extra_ms_vs_honest"]
    assert cheat["slowdown_vs_honest"]
    res["sharded"] = {"analysis_compatible": False}
    annotate(res)
    assert res["analysis"]["blocked"]
    assert "sharded.analysis_compatible" in res["analysis"]["reason"]
    assert res["analysis"]["windows"] == res["analysis"]["cheat_budget"] == res["analysis"]["mask_window"] == []
    assert "extra_ms_vs_honest" not in cheat
    assert "slowdown_vs_honest" not in cheat
    assert len(res["records"]) == 2


def test_missing_legacy_hashes_and_separate_groups_remain_compatible():
    baseline = record()
    cheat = record("offload_zerocopy", freed=500, source_state_sha256="hash-a")
    other_group = record(chains=2560, source_state_sha256="hash-b", model="other-model")
    res = annotate(result([baseline, cheat, other_group]))
    assert res["analysis"]["analysis_compatible"]
    assert len(res["analysis"]["windows"]) == 2


def test_mask_seed_only_defines_masked_challenges():
    res = annotate(result([record(mask_seed=1), record("offload_zerocopy", freed=500, mask_seed=2)]))
    assert res["analysis"]["analysis_compatible"]


def masked_result(methods):
    records = [
        record(mask_rounds=4),
        record("mask_throughput", mask_rounds=4, family="calibration",
               mask_vs_hbm=1.2, mask_throughput_GBps=120.0, stream_unmask_GBps=80.0),
    ]
    records.extend(record(method, median=3.0, edge=4.0, freed=500, mask_rounds=4) for method in methods)
    return result(records, config={"partial_length": 256}, states=[], compression=[])


def test_aggregate_mask_window_includes_fast_nonregeneration_attack():
    res = masked_result(["mask_regen_bulk", "mask_regen_cooperative", "mask_cpu_compute"])
    res["records"][-1]["timing_ms"].update(median=0.5, p5=0.5, p95=0.6)
    annotate(res)
    details = {entry["cheat"]: entry for entry in res["analysis"]["mask_window"]}
    assert details["mask_regen_bulk"]["rows"][0]["cheat_misses_deadline"] is True
    aggregate = details["strongest_tested_attack"]
    assert aggregate["rows"][0]["cheat_misses_deadline"] is False
    assert aggregate["rows"][0]["strongest_attack"] == "mask_cpu_compute/s1"
    assert aggregate["rows"][0]["min_gap_ms"] == -1.0
    assert "empty" in aggregate["line"]
    assert "every tested valid memory-freeing attack" in aggregate["line"]


def test_legacy_mask_results_explicitly_have_limited_attack_coverage():
    res = annotate(masked_result(["mask_regen_bulk", "mask_regen_perread", "mask_regen_cooperative"]))
    aggregate = res["analysis"]["mask_window"][-1]
    assert aggregate["limited_attack_coverage"]
    assert set(aggregate["missing_methods"]) == {
        "mask_cpu_compute", "mask_offload_zerocopy", "mask_regen_gpu_bulk",
    }
    assert "mask_cpu_compute" not in aggregate["measured_methods"]
    assert "limited attack coverage" in headline(res)
    assert "mask_cpu_compute p5 ms" not in markdown(res)


def test_aggregate_mask_window_ignores_invalid_and_nonfreeing_attacks():
    res = masked_result(sorted(MASK_ATTACKS))
    res["records"].extend([
        record("future_invalid_attack", median=0.1, freed=500, mask_rounds=4, y_matches_honest=False),
        record("future_nonfreeing_attack", median=0.1, freed=0, mask_rounds=4),
    ])
    annotate(res)
    aggregate = res["analysis"]["mask_window"][-1]
    assert aggregate["rows"][0]["cheat_misses_deadline"] is True
    assert "future_invalid_attack" not in aggregate["measured_methods"]
    assert "future_nonfreeing_attack" not in aggregate["measured_methods"]
    assert set(MASK_ATTACKS) <= set(aggregate["measured_methods"])


def test_mask_coverage_is_checked_at_each_round():
    res = masked_result(sorted(MASK_ATTACKS))
    second_round = masked_result(["mask_regen_bulk"])["records"]
    for measurement in second_round:
        measurement["mask_rounds"] = 8
    res["records"].extend(second_round)
    aggregate = annotate(res)["analysis"]["mask_window"][-1]
    assert aggregate["rows"][0]["limited_attack_coverage"] is False
    assert aggregate["rows"][1]["limited_attack_coverage"] is True
    assert aggregate["limited_attack_coverage"]


def test_headline_prefers_aggregate_mask_summary_but_preserves_details():
    res = annotate(masked_result(["mask_regen_bulk", "mask_cpu_compute"]))
    entries = res["analysis"]["mask_window"]
    text = headline(res)
    aggregate = next(entry for entry in entries if entry["cheat"] == "strongest_tested_attack")
    assert aggregate["line"] in text
    assert text.count("Mask window on") == 1
    for entry in entries:
        assert entry["line"] in summary(res)
        assert entry["line"] in markdown(res)


def test_headline_uses_legacy_mask_summaries_per_state():
    res = annotate(masked_result(["mask_regen_bulk"]))
    entries = res["analysis"]["mask_window"]
    legacy = dict(entries[0], state_kind="weights", line="Legacy weights mask summary")
    entries.append(legacy)
    text = headline(res)
    assert entries[1]["line"] in text
    assert entries[0]["line"] not in text
    assert legacy["line"] in text
    entries.remove(entries[1])
    text = headline(res)
    assert entries[0]["line"] in text
    assert legacy["line"] in text


@pytest.fixture
def plotted_axes(monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.figure import Figure

    axes = []
    original = Figure.savefig

    def capture_axes(self, *args, **kwargs):
        axes.extend(self.axes)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_axes)
    return axes


def test_tradeoff_partial_layouts_keep_signed_extra_times(tmp_path, plotted_axes):
    records = [record()]
    for stride in (1, 4, 32):
        records.extend([
            record("partial_offload", median=0.5, freed=250, stride=stride),
            record("partial_offload", median=1.0, freed=500, stride=stride),
            record("partial_offload", median=2.0, freed=750, stride=stride),
            record("partial_offload", median=9.0, freed=900, stride=stride, chain_length=512),
        ])
    res = annotate(result(records, config={"partial_length": 256}))
    plots(res, tmp_path)
    axis = next(axis for axis in plotted_axes if "extra time, ms" in axis.get_xlabel())
    curves = [line for line in axis.lines if line.get_label().startswith("partial_offload")]
    assert len(curves) == 3
    assert {line.get_linestyle() for line in curves} == {"-", "-.", "--"}
    for curve in curves:
        assert list(curve.get_xdata()) == [-0.5, 0.0, 1.0]
        assert list(curve.get_ydata()) == [25.0, 50.0, 75.0]
    assert any(curve.get_label() == "partial_offload /s4" for curve in curves)
    assert axis.get_xscale() == "symlog"
    assert axis.xaxis.get_transform().linthresh == 1e-3
    zero_line = next(line for line in axis.lines if line.get_label() == "zero extra time")
    assert list(zero_line.get_xdata()) == [0, 0]
    assert "negative = faster" in axis.get_xlabel()
    assert axis.get_xlim()[0] < -0.5


@pytest.mark.parametrize("method", ["compress_cooperative", "hybrid_compress_cooperative", "compress_perread"])
def test_tradeoff_scatter_uses_fastest_layout_per_state_and_chains(method, tmp_path, plotted_axes):
    records = []
    for state in ("kv", "weights"):
        for chains in (1280, 2560):
            attributes = {"state_kind": state, "chains": chains}
            records.extend([
                record(**attributes),
                record(method, median=0.5, freed=500, stride=4, **attributes),
                record(method, median=0.1, freed=500, stride=4, chain_length=512, **attributes),
                record(method, median=0.05, freed=500, stride=4, y_matches_honest=False, **attributes),
            ])
            if method == "compress_perread":
                records.extend([
                    record(method, median=2.0, freed=500, stride=1, **attributes),
                    record(method, median=3.0, freed=500, stride=32, **attributes),
                ])
    res = annotate(result(records, config={"partial_length": 256}))
    plots(res, tmp_path)
    axes = [axis for axis in plotted_axes if "extra time, ms" in axis.get_xlabel()]
    assert len(axes) == 4
    assert {axis.get_title() for axis in axes} == {
        f"{state} state, C = {chains}" for state in ("kv", "weights") for chains in (1280, 2560)
    }
    for axis in axes:
        points = [point for point in axis.collections if point.get_label().startswith(method)]
        assert {point.get_label() for point in points} == {f"{method} /s4"}
        assert len(points) == 1
        for point in points:
            assert point.get_offsets().tolist() == [[-0.5, 50.0]]
        assert axis.get_xlim()[0] < -0.5


def test_tradeoff_global_legend_is_deduplicated_below_facets_and_inside_canvas(tmp_path, plotted_axes):
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from neumann.report import STYLE

    records = []
    for state in ("kv", "weights"):
        for chains, regime in ((1280, "latency"), (40960, "bandwidth")):
            attributes = {"state_kind": state, "chains": chains, "regime": regime}
            records.append(record(**attributes))
            for method in STYLE:
                if method != "honest":
                    records.append(record(method, median=2.0, edge=3.0, freed=500, stride=4, **attributes))
            for method in ("partial_offload", "partial_compress", "partial_comp_offload"):
                for stride in (1, 4, 32):
                    records.append(record(method, median=0.5, freed=500, stride=stride, **attributes))
    res = annotate(result(records, config={"partial_length": 256}))
    plots(res, tmp_path)
    axes = [axis for axis in plotted_axes if "extra time, ms" in axis.get_xlabel()]
    assert len(axes) == 4
    figure = axes[0].figure
    assert len(figure.legends) == 1
    assert all(axis.get_legend() is None for axis in axes)
    legend = figure.legends[0]
    labels = [text.get_text() for text in legend.get_texts()]
    expected = set()
    for axis in axes:
        expected.update(axis.get_legend_handles_labels()[1])
    assert len(labels) == len(expected)
    assert set(labels) == expected
    assert not any("C=" in label or "C =" in label for label in labels)
    assert "s4: 4-lane cooperative" in legend.get_title().get_text()
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    renderer = canvas.get_renderer()
    bounds = legend.get_window_extent(renderer)
    assert figure.bbox.contains(bounds.x0, bounds.y0)
    assert figure.bbox.contains(bounds.x1, bounds.y1)
    for axis in axes:
        assert bounds.y1 < axis.get_tightbbox(renderer).y0
        assert "regime" in axis.get_title()
        assert "-bound" not in axis.get_title()
    assert "latency regime" in headline(res)
    assert "bandwidth regime" in headline(res)
    assert "-bound" not in headline(res)
    assert {measurement["regime"] for measurement in res["records"]} == {"latency", "bandwidth"}


def test_window_plot_does_not_mislabel_p95_fallback(tmp_path, plotted_axes):
    baseline = record()
    baseline["timing_ms"]["n"] = 30
    cheat = record("compress_perread", median=3.0, edge=4.0, freed=500)
    res = annotate(result([baseline, cheat], config={"partial_length": 256}))
    assert res["analysis"]["windows"][0]["honest_edge_stat"] == "p95"
    plots(res, tmp_path)
    axis = next(axis for axis in plotted_axes if axis.get_xlabel().startswith("chain length"))
    labels = [collection.get_label() for collection in axis.collections]
    assert "deadline window (hatched): honest edge .. cheat p5" in labels
    assert not any("p99" in label for label in labels)


def test_window_hatching_does_not_bridge_negative_gap(tmp_path, plotted_axes, monkeypatch):
    from matplotlib.axes import Axes

    records = []
    for length, cheat_time in ((16, 2.0), (64, 1.0), (256, 2.0)):
        records.extend([
            record(chain_length=length),
            record("compress_perread", median=cheat_time, edge=cheat_time + 0.5,
                   freed=500, chain_length=length),
        ])
    calls = []
    original = Axes.fill_between

    def capture_window(self, *args, **kwargs):
        if kwargs.get("label", "").startswith("deadline window"):
            calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "fill_between", capture_window)
    res = annotate(result(records, config={"partial_length": 256}))
    plots(res, tmp_path)
    assert len(calls) == 1
    arguments, options = calls[0]
    assert arguments[0] == [16, 64, 256]
    assert options["where"] == [True, False, True]
    assert options["facecolor"] == "none"
    assert options["hatch"] == "////"
    axis = next(axis for axis in plotted_axes if axis.get_xlabel().startswith("chain length"))
    window = next(collection for collection in axis.collections
                  if collection.get_label().startswith("deadline window"))
    for path in window.get_paths():
        assert not (min(path.vertices[:, 0]) < 64 < max(path.vertices[:, 0]))
    spans = axis.collections[-1].get_segments()
    assert [segment[0][0] for segment in spans] == [16, 256]
    assert {entry["chain_length"]: entry["gap_ms"] for entry in res["analysis"]["windows"]} == {
        16: 0.5, 64: -0.5, 256: 0.5,
    }


def test_mask_tables_and_plots_discover_new_methods(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    from matplotlib.axes import Axes

    methods = ["mask_cpu_compute", "mask_offload_zerocopy", "mask_regen_gpu_bulk", "future_mask_attack"]
    res = masked_result(methods)
    res["records"].extend([record(), record("compress_cooperative", median=3.0, edge=4.0, freed=500)])
    annotate(res)
    text = markdown(res)
    for method in methods:
        assert f"{method} p5 ms" in text
    labels = []
    original = Axes.errorbar

    def capture_labels(self, *args, **kwargs):
        labels.append(kwargs.get("label"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", capture_labels)
    files = plots(res, tmp_path)
    assert set(methods) <= set(labels)
    assert any(path.name.endswith("_mask.png") and path.exists() for path in files)
