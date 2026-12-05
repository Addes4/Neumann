from neumann.report import honest_records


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
