import copy

import pytest

from experiments import report_codec_lines


def make_record(method, family, stride, chains, elapsed, freed):
    samples = [
        dict(
            response_ms=elapsed, paired_honest_ms=1.0, answer="1234", paired_honest_answer="1234",
            paired_answer_matches=True,
        )
        for _ in range(100)
    ]
    return dict(
        method=method, family=family, stride=stride, chains=chains, chain_length=256,
        source_state_sha256="state-hash", samples=samples, n_checked=len(samples),
        y_matches_honest=True, gpu_mem_freed_bytes=freed,
        timing_ms=dict(p5=elapsed, median=elapsed, p95=elapsed, p99=elapsed, n=len(samples)),
        honest_paired_ms=dict(p5=1.0, median=1.0, p95=1.0, p99=1.0, n=len(samples)),
    )


def make_results():
    records = []
    for chains in (1, 32):
        records.append(make_record("honest", "honest", 1, chains, 1.0, 0))
        records.append(make_record("honest", "honest", 4, chains, 0.9, 0))
        records.append(make_record("compress_cooperative", "compress", 4, chains, 2.0, 10))
        records.append(make_record("compress_lines_cooperative", "compress", 4, chains, 1.5, 8))
    checks = [
        dict(what="full_gpu_decode_byte_equality_vs_honest", stride=stride, checked_bytes=64, ok=True)
        for stride in (1, 4)
    ]
    for stride in (1, 4):
        candidate = "compress_lines" if stride == 1 else "compress_lines_cooperative"
        for method in ("honest", candidate):
            for chains, length in ((1, 0), (257, 1), (33, 17)):
                checks.append(dict(
                    what="per_chain_vs_numpy", method=method, stride=stride, chains=chains,
                    chain_length=length, answer="1234", reference_answer="1234", ok=True,
                ))
    result = dict(
        run_status="completed", errors=[], quick=False, profile="h100-cached-experimental",
        states=[dict(kind="kv", sha256="state-hash", bytes=64, truncated_prefix=False)],
        env=dict(gpu_sm_count=1, gpu_max_threads_per_sm=32),
        config=dict(lengths=[256], methods=["honest", "compress_cooperative", "compress_lines_cooperative"]),
        correctness=[dict(checks=checks)],
        records=records,
        compression=[
            dict(codec="bf16_exp4_line_fallback", ratio=64 / 56, raw_bytes=64,
                 compressed_bytes=56, items_bytes=48, codebook_bytes=4, raw_fallback_bytes=4,
                 freed_fraction=0.125, fallback_fraction=0.1),
            dict(codec="bf16_exp4_random_access", ratio=64 / 54, raw_bytes=64,
                 compressed_bytes=54, items_bytes=48, codebook_bytes=4, exception_table_bytes=2,
                 freed_fraction=1 - 54 / 64),
        ],
    )
    archive = dict(
        group_audit=dict(ok=True),
        states=[dict(kind="kv", sha256="state-hash", bytes=64)],
        analysis=dict(windows=[
            dict(state_kind="kv", mask_rounds=0, chains=chains, chain_length=256,
                 best_full_cheat="compress_cooperative/s4", best_full_cheat_p5_ms=2.0, gap_ms=1.1)
            for chains in (1, 32)
        ]),
    )
    return result, archive


def test_report_checks_samples_and_computes_window_shrink():
    result, archive = make_results()
    report_codec_lines.audit(result, archive)
    lines, _ = report_codec_lines.describe_result(result, archive, "results/test.json")
    text = "\n".join(lines)
    assert "shrinks" in text
    assert "1.100 → 0.600" in text
    assert "0.500" in text


def test_report_rejects_wrong_answer_and_missing_coverage():
    result, archive = make_results()
    bad = copy.deepcopy(result)
    bad["records"][0]["samples"][0]["answer"] = "wrong"
    with pytest.raises(ValueError, match="does not match"):
        report_codec_lines.audit(bad, archive)
    bad = copy.deepcopy(result)
    bad["records"].pop()
    with pytest.raises(ValueError, match="method coverage"):
        report_codec_lines.audit(bad, archive)


def test_no_window_shrink_when_fallback_expands():
    result, archive = make_results()
    for record in result["records"]:
        if "lines" in record["method"]:
            record["gpu_mem_freed_bytes"] = -1
    lines, _ = report_codec_lines.describe_result(result, archive, "results/test.json")
    text = "\n".join(lines)
    assert "does not shrink" in text
    assert "does not free memory" in text


def test_faster_attack_does_not_shrink_an_already_absent_window():
    result, archive = make_results()
    for record in result["records"]:
        if record["family"] == "honest":
            record["timing_ms"]["p99"] = 3.0
    lines, _ = report_codec_lines.describe_result(result, archive, "results/test.json")
    text = "\n".join(lines)
    assert "does not shrink" in text
    assert "-1.000 → -1.500" in text


def test_t4_baseline_comparison_is_a_separate_cross_run_observation():
    result, archive = make_results()
    result["profile"] = "t4-cached-experimental"
    line, _ = report_codec_lines.baseline_comparison(result, archive)
    assert "compress_cooperative/s4 2.000" in line
    assert "1.100 | 1.100" in line
