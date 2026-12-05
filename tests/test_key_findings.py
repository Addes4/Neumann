from pathlib import Path

from scripts.key_findings import MARKERS, build


def test_key_findings_come_from_saved_results_and_fill_readme():
    body = build()
    assert body.startswith("1. **Moving or compressing the whole state gets caught.**")
    assert "H100 (6 GPUs)" in body
    readme = Path("README.md").read_text()
    start, end = MARKERS
    assert readme.split(start, 1)[1].split(end, 1)[0].strip() == body
