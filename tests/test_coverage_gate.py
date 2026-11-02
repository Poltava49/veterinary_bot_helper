"""The CI gate must reject exactly 70% and invalid or empty measurements."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture
def gate() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_coverage.py"
    spec = importlib.util.spec_from_file_location("coverage_gate", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("covered", "total", "expected"),
    [
        (69, 100, False),
        (70, 100, False),
        (71, 100, True),
        (70001, 100000, True),
        (100, 100, True),
    ],
)
def test_strict_threshold(
    gate: ModuleType, tmp_path: Path, covered: int, total: int, expected: bool
) -> None:
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": covered,
                    "num_statements": total,
                    "covered_branches": 0,
                    "num_branches": 0,
                }
            }
        )
    )
    assert gate.check_coverage(report) is expected


def test_uncovered_branches_count_towards_threshold(gate: ModuleType, tmp_path: Path) -> None:
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": 70,
                    "num_statements": 70,
                    "covered_branches": 0,
                    "num_branches": 30,
                }
            }
        )
    )
    assert gate.check_coverage(report) is False


@pytest.mark.parametrize(("covered", "total"), [(0, 0), (-1, 10), (11, 10), (True, 10)])
def test_invalid_counts_fail(gate: ModuleType, tmp_path: Path, covered: int, total: int) -> None:
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": covered,
                    "num_statements": total,
                    "covered_branches": 0,
                    "num_branches": 0,
                }
            }
        )
    )
    with pytest.raises(ValueError):
        gate.check_coverage(report)
