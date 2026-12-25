"""Phase 39: the performance gate's own logic (tools/perf_gate.py). The valgrind runs themselves happen in CI."""
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import perf_gate as pg  # noqa: E402


def test_results_compare_with_a_relative_tolerance():
    assert pg.close([1.0, 2.0], [1.0 + 1e-10, 2.0], 1e-8)
    assert not pg.close([1.0, 2.0], [1.0 + 1e-6, 2.0], 1e-8)
    assert not pg.close([1.0], [1.0, 2.0], 1e-8)
    assert pg.close([0.0], [1e-14], 1e-8)                  # near zero, an absolute floor


def test_the_golden_file_covers_every_case_and_budgets_every_page_file():
    g = json.load(open(pg.GOLDEN))
    cases = ["kernel_scenario", "garch_fit", "hmm_fit", "factor_fit", "dependence", "ledoit_wolf", "heston_price", "tail_greeks", "svi_surface", "engine_ci"]
    assert sorted(g["cases"]) == sorted(cases)
    assert all(g["cases"][c]["results"] and all(map(lambda x: x == x, g["cases"][c]["results"])) for c in cases)
    for f in pg.ASSETS:
        p = os.path.join(pg.STATIC, f)
        if os.path.exists(p):
            assert pg.gz_size(p) <= g["assets"][f], f"{f} is over its page-weight budget"


@pytest.mark.skipif(not os.environ.get("QRE_PERF"), reason="set QRE_PERF to a built qre_perf to run the workloads")
def test_the_workloads_reproduce_the_golden_results():
    assert pg.main(["--head", os.environ["QRE_PERF"], "--no-count", "--cases", "kernel_scenario,heston_price,dependence"]) == 0
