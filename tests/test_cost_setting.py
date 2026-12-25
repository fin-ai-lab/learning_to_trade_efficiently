"""The cost a policy head / the supervised model is charged when the command line says nothing: the dynamic EFQ."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))

import pytest  # noqa: E402

from causal_fwm import paths  # noqa: E402
from train_sharpe_decoder import cost_setting  # noqa: E402


def test_default_is_the_dynamic_efq():
    assert cost_setting(None, None) == (1.0, str(paths.EFQ))


def test_none_is_the_flat_cost_of_the_earlier_results():
    assert cost_setting(None, "none") == (0.5, None)
    assert cost_setting(0.25, "none") == (0.25, None)


def test_named_values_rule():
    assert cost_setting(0.5, "/some/dir") == (0.5, "/some/dir")
    assert cost_setting(1.0, str(paths.EFQ)) == (1.0, str(paths.EFQ))


def test_a_share_alone_is_refused():
    """--efq 0.5 meant half the QUOTED spread before the dynamic EFQ: an old command line stops, it does not run at
    half the measured cost."""
    with pytest.raises(SystemExit, match="--efq-by"):
        cost_setting(0.5, None)
    with pytest.raises(SystemExit, match="--efq-by"):
        cost_setting(0.5, None, (0.5, None))


def test_a_finished_model_is_graded_at_its_own_cost(tmp_path):
    assert cost_setting(None, None, (0.5, None)) == (0.5, None)                     # a flat-cost model stays flat
    assert cost_setting(None, None, (1.0, str(tmp_path))) == (1.0, str(tmp_path))   # its own table
    assert cost_setting(None, None, (1.0, "/another/machine/efq")) == (1.0, str(paths.EFQ))
    assert cost_setting(None, "none", (1.0, str(tmp_path))) == (0.5, None)          # what is named rules
