"""The optional GIL interval experiment never starts a game in these tests."""
import json
import sys
from unittest.mock import patch

import pytest

from scripts.train_live import main, parser


def test_default_is_noop():
    original = sys.getswitchinterval()
    assert parser().parse_args([]).python_switch_interval is None
    with patch("scripts.train_live._main", return_value=0) as run, \
            patch("scripts.train_live.sys.setswitchinterval") as set_interval:
        assert main([]) == 0
    set_interval.assert_not_called()
    assert run.call_args.kwargs["runtime_metadata"]["effective_seconds"] == original
    assert sys.getswitchinterval() == original


@pytest.mark.parametrize("fail", [False, True])
def test_requested_interval_is_scoped_and_restored_with_evidence(tmp_path, fail):
    original = sys.getswitchinterval()
    output = tmp_path / "runtime.json"

    def run(args, *, runtime_metadata):
        assert sys.getswitchinterval() == pytest.approx(.001)
        assert runtime_metadata["original_seconds"] == original
        runtime_metadata["evidence_file"] = str(output)
        if fail:
            raise RuntimeError("stage_zero_fixture_failure")
        return 0

    with patch("scripts.train_live._main", side_effect=run):
        if fail:
            with pytest.raises(RuntimeError, match="stage_zero_fixture_failure"):
                main(["--python-switch-interval", ".001"])
        else:
            assert main(["--python-switch-interval", ".001"]) == 0
    assert sys.getswitchinterval() == original
    report = json.loads(output.read_text())
    assert report["effective_seconds"] == pytest.approx(.001)
    assert report["original_seconds"] == report["restored_seconds"] == original
    assert report["control_period_and_safety_guards_changed"] is False


@pytest.mark.parametrize("invalid", ["0", "-1", "nan", "inf"])
def test_invalid_interval_fails_before_work(invalid):
    original = sys.getswitchinterval()
    with patch("scripts.train_live._main") as run:
        with pytest.raises(ValueError, match="finite and positive"):
            main(["--python-switch-interval", invalid])
    run.assert_not_called()
    assert sys.getswitchinterval() == original
