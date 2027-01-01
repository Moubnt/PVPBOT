"""Placement argument validation without game startup."""
from unittest.mock import patch

import pytest

from scripts.train_live import main, parser


def test_default_distance_preserves_existing_placement():
    assert parser().parse_args([]).defense_start_distance == 1.0


@pytest.mark.parametrize("style", ["close_mixed_release_focus_v1", "close_mixed_timing_focus_v1"])
def test_focus_style_is_explicitly_admitted_by_train_cli(style):
    parsed = parser().parse_args(["--stage", "D_pvp", "--opponent-styles", style])
    assert parsed.opponent_styles == [style]
    assert parser().parse_args([]).opponent_styles == ["pressure"]


@pytest.mark.parametrize("distance", [".49", "4.01", "nan", "inf"])
def test_invalid_distance_rejected_before_cuda(distance):
    with patch("scripts.train_live.require_cuda") as startup:
        with pytest.raises(ValueError, match="between 0.5 and 4"):
            main(["--defense-start-distance", distance])
    startup.assert_not_called()


def test_custom_distance_requires_defense_profile():
    with patch("scripts.train_live.require_cuda") as startup:
        with pytest.raises(ValueError, match="D defense"):
            main(["--defense-start-distance", "2"])
    startup.assert_not_called()
