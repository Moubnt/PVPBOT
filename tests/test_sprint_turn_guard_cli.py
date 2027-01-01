from unittest.mock import patch

import pytest

from scripts.train_live import main, parser


def test_guard_is_explicit_and_mobile_only_before_game_startup():
    assert not parser().parse_args([]).sprint_turn_guard
    assert parser().parse_args(["--sprint-turn-guard"]).sprint_turn_guard
    for stage, profile in [("A_roll", "joint_defense"), ("D_pvp", "standard")]:
        with patch("scripts.train_live.require_cuda") as startup:
            with pytest.raises(ValueError, match="sprint turn guard requires"):
                main(["--stage", stage, "--control-profile", profile, "--sprint-turn-guard"])
        startup.assert_not_called()
