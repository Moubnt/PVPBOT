"""Reject unsupported live-settlement scope before CUDA or any game startup."""
from unittest.mock import patch

import pytest

from scripts.train_live import main, parser


def test_live_settlement_explicit_opt_in():
    assert parser().parse_args([]).defense_live_settlement is False
    assert parser().parse_args(['--stage', 'D_pvp', '--control-profile', 'roll_defense',
                                '--defense-live-settlement']).defense_live_settlement is True


@pytest.mark.parametrize('stage,profile', [('A_roll', 'roll_defense'), ('D_pvp', 'standard'),
                                        ('D_pvp', 'mobile_defense_light')])
def test_other_profiles_rejected_before_startup(stage, profile):
    with patch('scripts.train_live.require_cuda') as startup:
        with pytest.raises(ValueError, match='requires D_pvp roll_defense'):
            main(['--stage', stage, '--control-profile', profile, '--defense-live-settlement'])
    startup.assert_not_called()
