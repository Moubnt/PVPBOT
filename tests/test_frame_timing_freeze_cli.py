from unittest.mock import patch

import pytest

from scripts.train_live import main, parser


def test_training_scope_is_explicit():
    assert parser().parse_args([]).freeze_frame_timing_features is False
    args = parser().parse_args(['--mode', 'train', '--stage', 'D_pvp',
        '--control-profile', 'roll_defense', '--resume', 'existing', '--freeze-frame-timing-features'])
    assert args.freeze_frame_timing_features is True


@pytest.mark.parametrize('options', [[], ['--mode', 'evaluate'], ['--control-profile', 'standard'],
                                    ['--stage', 'A_roll']])
def test_invalid_explicit_scope_rejected_before_cuda(options):
    base = ['--mode', 'train', '--stage', 'D_pvp', '--control-profile', 'roll_defense']
    if options:
        base += ['--resume', 'existing'] + options
    with patch('scripts.train_live.require_cuda') as startup:
        with pytest.raises(ValueError, match='requires resumed D_pvp roll_defense training'):
            main(base + ['--freeze-frame-timing-features'])
    startup.assert_not_called()
