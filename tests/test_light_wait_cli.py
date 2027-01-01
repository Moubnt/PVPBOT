"""Wait semantics must be explicitly requested before any device setup."""
import pytest
from scripts.train_live import parser, validate_light_wait_scope


def enabled(extra=()):
    return parser().parse_args(['--stage','D_pvp','--control-profile','mobile_defense_light',
        '--movement-decision-seconds','.15','--sprint-decision-seconds','1.4',
        '--light-wait-seconds','1',*extra])


def test_default_preserves_legacy_and_new_layout_requires_explicit_migration():
    old=parser().parse_args([])
    assert old.light_wait_seconds==0 and not old.migrate_light_wait_observation
    validate_light_wait_scope(old)
    validate_light_wait_scope(enabled())
    validate_light_wait_scope(enabled(['--resume','saved_checkpoint','--migrate-light-wait-observation']))
    with pytest.raises(ValueError,match='migration'):
        validate_light_wait_scope(enabled(['--migrate-light-wait-observation']))


@pytest.mark.parametrize('value',['nan','inf','-1','2.1'])
def test_invalid_duration_rejected(value):
    with pytest.raises(ValueError,match='Light wait'):
        validate_light_wait_scope(enabled(['--light-wait-seconds',value]))


@pytest.mark.parametrize('extra',[
    ['--control-profile','joint_defense'], ['--stage','A_roll'],
    ['--movement-decision-seconds','0'], ['--sprint-decision-seconds','0']])
def test_wrong_environment_rejected(extra):
    with pytest.raises(ValueError,match='Light wait'):
        validate_light_wait_scope(enabled(extra))


@pytest.mark.parametrize('flag',['--migrate-lifecycle-observation','--migrate-defense-observation',
    '--migrate-defense-semantics','--migrate-defense-turn'])
def test_simultaneous_migration_rejected(flag):
    with pytest.raises(ValueError,match='migration'):
        validate_light_wait_scope(enabled(['--resume','saved_checkpoint','--migrate-light-wait-observation',flag]))


def test_explicit_option_requires_resumed_enabled_wait_and_separate_initialization():
    validate_light_wait_scope(enabled(['--resume','saved_checkpoint','--light-wait-mode','explicit',
                                      '--initialize-explicit-light-wait']))
    for extra in (['--light-wait-mode','explicit'],
                  ['--resume','saved_checkpoint','--light-wait-mode','explicit','--light-wait-seconds','0'],
                  ['--resume','saved_checkpoint','--initialize-explicit-light-wait'],
                  ['--resume','saved_checkpoint','--light-wait-mode','explicit','--initialize-explicit-light-wait',
                   '--migrate-light-wait-observation']):
        with pytest.raises(ValueError,match='Explicit'):
            validate_light_wait_scope(enabled(extra))


@pytest.mark.parametrize('extra', [
    ['--initial-none-logit-shift','nan'], ['--initial-none-logit-shift','inf'],
    ['--initial-wait-to-none-odds','0'], ['--initial-wait-to-none-odds','nan'],
    ['--initial-none-logit-shift','2'], ['--initial-wait-to-none-odds','.05']])
def test_prior_values_are_finite_and_only_used_once(extra):
    with pytest.raises(ValueError,match='prior'):
        validate_light_wait_scope(enabled(extra))


def test_declared_trainable_none_bias_is_accepted_for_initialization():
    validate_light_wait_scope(enabled(['--resume','saved_checkpoint','--light-wait-mode','explicit',
        '--initialize-explicit-light-wait','--initial-none-logit-shift','2',
        '--initial-wait-to-none-odds','.05']))


def test_disabled_wait_padding_is_explicit_and_requires_compatible_profile():
    validate_light_wait_scope(enabled(['--resume','saved_checkpoint',
        '--light-wait-seconds','0','--append-light-wait-observation']))
    with pytest.raises(ValueError,match='padding'):
        validate_light_wait_scope(parser().parse_args(['--append-light-wait-observation']))
