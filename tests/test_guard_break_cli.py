"""The new cost survives resume and can be explicitly disabled without a device."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.train_live import parser, resolve_guard_break_cost_hp


def arguments(tmp_path, value=None, stage='D_pvp', resume=None):
    return SimpleNamespace(root=tmp_path, resume=resume, stage=stage, guard_break_cost_hp=value)


def test_parser_omission_preserves_inheritance():
    assert parser().parse_args([]).guard_break_cost_hp is None
    assert parser().parse_args(['--guard-break-cost-hp', '1500']).guard_break_cost_hp == 1500


def test_new_run_and_old_manifest_default_to_zero(tmp_path):
    assert resolve_guard_break_cost_hp(arguments(tmp_path)) == 0
    source=tmp_path/'source';source.mkdir()
    (source/'manifest.json').write_text(json.dumps({'manifest': {'actual_live_configuration': {}}}))
    assert resolve_guard_break_cost_hp(arguments(tmp_path,resume=Path('source'))) == 0


def test_inheritance_and_explicit_zero_do_not_change_source(tmp_path):
    source=tmp_path/'source';source.mkdir()
    file=source/'manifest.json'
    file.write_text(json.dumps({'manifest': {'actual_live_configuration': {'guard_break_cost_hp': 1500}}}))
    original=file.read_bytes()
    assert resolve_guard_break_cost_hp(arguments(tmp_path,resume=source)) == 1500
    assert resolve_guard_break_cost_hp(arguments(tmp_path,value=0,resume=source)) == 0
    assert file.read_bytes() == original


@pytest.mark.parametrize('value',[-1,float('nan'),float('inf'),True])
def test_invalid_explicit_cost_is_rejected(tmp_path,value):
    with pytest.raises((ValueError,TypeError)):
        resolve_guard_break_cost_hp(arguments(tmp_path,value=value))


def test_invalid_saved_cost_and_non_D_positive_cost_are_rejected(tmp_path):
    source=tmp_path/'source';source.mkdir()
    (source/'manifest.json').write_text(json.dumps({'manifest': {'actual_live_configuration': {'guard_break_cost_hp': -1}}}))
    with pytest.raises(ValueError):
        resolve_guard_break_cost_hp(arguments(tmp_path,resume=source))
    with pytest.raises(ValueError,match='D_pvp'):
        resolve_guard_break_cost_hp(arguments(tmp_path,value=1500,stage='A_roll'))
    assert resolve_guard_break_cost_hp(arguments(tmp_path,value=0,stage='A_roll')) == 0
