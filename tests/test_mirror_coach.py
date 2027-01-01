"""Offline, real peer masks and synthetic observations. No process or key submission."""
from copy import deepcopy
import importlib.util
from pathlib import Path
from random import Random
import time
from zipfile import ZipFile
import json

import pytest

from pvpbot2.full_opponent_resources import load_full_resources
from pvpbot2.frozen_model_opponent import LifecycleObservation
from pvpbot2.input_runtime import InputRuntime
from pvpbot2.mirror_coach import CONFIGS, STYLE, verify_archive
from tests.test_full_opponent_backend import active_row
from tests.test_input_runtime import FakeBackend, FakeLock
from tests.test_full_pvp_env import rows

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('night_coaches', ROOT/'runs/analysis/night79/coaches.py')
coaches = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(coaches)
IDLE = 10000000
LIGHT = 27032000
RUN = 10020210


def build(profile, second=False):
    _, bundle, actor = coaches.verify(profile, second=second)
    path = ROOT/bundle['manifest_path']
    with ZipFile(path.parent/'model.zip') as z:
        assert z.namelist() == ['rule.json']
        assert not json.loads(z.read('rule.json'))['policy_weights']
    resource = load_full_resources(ROOT, path, actor, json.loads((ROOT/bundle['equipment_path']).read_bytes()),
        manifest_sha256=bundle['manifest_sha256'], equipment_sha256=coaches.GEAR_SHA,
        verification=dict(load_started_at=time.perf_counter()))
    assert set(resource.adapters) == {STYLE}
    a = resource.adapter
    assert a.policy is a.coverage is a.runtime is None
    assert a.rule.config == actor['rule_opponent'] and a.backend.fixed_normalization() == actor['normalization']
    log = []
    a.bind(InputRuntime(FakeBackend(), exclusive_lock=FakeLock(), full_tactics=True), log.append)
    a.reset('one', seed=3, identities=(11,12), equipment=None)
    return a, log


def simulate(profile, sequence, second=False):
    a, log = build(profile, second)
    for source, data in zip(rows(enemy_death=None, count=len(sequence)), sequence):
        gap, foe, phase, own = data
        r = active_row(a, source, held=('w','space') if own == RUN else (), anim=own)
        r['slots'][1].update(position_x=gap, animation_internal_id=foe, animation_a=foe,
             animation_b=foe, animation_clock_status='observed', animation_elapsed_seconds=phase)
        a.observe(r, round_id='one', lifecycle=LifecycleObservation(r['read_ended']))
        assert a.current.combat_available
        a.prepare(now=r['read_ended'], deterministic=False, blocked=False)
        sample = a.backend.sample
        assert all(sample.actual_mask[i+v] for i,v in zip((0,9,12),sample.sampled_action))
        assert sample.log_probability == 0
        a.backend.sample = None
        a.backend.step_count += 1
    result = [e for e in log if e['event']=='coach_decision']
    for e in result:
        assert e['opponent_private'] and not e['learning'] and e['exclude_from_policy_inputs']
        if e['enemy_sample_at'] is not None:
            assert e['observed_at']-e['enemy_sample_at'] >= a.rule.lag-1e-8
    return result


def test_coach_bait_and_punish():
    events = simulate('retreat', [(4.1-i*.1, RUN,.1,IDLE) for i in range(12)]
        + [(3.62,LIGHT,.1,IDLE)]*10 + [(3.04,LIGHT,.59,IDLE)]*9)
    assert any(e['reason']=='bait' and e['action'][0] in (3,6,7) for e in events), events
    assert any(e['reason']=='punish' and e['action'][2]==2 for e in events), events


def test_coach_intercepts_approach_and_uses_delayed_observation():
    events = simulate('intercept', [(4.5-i*.11, RUN,.2,IDLE) for i in range(24)])
    assert any(e['reason']=='intercept' and e['action'][2]==2 for e in events), events
    assert events[0]['reason']=='observe'


def test_coach_probe_only_presses_after_confirmed_attack():
    opening = [(3.8,IDLE,.1,IDLE)]*17
    events = simulate('probe', opening + [(3.8,IDLE,.1,LIGHT)]*20 + [(3.8,IDLE,.1,IDLE)]*12)
    assert any(e['reason']=='offer_whiff' and e['action'][2]==2 for e in events), events
    assert any(e['reason']=='press_unanswered' and e['action'][0]==1 for e in events), events
    no_attack = simulate('probe', opening*3)
    assert not any(e['reason']=='press_unanswered' for e in no_attack)
    reply = simulate('probe', opening + [(3.8,LIGHT,.12,LIGHT)]*20 + [(3.8,LIGHT,.12,IDLE)]*12)
    assert not any(e['reason']=='press_unanswered' for e in reply)


@pytest.mark.parametrize('p', CONFIGS)
def test_coach_frame_masks_and_reaction_mixture(p):
    rng = Random(3)
    simulate(p, [(rng.uniform(1.4,5.8),rng.choice([LIGHT,IDLE,27110,RUN]),rng.uniform(.04,.50),
                   rng.choice([IDLE,RUN,LIGHT])) for _ in range(65)])
    a, _ = build(p)
    lags = set()
    for seed in range(12):
        a.rule.reset(seed=seed, round_id=str(seed), emit=lambda e:None)
        lags.add(a.rule.lag)
        assert not a.rule.history and not a.rule.counts
    assert len(lags) >= 2


def test_coach_manifest_rejects_mismatch():
    path, _, cfg = coaches.verify('retreat')
    for patch in (dict(rule_opponent=CONFIGS['probe']),dict(paired_sampling=True),
                  dict(script_only=False), dict(learning=True)):
        with pytest.raises(ValueError):
            verify_archive(dict(deepcopy(cfg), **patch), path.parent/'model.zip')


@pytest.mark.parametrize('p', CONFIGS)
def test_reactive_practice_masks_and_recovery(p):
    rng=Random(39)
    simulate(p, [(rng.uniform(1.4,5.8),rng.choice([LIGHT,IDLE,27111,RUN]),rng.uniform(.04,.50),
                   rng.choice([IDLE,RUN,LIGHT])) for _ in range(70)], second=True)
    a,_=build(p,second=True)
    rule=a.rule
    rule.body={'animation_id':27032000,'elapsed_s':.58}
    rule.row={'slots':[{'position_x':9.3,'position_z':-9}],'input':{'held':[]}}
    mask=[True]*32
    chosen,reason=rule._choose(a.backend,mask,1.,(.82,2.6,False,'threat',LIGHT))
    assert reason=='escape_cancel' and chosen==(1,0,1)
    assert rule._choose(a.backend,mask,1.03,(.86,2.6,False,'threat',LIGHT))[0][2]==0
