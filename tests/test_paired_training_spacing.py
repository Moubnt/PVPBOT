import time
from types import SimpleNamespace

import pytest

from scripts.game_worker import walk_training_spacing
from pvpbot2.live_env import LiveBackend


def pair(distance, hp=100):
    stamp=time.perf_counter()
    return dict(read_ended=stamp, slots=[
        dict(valid=True,local_id=11,hp=hp,position_x=0.,position_z=0.,
             lock_target_handle=22,sample_ended=stamp),
        dict(valid=True,local_id=22,hp=120,position_x=distance,position_z=0.,sample_ended=stamp)])


def test_peer_walk_uses_only_radial_key_and_releases_at_target():
    samples=iter(pair(x) for x in [4.83,5.3,5.9])
    events=[]
    proof=walk_training_spacing(6.,read=lambda:next(samples),check=lambda:None,
        press=events.append,release=lambda:events.append("release"),wait=lambda _:False)
    assert events==["s","release"]
    assert proof["observed_m"]==5.9 and proof["target_m"]==6.


@pytest.mark.parametrize("failure",["hurt","lost_lock","cancel","timeout"])
def test_peer_walk_releases_on_interruption(failure):
    changed=pair(5,90 if failure=="hurt" else 100)
    if failure=="lost_lock":
        changed["slots"][0]["lock_target_handle"]=None
    samples=iter([pair(4.8),changed]);times=iter([0.,0.,6.] if failure=="timeout" else [0.,0.,0.1])
    events=[]
    with pytest.raises((RuntimeError,TimeoutError)):
        walk_training_spacing(6.,read=lambda:next(samples),check=lambda:None,
            press=events.append,release=lambda:events.append("release"),
            wait=lambda _:failure=="cancel",clock=lambda:next(times))
    assert events==["s","release"]


@pytest.mark.parametrize("training,reason,healthy", [(True,"spacing",True),(False,"spacing",True),
                                                     (True,"different",True),(True,"spacing",False),
                                                     ("exam","spacing",True),("exam","different",True),
                                                     ("exam","spacing",False)])
def test_host_handoff_requires_original_wall_failure_and_both_receipts(training,reason,healthy,monkeypatch):
    monkeypatch.delenv("PVPBOT2_EXAM_SPACING_RECOVERY",raising=False)
    target=6.
    if training=="exam":
        monkeypatch.setenv("PVPBOT2_EXAM_SPACING_RECOVERY","f27_library")
        target=3.5
    events=[];calls=[]
    partner=SimpleNamespace(round=7, latest=None)
    def command(mode,options):
        calls.append((mode,options))
        if "training_spacing_m" in options:
            partner.latest=dict(maintenance_proof=dict(command_seq=len(calls),round_id=7,
                training_spacing=dict(target_m=target,identities=[21,31])))
        return len(calls)
    partner.command=command
    partner.reached=lambda *_:True
    err="TimeoutError('positioning distance unavailable')" if reason=="spacing" else "lock lost"
    def fail():
        raise RuntimeError(err)
    local=SimpleNamespace(row=pair(3.),start_maintenance=lambda *a,**k:None,maintenance_done=lambda:True,
                          finish_maintenance=fail,worker_result=dict(error=err,spacing_probes=[{}]))
    rows=iter([pair(4.7),pair(target+.05,100 if healthy else 90)])
    backend=SimpleNamespace(partner=partner,local=local,defense_mode=True,defense_start_distance=target,
        training_spacing_recovery=training is True,_distance=lambda x:x["slots"][1]["position_x"],
        _tick=lambda:next(rows),_clear_roll_primitive=lambda _:None,_wait=lambda condition,*_:condition(),
        emit=lambda event,**values:events.append((event,values)))
    if training and reason=="spacing" and healthy:
        LiveBackend._prepare(backend)
        assert calls[1][1]["training_spacing_m"]==target
        assert events[0][1]["local"]["distance_final"]==target+.05
    else:
        with pytest.raises(RuntimeError):
            LiveBackend._prepare(backend)
        assert not events
        assert len(calls)==(2 if training and reason=="spacing" else 1)
