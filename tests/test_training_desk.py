import io
import json
import socket
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

from pvpbot2 import training_desk as desk,desk_metrics,desk_assistant
from scripts import desk_worker

@pytest.mark.parametrize('transient', [True, False])
def test_save_handles_windows_reader_and_preserves_old_state(tmp_path, monkeypatch, transient):
    target = tmp_path/'state.json'
    desk.save(target, {'version': 1})
    replace = desk.os.replace
    calls = []
    def shared_once(source, dest):
        calls.append(source)
        if len(calls) == 1:
            error = PermissionError('destination in use')
            error.winerror = 32 if transient else 19
            raise error
        replace(source, dest)
    monkeypatch.setattr(desk.os, 'replace', shared_once)
    if transient:
        desk.save(target, {'version': 2})
        assert len(calls) == 2
    else:
        with pytest.raises(PermissionError):
            desk.save(target, {'version': 2})
    assert desk.read(target) == {'version': 2 if transient else 1}
    assert list(tmp_path.iterdir()) == [target]

def test_create_weapon_persists_without_claiming_equipped(tmp_path,monkeypatch):
    monkeypatch.setattr(desk,'LOCAL',tmp_path)
    key=desk.new_weapon('风暴足巨剑')
    assert desk.weapons()[key]['name']=='风暴足巨剑'
    with pytest.raises(ValueError):desk.new_weapon('风暴足巨剑')
    with pytest.raises(ValueError,match='录像'):desk.match_plan(desk.MIRROR,key,False)
    assert not (tmp_path/'equipment.json').exists()

def test_nonmirror_needs_its_own_training_adapter(tmp_path,monkeypatch):
    monkeypatch.setattr(desk,'LOCAL',tmp_path)
    key=desk.new_weapon('另一把')
    desk.save(tmp_path/'matchups'/f'{desk.MIRROR}--{key}.json',{'weapons':[desk.MIRROR,key],'trainer':'duel328'})
    with pytest.raises(ValueError,match='训练陪练'):desk.match_plan(desk.MIRROR,key,True)

def test_old_selection_preserves_only_peer_weapon(tmp_path,monkeypatch):
    monkeypatch.setattr(desk,'LOCAL',tmp_path)
    key=desk.new_weapon('风暴足巨剑')
    desk.save(tmp_path/'selection.json',[key,key])
    assert desk.selected_weapons()==[desk.MIRROR,key]
    assert desk.read(tmp_path/'selection.json')==desk.selected_weapons()
    with pytest.raises(ValueError,match='固定'):desk.match_plan(key,key,False)
    with pytest.raises(ValueError,match='只能核验'):
        desk.check_equipment_step('equipment','host',{'click':[3,4]})

def test_node_discovered_but_http_stalled_is_visible(tmp_path,monkeypatch):
    monkeypatch.setattr(desk,'STATE',tmp_path)
    monkeypatch.setattr(desk,'Peer',Mock(side_effect=TimeoutError('timed out')))
    monkeypatch.setattr(desk,'transport_probe',lambda:{'tcp_connected':True,'udp_matches_saved_identity':True})
    with pytest.raises(RuntimeError,match='TCP 已连接'):
        desk.Coordinator(lambda _:None).probe()
    receipt=desk.read(tmp_path/'connection.json')
    assert not receipt['ok'] and receipt['transport']['tcp_connected']

def test_final_equipment_step_requires_identity(tmp_path,monkeypatch):
    monkeypatch.setattr(desk,'LOCAL',tmp_path)
    ids=[desk.MIRROR,'other']
    version='b'*32
    desk.save(tmp_path/'matchups'/f'{ids[0]}--{ids[1]}.json',
              {'weapons':ids,'profile':version,'equipment':[['host','a'],['peer','a']]})
    for role,weapon in zip(('host','peer'),ids):
        desk.save(tmp_path/'recipes'/version/role/'recipe.json',{'calibrated':True,'steps':{'a':{'after':{},'weapon_id':weapon}}})
    assert desk.match_plan(*ids,False)['weapons']==ids
    desk.save(tmp_path/'recipes'/version/'peer/recipe.json',{'calibrated':True,'steps':{'a':{'after':{},'weapon_id':ids[0]}}})
    with pytest.raises(ValueError,match='实际武器'):desk.match_plan(*ids,False)

def test_archive_exams_alert_only_same_matchup():
    groups=[]
    for d in sorted((desk.ROOT/'runs/live').glob('spacing357_promote1387_set*_a01')):
        frozen=desk.read(d/'evaluations/frozen.json')
        groups.extend(desk_metrics.panels(frozen,desk.read(d/'configuration.json'),'main'))
    a,b=groups
    assert a['outcomes']['win']==3 and b['outcomes'].get('win',0)==0
    assert desk_metrics.declining(a,b)
    assert not desk_metrics.declining(a,{**b,'protocol':'new weapon'})

def test_key_protection_and_fixed_api_choices(tmp_path):
    key=tmp_path/'secret.dpapi'
    desk_assistant.save_key(key,'dummy-test-value')
    assert b'dummy-test-value' not in key.read_bytes()
    def reply(result):
        def send(req,timeout):
            assert req.full_url==desk_assistant.ENDPOINT and req.get_header('Authorization')=='Bearer dummy-test-value'
            return io.BytesIO(json.dumps({'choices':[{'message':{'content':json.dumps(result)}}]}).encode())
        return send
    assert desk_assistant.advise(key,{},['stop'],opener=reply({'action':'stop','summary':'停'}))['action']=='stop'
    with pytest.raises(ValueError):desk_assistant.advise(key,{},['stop'],opener=reply({'action':'restart_pair_once','summary':''}))

def test_ds_retries_one_unsubmitted_request_only(tmp_path):
    key=tmp_path/'test.dpapi'
    desk_assistant.save_key(key,'dummy-test-value')
    reply={'choices':[{'message':{'content':json.dumps(dict(action='report',summary='ok'))}}]}
    denied=urllib.error.URLError(ConnectionRefusedError(10061,'sensitive proxy details'))
    dns=urllib.error.URLError(socket.gaierror(socket.EAI_AGAIN,'sensitive DNS details'))
    for failure in (denied,dns):
        transport=Mock(side_effect=[failure,io.BytesIO(json.dumps(reply).encode())])
        assert desk_assistant.advise(key,{},['report'],opener=transport)['summary']=='ok'
        assert transport.call_count==2 and transport.call_args.kwargs['timeout']<20
        assert 'sensitive' not in desk_assistant.failure_reason(failure)
    transport=Mock(side_effect=denied)
    with pytest.raises(urllib.error.URLError):desk_assistant.advise(key,{},['report'],opener=transport)
    assert transport.call_count==2

def test_ds_does_not_duplicate_uncertain_or_declined_requests(tmp_path):
    key=tmp_path/'test.dpapi'
    desk_assistant.save_key(key,'dummy-test-value')
    declined=urllib.error.HTTPError('https://example.test/path',401,'sensitive',None,None)
    for failure in (declined,urllib.error.URLError(TimeoutError('sensitive'))):
        transport=Mock(side_effect=failure)
        with pytest.raises(urllib.error.URLError):desk_assistant.advise(key,{},['report'],opener=transport)
        assert transport.call_count==1
        assert 'sensitive' not in desk_assistant.failure_reason(failure)
    assert desk_assistant.failure_reason(declined)=='HTTP 401'

def test_video_record_and_finish(tmp_path,monkeypatch):
    from PIL import Image,ImageGrab
    import cv2
    calls=[]
    def grab():
        calls.append(1)
        if len(calls)==2:(tmp_path/'finish').touch()
        return Image.new('RGB',(160,100),'green')
    monkeypatch.setattr(ImageGrab,'grab',grab)
    desk_worker.desktop_video(tmp_path,lambda:None,5)
    clips=desk.read(tmp_path/'clips.json')
    assert clips[0]['frames']==2
    cap=cv2.VideoCapture(str(tmp_path/clips[0]['file']))
    try:assert cap.read()[0]
    finally:cap.release()

def test_recovery_budget_and_stop(tmp_path,monkeypatch):
    ctl=Mock(spec=['assert_no_local_controller','stop_reason','authenticated_peer'])
    ctl.stop_reason.return_value=None
    monkeypatch.setattr(desk,'legacy',lambda:ctl)
    monkeypatch.setattr(desk,'STATE',tmp_path)
    monkeypatch.setattr(desk,'Peer',Mock())
    monkeypatch.setattr(desk,'checks',Mock())
    monkeypatch.setattr(desk,'read',lambda _:dict(status='completed_cycle',cycle=48))
    monkeypatch.setattr(desk,'match_plan',lambda *args:{'profile':'b'*32,'preparation':[['host','menu']],'equipment':[],'ready':[]})
    calls=[]
    class FailedWorker:
        def __init__(self,peer,role,action,**kw):self.action=action;calls.append((role,action))
        def wait(self,timeout,guard):
            if self.action=='step':raise RuntimeError('unknown menu')
    monkeypatch.setattr(desk,'Worker',FailedWorker)
    c=desk.Coordinator(lambda e:None)
    monkeypatch.setattr(c,'ask',lambda e,options,default:default)
    with pytest.raises(InterruptedError):c.operate('a','b',True)
    assert calls.count(('host','restart'))==calls.count(('peer','restart'))==2
    calls.clear()
    c.cancel.set()
    with pytest.raises(InterruptedError):c.operate('a','b',True)
    assert not calls

def test_release_inputs_on_interrupt(tmp_path,monkeypatch):
    from pynput import keyboard
    keys=Mock()
    monkeypatch.setattr(keyboard,'Controller',lambda:keys)
    monkeypatch.setattr(desk_worker,'visible',lambda box,_:box['match'])
    monkeypatch.setattr(desk_worker,'game_foreground',lambda _:True)
    def interrupted(delay):raise InterruptedError('stop')
    monkeypatch.setattr(desk_worker.time,'sleep',interrupted)
    with pytest.raises(InterruptedError):
        desk_worker.execute_step({'before':{'match':True},'after':{'match':False},'key':'e','label':'test'},
                                 tmp_path,Path('game.exe'),lambda:None)
    keys.release.assert_called_once_with('e')

def test_compile_recording_to_switchable_equipment_profile(tmp_path,monkeypatch):
    import cv2
    import numpy as np
    from scripts.desk_calibrate import compile_recording
    monkeypatch.setattr(desk,'LOCAL',tmp_path/'config')
    other=desk.new_weapon('风暴足巨剑')
    video=tmp_path/'demo.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),8,(100,80))
    frame=np.zeros((80,100,3),dtype=np.uint8)
    frame[10:25,12:20]=255
    writer.write(frame)
    writer.release()
    box={'video':str(video),'frame':0,'rect':[4,4,30,30]}
    spec={'weapons':[desk.MIRROR,other],'equipment':[['host','verify'],['peer','verify']]}
    for role,weapon in zip(('host','peer'),spec['weapons']):
        spec[role]={'game_exe':'example','launcher':'example',
                    'steps':{'verify':{'after':box,'label':'装备核验','weapon_id':weapon}}}
    source=tmp_path/'spec.json'
    desk.save(source,spec)
    version=compile_recording(source)
    assert (desk.LOCAL/'recipes'/version/'peer/0_after.png').is_file()
    assert desk.match_plan(desk.MIRROR,other,False)['profile']==version

def test_carry_only_settled_phase_debt(tmp_path,monkeypatch):
    from scripts import desk_reconcile as rec
    from types import SimpleNamespace
    jobs=tmp_path/'runs/jobs/spacing328_c049_main_clone_chain'
    chain=jobs/'progress.json'
    run=tmp_path/'runs/live/test'
    run.mkdir(parents=True)
    cp=tmp_path/'runs/live/example_checkpoint'
    bundle=str(tmp_path/'runs/frozen_opponents/example/bundle.json')
    item={'role':'main','phase':'main_clone','chain':str(chain),'completed_batches':2,'checkpoint':str(cp),'policy_version':1400}
    ledger={'cycle':49,'status':'needs_review','current_phase':'main_clone','next_phase':'main_clone',
            'current_chain':str(chain),'history':[item],'main_checkpoint':str(cp),'clone_bundle':bundle,'main_PPO_updates':314}
    file=tmp_path/'ledger.json'
    desk.save(file,ledger)
    plan=tmp_path/'plan.json'
    desk.save(plan,{'updates':{'main_clone':4}})
    receipt={'completed_batches':2,'latest_recoverable_candidate':str(cp),'status':'interrupted',
             'current_run':str(run),'fixed':{'target_batches':4,'frozen_opponent_bundle':bundle,'frozen_opponent_bundle_sha256':'aaa'}}
    desk.save(chain.with_name('completion.json'),receipt)
    fake=SimpleNamespace(acquire_supervisor_lock=Mock(),assert_no_local_controller=Mock(),stop_reason=lambda root:None,
                         assert_local_release=Mock(),authenticated_peer=Mock(),verify_checkpoint=lambda path:{'policy_version':1400})
    for attr,value in [('ROOT',tmp_path),('STATE',tmp_path/'desk'),('LEDGER',file),('PLAN',plan),('ctl',fake),
                       ('sha',lambda _: 'aaa'),('phase_command',lambda *a:(None,None,['--frozen-opponent-bundle',bundle,'--opponent-update-counts','2']))]:
        monkeypatch.setattr(rec,attr,value)
    rec.reconcile(49)
    result=desk.read(file)
    assert result['remaining_updates']=={'main_clone':2} and result['main_PPO_updates']==314
    with pytest.raises(ValueError):rec.reconcile(49)
