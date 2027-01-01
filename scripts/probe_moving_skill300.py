"""Bounded Skill recovery-layer probe, preserving independent raw double reads."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]
import run_long265 as supervisor
from pvpbot2.local_game import LocalGame
from pvpbot2.input_runtime import ActionRequest
from pvpbot.memory import elden_ring as memory
from probe_animation_ring import capture_slot,layout_from
out=ROOT/'runs/p0'/('moving_skill300_'+sys.argv[1]);assert not out.exists() and not (ROOT/'runs/STOP').exists()
supervisor.assert_no_local_controller();supervisor.authenticated_peer()
game=LocalGame(ROOT,out,capture=True,full_tactics=True,resource_tactics=True,control_period_s=1/30)
reader=None;raw=[];result={'PPO_updates':0,'purpose':'mechanical Skill/movement layered observation'}
try:
    game.start();game.resume();reader=memory.EldenRingMemoryReader(trusted_initial_full_slots=())
    row=game.tick()
    if row['slots'][0]['fp']<10:
        game.runtime.submit(ActionRequest('prepare_blue',direction=0,sprint=0,tactic=15,policy_version='mechanical'))
        deadline=time.perf_counter()+3
        while time.perf_counter()<deadline:row=game.tick()
    assert row['slots'][0]['fp']>=10
    result['initial_fp']=row['slots'][0]['fp']
    game.runtime.submit(ActionRequest('moving_skill',direction=0,sprint=0,tactic=6,policy_version='mechanical'))
    start=time.perf_counter();deadline=start+5;index=-1
    while time.perf_counter()<deadline:
        row=game.tick();elapsed=time.perf_counter()-start
        if elapsed>=2.1:
            n=min(7,int((elapsed-2.1)/.15))
            if n!=index:
                game.runtime.submit(ActionRequest('move_'+str(n),direction=(1,5,2,6,3,7,4,8)[n],sprint=1,tactic=0,policy_version='mechanical'))
                index=n
        raw.append(capture_slot(reader,0,layout_from(memory),memory.PLAYER_FIELDS))
    result.update(status='completed',final_fp=row['slots'][0]['fp'])
except BaseException as exc:result.update(status='stopped',error=repr(exc))
finally:
    if reader:reader.close()
    game.stop('moving_skill_probe_complete');game.close()
    result['release']=game._inputs_disabled_proof('moving_skill300_complete',event='verified_after_close')
    (out/'raw_ring.jsonl').write_text('\n'.join(json.dumps(r) for r in raw)+'\n',encoding='utf-8')
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='release'},ensure_ascii=False))
