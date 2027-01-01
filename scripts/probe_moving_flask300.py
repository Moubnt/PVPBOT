"""One mechanical drink with eight-direction movement and independent raw clocks."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from pvpbot2.local_game import LocalGame
from pvpbot2.input_runtime import ActionRequest
from pvpbot.memory import elden_ring as memory
from probe_animation_ring import capture_slot,layout_from
out=ROOT/'runs/p0'/('moving_flask300_'+sys.argv[1]);assert not out.exists() and not (ROOT/'runs/STOP').exists()
game=LocalGame(ROOT,out,capture=True,full_tactics=True,resource_tactics=True,control_period_s=1/30)
reader=None;raw=[];rows=[];result={'PPO_updates':0,'purpose':'mechanical layered animation observation; not low-FP policy selection'}
try:
    game.start();game.resume();reader=memory.EldenRingMemoryReader(trusted_initial_full_slots=())
    row=game.tick();result['initial_fp']=row['slots'][0]['fp']
    game.runtime.submit(ActionRequest('moving_drink',direction=1,sprint=1,tactic=15,policy_version='mechanical'))
    start=time.perf_counter();deadline=start+3.5;index=-1
    while time.perf_counter()<deadline:
        row=game.tick();rows.append(row)
        n=min(7,int((time.perf_counter()-start)/.32))
        if n!=index:
            game.runtime.submit(ActionRequest('move_'+str(n),direction=(1,5,2,6,3,7,4,8)[n],sprint=0,tactic=0,policy_version='mechanical'))
            index=n
        raw.append(capture_slot(reader,0,layout_from(memory),memory.PLAYER_FIELDS))
    result.update(status='completed',final_fp=rows[-1]['slots'][0]['fp'])
except BaseException as exc:result.update(status='stopped',error=repr(exc))
finally:
    if reader:reader.close()
    game.stop('moving_flask_probe_complete');game.close()
    result['release']=game._inputs_disabled_proof('moving_flask300_complete',event='verified_after_close')
    (out/'raw_ring.jsonl').write_text('\n'.join(json.dumps(r) for r in raw)+'\n',encoding='utf-8')
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='release'},ensure_ascii=False))
