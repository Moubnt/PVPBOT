"""Two bounded side-jump Heavy clock probes, no PPO or opponent attack control."""
import json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'runs/analysis/full_tactics_001/spacing163')]
import run_long265 as supervisor
from pvpbot2.local_game import LocalGame
from pvpbot2.input_runtime import ActionRequest
from pvpbot.memory import elden_ring as memory
from probe_animation_ring import capture_slot,layout_from
out=ROOT/'runs/p0'/('side_jump301_'+sys.argv[1]);assert not out.exists() and not (ROOT/'runs/STOP').exists()
heavy_delay=float(sys.argv[2]) if len(sys.argv)>2 else .28
assert .03 <= heavy_delay <= .35
supervisor.assert_no_local_controller();supervisor.authenticated_peer()
game=LocalGame(ROOT,out,capture=True,full_tactics=True,resource_tactics=True,control_period_s=1/30)
reader=None;raw=[];result={'PPO_updates':0,'purpose':'mechanical side jump phase observation'}
try:
    game.start();game.resume();reader=memory.EldenRingMemoryReader(trusted_initial_full_slots=())
    for direction in (2,4):
        jump_direction=0 if len(sys.argv)>3 and sys.argv[3]=='neutral' else direction
        game.runtime.submit(ActionRequest(f'jump{direction}',direction=jump_direction,sprint=0,tactic=12,policy_version='mechanical'))
        start=time.perf_counter();sent=False
        while time.perf_counter()-start<3.5:
            row=game.tick()
            if not sent and time.perf_counter()-start>=heavy_delay:
                game.runtime.submit(ActionRequest(f'heavy{direction}',direction=direction,sprint=0,tactic=3,policy_version='mechanical'));sent=True
            raw.append(capture_slot(reader,0,layout_from(memory),memory.PLAYER_FIELDS))
    result['status']='completed'
except BaseException as exc:result.update(status='stopped',error=repr(exc))
finally:
    if reader:reader.close()
    game.stop('side_jump301_complete');game.close()
    result['release']=game._inputs_disabled_proof('side_jump301_complete',event='verified_after_close')
    (out/'raw_ring.jsonl').write_text('\n'.join(json.dumps(r) for r in raw)+'\n')
    (out/'result.json').write_text(json.dumps(result,indent=2));print(result['status'])
