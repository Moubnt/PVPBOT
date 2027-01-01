"""Bounded resource diagnosis using the existing exclusive local input owner."""
import json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pvpbot2.local_game import LocalGame
from pvpbot2.input_runtime import ActionRequest
from pvpbot2.fp_resource import resource_gate
from pvpbot.capture.screen import BetterCamWindowCapture,find_window
import cv2
out=ROOT/('runs/resource300_peer_flask_stable'+(sys.argv[1] if len(sys.argv)>1 else ''))
assert not out.exists() and not (ROOT/'runs/STOP').exists()
game=LocalGame(ROOT,out,capture=False,full_tactics=True,resource_tactics=True,control_period_s=1/30)
result={'mechanical_only':True,'PPO_updates':0};rows=[]
try:
    game.start();game.resume()
    # Wait for an actual neutral sample, not an attack-end buffered request.
    deadline=time.perf_counter()+5
    row=game.tick()
    while not resource_gate(row).get('flask_allowed') and time.perf_counter()<deadline:row=game.tick()
    assert resource_gate(row).get('flask_allowed'),resource_gate(row)
    result['before_fp']=row['slots'][0]['fp']
    game.runtime.submit(ActionRequest('peer_flask_stable',tactic=15,policy_version='mechanical'))
    deadline=time.perf_counter()+4
    while time.perf_counter()<deadline:
        row=game.tick();a=row['slots'][0]
        rows.append(dict(at=row['read_ended'],fp=a['fp'],a=a['animation_a'],b=a['animation_b'],internal=a.get('animation_internal_id')))
    result['after_fp']=rows[-1]['fp']
    result['observed_ids']=sorted({x['internal'] for x in rows if isinstance(x['internal'],int)})
    # Inspect the configured pouch on screen with the same exclusive owner.
    with game.handoff_lock:game.runtime.backend.press('e')
    deadline=time.perf_counter()+.5
    while time.perf_counter()<deadline:game.tick()
    capture=BetterCamWindowCapture(find_window())
    try:cv2.imwrite(str(out/'pouch.png'),capture.grab())
    finally:capture.close()
    with game.handoff_lock:game.runtime.backend.release('e')
    result['status']='completed'
except BaseException as exc:result.update(status='stopped',error=repr(exc))
finally:
    game.stop('peer_resource_diagnosis_complete');game.close()
    result['release']=game._inputs_disabled_proof('peer_flask300_complete',event='verified_after_close')
    result['rows']=rows
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','release')},ensure_ascii=False))
