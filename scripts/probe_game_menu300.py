"""Bounded game-menu maintenance through the exclusive existing input owner."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pvpbot2.local_game import LocalGame
from pvpbot.input.action_executor import LOGICAL_KEYS
from pynput import keyboard
from pvpbot.capture.screen import BetterCamWindowCapture,find_window
import cv2
out=ROOT/'runs'/sys.argv[1]
assert not out.exists() and not (ROOT/'runs/STOP').exists()
keys=sys.argv[2].split(',') if len(sys.argv)>2 else []
assert len(keys)<=12 and all(k in ('esc','up','down','left','right','enter','e','r','f','q','1','2','3','4','w','a','s','d') for k in keys)
for k in ('esc','up','down','left','right','enter'):LOGICAL_KEYS['menu_'+k]=getattr(keyboard.Key,k)
for k in ('e','r','f','q','1','2','3','4','w','a','s','d'):LOGICAL_KEYS['menu_'+k]=keyboard.KeyCode.from_char(k)
game=LocalGame(ROOT,out,capture=False,control_period_s=1/30)
result={'maintenance_only':True,'keys':keys}
def observe_for(seconds):
    until=time.perf_counter()+seconds
    while time.perf_counter()<until:game.tick()
try:
    game.start();game.resume()
    for k in keys:
        game.runtime.backend.press('menu_'+k);observe_for(.04)
        game.runtime.backend.release('menu_'+k);observe_for(.25)
    observe_for(.35)
    capture=BetterCamWindowCapture(find_window())
    try:cv2.imwrite(str(out/'game.png'),capture.grab())
    finally:capture.close()
    from PIL import ImageGrab
    ImageGrab.grab().save(out/'desktop.png')
    result['status']='completed'
except BaseException as exc:result.update(status='stopped',error=repr(exc))
finally:
    game.stop('bounded_menu_complete');game.close()
    result['release']=game._inputs_disabled_proof('menu300_complete',event='verified_after_close')
    (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
