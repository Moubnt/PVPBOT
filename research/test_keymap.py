"""Run with an extracted Runner's runtime/python.exe -B -X utf8 research/test_keymap.py.
Only fabricated observations and in-memory button sinks. Never generates system input.
"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research"))
import session_review as review
from duel_data import Record, save_local, export_session, read_local, header, preview_stats
from duel_session import Game, End, duel_keys as keys
sys.path.insert(0,str(ROOT/"deployment"/"phase3_runner"))
import os
if sys.platform=="win32":
    _dll=os.add_dll_directory(str(Path(sys.executable).parent/"Lib/site-packages/pywin32_system32"))
from runner_keys import MappedBackend, physical
from pvpbot.input.action_executor import ActionExecutor

def preset(role):
    return dict(keys.defaults(role),forward="I",left="J",back="K",right="L",sprint_roll="鼠标侧键2",
                jump="G",crouch="Ctrl",light="鼠标左键",guard="鼠标侧键1",heavy="Shift+鼠标左键",
                skill="Shift+鼠标侧键1",map="M",start="F8",stop="F9")

def model(layout):
    e=ActionExecutor.from_toml(ROOT/"deployment/phase3_runner/configs/actions/base_actions.toml")
    e.out=[]
    e._press=lambda name:e.out.append(("down",name))
    e._release=lambda name:e.out.append(("up",name))
    backend=MappedBackend(e)
    backend.configure(layout,lambda k:k)
    return backend

def game(layout,held):
    g=object.__new__(Game)
    g.layout=layout
    g.foreground=lambda:1
    g.target=SimpleNamespace(source_slot=1,verify=lambda:None)
    g.ui=SimpleNamespace(GetAsyncKeyState=lambda k:0x8000 if k in held else 0)
    return g

class KeyTests(unittest.TestCase):
    def test_roundtrip(self):
        for name in keys.VK: self.assertIsNotNone(physical(name))
        for role in ("player","runner"):
            with tempfile.TemporaryDirectory() as tmp:
                layout=keys.Layout(role,preset(role))
                keys.save_layout(tmp,layout)
                self.assertEqual(keys.read_layout(tmp,role).values,layout.values)
                self.assertEqual(layout.describe("F11/F10"),"F8/F9")
                with self.assertRaises(ValueError):keys.read_layout(tmp,"runner" if role=="player" else "player")
                Path(tmp,"keybindings.json").write_text("{","utf8")
                with self.assertRaises(ValueError):keys.read_layout(tmp,role)
    def test_english_editor_roundtrip(self):
        import ui_language as ui
        self.addCleanup(setattr,ui,"english",ui.english)
        ui.english=True
        for role in ("runner","player"):
            for name in keys.VK:
                values=keys.defaults(role)
                values["jump"]=name
                try:layout=keys.Layout(role,values)
                except ValueError:continue  # Already assigned, or reserved system shortcut.
                fields={k:ui.T(v) for k,v in layout.values.items()}
                self.assertNotRegex(str(fields),r"[\u3400-\u9fff]")
                self.assertEqual(keys.Layout(role,fields).values,layout.values)
        text=dict(preset("player"),heavy="←|Shift+鼠标左键")
        self.assertEqual(keys.Layout("player",{k:ui.T(v) for k,v in text.items()}).values,text)
    def test_invalid(self):
        for patch in [dict(left="W"),dict(heavy="F10"),dict(stop="F11"),dict(map="S"),
                      dict(light="Ctrl+W"),dict(light="Ctrl+Space"),dict(heavy="Alt+J"),
                      dict(light=""),dict(heavy="W+L"),dict(skill="Alt+F4"),dict(jump="Esc"),
                      dict(skill="Shift+RMB",crouch="Shift"),dict(start="A"),
                      dict(heavy="LShift+LMB"),dict(crouch="LShift",heavy="Shift+LMB"),
                      dict(skill="RAlt+F4"),dict(light="LCtrl+Tab")]:
            with self.assertRaises(ValueError):keys.Layout("player",dict(keys.defaults("player"),**patch))
    def test_legacy_and_remap(self):
        old=keys.Layout("runner")
        alt=keys.Layout("runner",preset("runner"))
        for profile in (old,alt):
            bot=model(profile)
            player=keys.Layout("player",{k:profile.values[k] for k in keys.defaults("player")})
            for key,action in keys.LOGICAL.items():
                bot.press(key)
                self.assertEqual(bot.held,{key})
                parts=profile.bindings[action][0]
                self.assertEqual(bot.executor.out,[("down",k) for k in parts])
                if action in keys.LABELS:
                    obs=game(player,{keys.VK[k] for k in parts}).actions()
                    self.assertEqual([x for x in obs if x!="modifier"],[action])
                bot.release(key)
                self.assertEqual(bot.executor.out[len(parts):],[("up",k) for k in reversed(parts)])
                self.assertFalse(bot.held)
                bot.executor.out.clear()
    def test_movement_prefix_shadow(self):
        # Holding this sprint chord would silently turn light into heavy.
        for field in ("forward","sprint_roll"):
            options=preset("runner")
            options[field]="Shift+U"
            with self.assertRaises(ValueError):keys.Layout("runner",options)
            options[field]="U"
            self.assertEqual(keys.Layout("runner",options).values[field],"U")
    @unittest.skipUnless(sys.platform=="win32","Windows virtual key encoding")
    def test_shift_keeps_physical_keys(self):
        from pynput import keyboard
        from pvpbot.input.action_executor import LOGICAL_KEYS
        controller=keyboard.Controller()
        original=keys.defaults("runner")
        for key,action in keys.LOGICAL.items():
            name=original[action]
            if name in keys.MOUSE:continue
            for down in (True,False):
                self.assertEqual(controller._resolve(physical(name))._parameters(down),
                                 controller._resolve(LOGICAL_KEYS[key])._parameters(down))
        for shift in (True,False):
            controller._update_modifiers(keyboard.Key.shift.value,shift)
            for name in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
                for down in (True,False):
                    param=controller._resolve(physical(name))._parameters(down)
                    self.assertEqual(param["wVk"],keys.VK[name])
                    self.assertFalse(param["dwFlags"] & 4)
        for name in (*keys.SIDES,"Num/"):
            for down in (True,False):
                param=controller._resolve(physical(name))._parameters(down)
                self.assertEqual(param["wVk"],keys.VK[name])
                self.assertEqual(bool(param["dwFlags"]&1),name in ("RCtrl","RAlt","Num/"))

    def test_sided_modifiers(self):
        for role in ("runner","player"):
            options=dict(keys.defaults(role),heavy="左Shift+LMB",skill="Left Shift+RMB",
                         crouch="Right Shift",jump="Num+",sprint_roll="Mouse5",back="Mouse4")
            layout=keys.Layout(role,options)
            self.assertEqual(layout.values["jump"],"NumAdd")
            self.assertEqual(layout.actions(lambda k:0x8000 if k in (1,2,5,6,160) else 0),
                             ["back","sprint_roll","heavy","skill","modifier"])
            self.assertEqual(layout.actions(lambda k:0x8000 if k in (1,2,161) else 0),
                             ["crouch","light","guard"])
            if role=="runner":
                bot=model(layout)
                for name in ("crouch","heavy","jump","space","s"):bot.press(name)
                self.assertEqual(bot.executor.out,[("down",key) for key in
                                 ("RShift","LShift","鼠标左键","NumAdd","鼠标侧键2","鼠标侧键1")])
                bot.disable()
                self.assertFalse(bot.enabled or bot.held or any(bot.owners.values()))

    def test_modifier_edges_in_export(self):
        slot=dict(hp=900,max_hp=1000,stamina=80,max_stamina=100,valid=True,
                  animation_clock_observed=True,animation_internal_id=20,
                  facing_x=1.,facing_z=0.,animation_elapsed_seconds=.2,
                  position_x=0.,position_z=0.)
        layout=keys.Layout("player",dict(preset("player"),heavy="←|Shift+LMB"))
        held=set()
        g=game(layout,held)
        rec=Record("CHORDS01",1)
        # Light first, modifier late. Then Shift+LMB with Shift released first.
        # Finally use the alternate dedicated heavy key. Each edge must survive export.
        polls=[((),[]),((1,),["light"]),((1,16),["light","modifier"]),((16,),["modifier"]),
               ((16,1),["heavy","modifier"]),((1,),["heavy"]),((),[]),((37,),["heavy"]),
               ((),[]),((5,),["guard"]),((5,16),["guard","modifier"]),((),[])]
        for i,(down,expected) in enumerate(polls):
            t=i*8333
            if i%4==0:rec.frame(t,500,[slot,dict(slot,hp=900-i*50,position_z=2.)])
            held.clear()
            held.update(down)
            actions=g.actions()
            self.assertEqual(actions,expected)
            rec.poll(t+800,actions)
        rec.frame(100000,500,[slot,dict(slot,hp=300)])
        rows=rec.finish(101000,"ended",[900,0])
        with tempfile.TemporaryDirectory() as tmp:
            path=export_session([save_local(rows,Path(tmp)/"local")],tmp)
            saved,=review.sessions(path)
        self.assertEqual(saved,rows)
        self.assertEqual([(row["t_us"],row["held"]) for row in saved if row["kind"]=="intent"],
                         [(i*8333+800,actions) for i,(_,actions) in enumerate(polls)])
        self.assertEqual(preview_stats(saved),dict(first=[900,900],last=[900,300],terminal=[900,0],
                         timed=4,presses=dict(light=1,heavy=2,guard=1)))
        status,samples=review.analysis(saved)
        self.assertEqual(status["samples"],3)
        self.assertEqual(status["terminal_hp"],[900,0])
        actual={r["t_us"]:r["held"] for s in samples for r in s["intents"]}
        for i,(_,actions) in enumerate(polls):
            self.assertEqual(actual[i*8333+800],[action for action in actions if action!="modifier"])

    def test_shared_and_interrupt(self):
        bot=model(keys.Layout("runner",preset("runner")))
        bot.press("light")
        bot.press("heavy")
        bot.release("light")
        self.assertEqual(bot.held,{"heavy"})
        bot.press("skill")
        bot.release("heavy")
        self.assertNotIn(("up","Shift"),bot.executor.out)
        bot.release("skill")
        self.assertEqual(bot.executor.out[-1],("up","Shift"))
        bot.press("space")
        bot.press("w")
        bot.disable()
        self.assertFalse(bot.enabled or bot.held or any(bot.owners.values()))
        with self.assertRaises(RuntimeError):bot.press("light")
        bot.enable()
        bot.check_live=lambda:(_ for _ in ()).throw(RuntimeError("unlock"))
        with self.assertRaises(RuntimeError):bot.press("heavy")
        self.assertFalse(bot.held or any(bot.owners.values()))
        self.assertEqual(bot.executor.out[-1],("up","Shift"))
    def test_boundaries(self):
        held=set()
        g=game(keys.Layout("player",preset("player")),held)
        held.add(keys.VK["F11"]);self.assertFalse(g.start_pressed())
        held.add(keys.VK["F8"]);self.assertTrue(g.start_pressed())
        held.add(keys.VK["F9"]);self.assertTrue(g.stop_pressed())
        with self.assertRaises(End):g.actions()
        held.clear();held.add(ord("G"))
        self.assertEqual(g.actions(),["jump"])
        held.add(ord("M"))
        with self.assertRaises(End):g.actions()
        held.clear();g.foreground=lambda:None
        with self.assertRaises(End):g.actions()
    def test_post_duel_reset(self):
        for side in ("player","host"):
            for observed,expected,result in (([2612,0],None,"本机胜"),([0,2612],None,"本机负"),
                                             ([208,0],[208,0],"本机胜"),([0,0],[0,0],"同归"),
                                             (None,None,"未判定")):
                rows=[dict(kind="start",side=side,round=1),
                      dict(kind="frame",seq=0,t_us=0,self={"hp":208},target={"hp":7}),
                      dict(kind="end",frames=1,terminal_confirmed=observed is not None,
                           terminal_hp=observed,reason="ended",max_poll_gap_us=0)]
                status,_=review.analysis(rows)
                self.assertEqual(status["observed_terminal_hp"],observed)
                self.assertEqual(status["terminal_hp"],expected)
                self.assertEqual(bool(status["terminal_hp_issue"]),expected!=observed)
                self.assertEqual(status["result"],result)

    def test_trainable_export(self):
        from zipfile import ZipFile
        import gzip
        slot=dict(hp=1000,max_hp=1000,stamina=90,max_stamina=100,
                  animation_clock_observed=True,animation_internal_id=20,
                  facing_x=1.,facing_z=0.,animation_elapsed_seconds=.2,
                  position_x=0.,position_z=0.,valid=True,name="SECRET")
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp);files=[]
            for n,options in enumerate((keys.defaults("player"),preset("player")),1):
                layout=keys.Layout("player",options)
                rec=Record("SAMPLE99",n)
                for i,action in enumerate(("forward","jump","heavy","skill","light","guard","right")):
                    t=i*33333
                    rec.frame(t,600,[slot,dict(slot,position_z=2.,hp=1000-50*i)])
                    chord=layout.bindings[action][-1]
                    held={keys.VK[k] for k in chord}
                    rec.poll(t+720,game(layout,held).actions())
                    rec.poll(t+8000,[])
                rows=rec.finish(233333,"ended" if n==1 else "unlock",[1000,0] if n==1 else None)
                files.append(save_local(rows,temp/"original"))
            path=export_session(files,temp)
            with ZipFile(path) as z:
                for obj in z.namelist():
                    raw=gzip.decompress(z.read(obj))
                    for banned in (b"SECRET",b"keybindings",b"Shift+",b"@qq.com",b"F11"):
                        self.assertNotIn(banned,raw)
            exported=list(review.sessions(path))
            for p,r in zip(files,exported):self.assertEqual(read_local(p),r)
            (a,x),(b,y)=map(review.analysis,exported)
            self.assertEqual(a["result"],"本机胜")
            self.assertEqual(b["result"],"未判定")
            self.assertEqual(a["samples"],6)
            self.assertEqual(a["hp_changes"][-1]["hp"],[1000,700])
            self.assertEqual([s["intents"] for s in x],[s["intents"] for s in y])
            self.assertEqual(x[2]["intents"][-2]["held"],["heavy"])
            self.assertEqual(x[2]["intents"][-1]["held"],[])
            old=exported[0]
            old[0]=header("SAMPLE99",1,"1.0")
            self.assertEqual(read_local(save_local(old,temp/"legacy")),old)
            old[1]["self"].pop("animation_clock_observed")
            self.assertEqual(review.analysis(old)[0]["samples"],5)
            # Exercise a real backward pass on a disposable head, never published weights.
            import torch
            observations=torch.tensor([[s["distance"],s["self"]["stamina"]/100,
                                        s["target"]["hp"]/1000] for s in x+y])
            labels=torch.tensor([[float(a in s["intents"][-2]["held"]) for a in keys.LABELS] for s in x+y])
            net=torch.nn.Linear(3,len(keys.LABELS))
            loss=torch.nn.functional.binary_cross_entropy_with_logits(net(observations),labels)
            loss.backward()
            self.assertTrue(torch.isfinite(loss) and net.weight.grad.abs().sum()>0)

if __name__=="__main__":unittest.main(verbosity=2)
