"""Map the final output edge only. The scheduler still sees training-time action names."""
from duel_keys import LOGICAL, VK, MOUSE, defaults
from pvpbot2.input_runtime import LegacyInputBackend

def physical(name):
    from pynput import keyboard,mouse
    from pvpbot.input.action_executor import LOGICAL_KEYS
    # A character key becomes a Unicode text event under Shift on Windows.
    # Physical letters must keep the same VK on both edges of a chord.
    old=dict(Shift="crouch",Space="space")
    if name in old:return LOGICAL_KEYS[old[name]]
    if name in MOUSE:
        return getattr(mouse.Button,{1:"left",2:"right",4:"middle",5:"x1",6:"x2"}[VK[name]])
    special={"↑":"up","↓":"down","←":"left","→":"right","Ctrl":"ctrl","Alt":"alt",
             "LShift":"shift_l","RShift":"shift_r","LCtrl":"ctrl_l","RCtrl":"ctrl_r",
             "LAlt":"alt_l","RAlt":"alt_r",
             "Insert":"insert","Delete":"delete","Home":"home","End":"end",
             "PageUp":"page_up","PageDown":"page_down","Tab":"tab","Backspace":"backspace"}
    if name in special:return getattr(keyboard.Key,special[name])
    if name=="Num/":return keyboard.KeyCode._from_ext(VK[name])
    return keyboard.KeyCode.from_vk(VK[name])

class MappedBackend(LegacyInputBackend):
    def configure(self, layout, convert=physical):
        self.routes={k:layout.bindings[v][0] for k,v in LOGICAL.items()}
        self.physical={s:convert(s) for seq in self.routes.values() for s in seq}
        self.owners={s:set() for s in self.physical}
        # The training layout goes straight to the original physical backend.
        # Assignments to the panel hotkeys do not affect the combat routes.
        stock = defaults('runner')
        self.training_keys = (convert is physical and all(
            layout.values[v] == stock[v] for v in LOGICAL.values()))
        if self.training_keys:
            from pvpbot.input.action_executor import LOGICAL_KEYS
            self.physical = {route[0]:LOGICAL_KEYS[k] for k,route in self.routes.items()}

    def check_live(self):
        """GuardedKeys checks lock and focus again before the second half of a chord."""

    def press(self,key):
        if self.training_keys:
            return super().press(key)
        e=self.executor
        with e._input_lock:
            if key in e.held_logical:return
            if not e._inputs_permitted:raise RuntimeError("inputs disabled")
            seq=self.routes[key]
            # A modified and a plain attack can share the same mouse button.
            # Retire the old edge before pressing the new one. Its scheduled
            # release must not release the new owner's button.
            for old in tuple(self.owners[seq[-1]]):
                self.release(old)
                self.check_live()
            try:
                for i,name in enumerate(seq):
                    if i:self.check_live()
                    owners=self.owners[name]
                    shared=bool(owners)
                    owners.add(key)
                    if i==len(seq)-1:
                        e._press_logical(key,self.physical[name])
                    elif not shared:
                        e._press(self.physical[name])
            except BaseException:
                self.release(key)
                raise

    def release(self,key):
        if self.training_keys:
            return super().release(key)
        e=self.executor
        with e._input_lock:
            for name in reversed(self.routes[key]):
                owners=self.owners[name]
                if key not in owners:continue
                if len(owners)==1:
                    if name==self.routes[key][-1]:
                        e._release_logical(key,self.physical[name])
                    else:e._release(self.physical[name])
                owners.remove(key)

    def release_all(self):
        # Include stale keys from a previous controller. Never release an unmapped default.
        errors=[]
        with self.executor._input_lock:
            for name,button in reversed(list(self.physical.items())):
                try:
                    if self.training_keys:
                        logical = next(k for k, route in self.routes.items() if route[0] == name)
                        super().release(logical)
                        continue
                    self.executor._release(button)
                except Exception:
                    errors.append(name)
                    continue
                for key in self.owners[name]:
                    if name==self.routes[key][-1]:
                        self.executor.held_logical.discard(key)
                        self.executor.held_since.pop(key,None)
                self.owners[name].clear()
        if errors:raise RuntimeError("无法确认全部按键已松开")
