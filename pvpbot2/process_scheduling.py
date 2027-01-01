"""Opt-in Windows trainer scheduling, restored on scope exit; no global tuning."""
import os


class TrainerPriority:
    def __init__(self, requested):
        if requested not in ('normal', 'above_normal'):
            raise ValueError('unsupported trainer process priority')
        self.requested = requested
        self.kernel = None
        self.evidence = dict(requested=requested, process_id=os.getpid(),
            scope='current_trainer_process_only', changes_timing_guards=False,
            realtime_priority=False, changed=False, restored=False)

    def apply(self):
        if self.requested == 'normal':
            return self.evidence
        if os.name != 'nt':
            raise RuntimeError('above_normal trainer priority requires Windows')
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.GetPriorityClass.argtypes = [wintypes.HANDLE]
        k.GetPriorityClass.restype = wintypes.DWORD
        k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k.SetPriorityClass.restype = wintypes.BOOL
        handle = k.GetCurrentProcess()
        before = int(k.GetPriorityClass(handle))
        if not before:
            raise ctypes.WinError(ctypes.get_last_error())
        if not k.SetPriorityClass(handle, 0x8000):  # ABOVE_NORMAL, never HIGH/REALTIME
            raise ctypes.WinError(ctypes.get_last_error())
        self.kernel, self.handle, self.before = k, handle, before
        effective = int(k.GetPriorityClass(handle))
        self.evidence.update(before=before, effective=effective, changed=effective != before)
        if effective != 0x8000:
            self.restore()
            raise RuntimeError('trainer priority readback differs')
        return self.evidence

    def restore(self):
        if self.kernel is not None:
            restored = bool(self.kernel.SetPriorityClass(self.handle, self.before))
            self.evidence.update(restored=restored and int(self.kernel.GetPriorityClass(self.handle)) == self.before)
            if not self.evidence['restored']:
                raise RuntimeError('trainer priority restore failed')
        else:
            self.evidence['restored'] = True
