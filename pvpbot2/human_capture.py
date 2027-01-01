"""Physical partner input capture; never sends keys or makes imitation labels."""
from pathlib import Path
from scripts.record_human_combat import HumanJournal, KEYS
import threading
import winsound


class PartnerHumanJournal(HumanJournal):
    def _write(self):
        try:
            super()._write()
        except BaseException as exc:
            self.error = 'input_writer:' + repr(exc)

    def check(self):
        if self.error or not self.thread.is_alive() or not self.writer.is_alive():
            raise RuntimeError('human_capture_failed:' + str(self.error))

    def close(self):
        super().close()
        if self.thread.is_alive() or self.writer.is_alive():
            raise RuntimeError('human_journal_close_incomplete')


def reject_automated_request(request):
    # Even None can release a physically held direction: accept no policy IO.
    raise RuntimeError('human_partner_rejects_all_automated_combat_requests')


def cue(start):
    threading.Thread(target=lambda: winsound.Beep(1100 if start else 550, 180),
                     daemon=True, name='human_round_cue').start()
