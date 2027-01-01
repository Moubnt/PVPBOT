import unittest

from pvpbot2.maintenance_input import MaintenanceInputAudit


class FakeHardRuleInput:
    def __init__(self):
        self.enabled = True
        self.held_snapshot = {}
        self.sweeps = []

    def _press_keyboard(self, name, key):
        if not self.enabled:
            raise RuntimeError("disabled")
        self.held_snapshot[name] = 1.0

    def _release_keyboard(self, name, key):
        self.held_snapshot.pop(name, None)

    _press_mouse = _press_keyboard
    _release_mouse = _release_keyboard

    def mouse_sweep(self, dx, dy=0):
        if not self.enabled:
            raise RuntimeError("disabled")
        self.sweeps.append((dx, dy))


class MaintenanceAuditTests(unittest.TestCase):
    def test_records_success_failed_disabled_press_and_camera_without_changing_semantics(self):
        source = FakeHardRuleInput()
        audit = MaintenanceInputAudit(source)
        source._press_keyboard("w", "physical-w")
        source.mouse_sweep(180, -20)
        source._release_keyboard("w", "physical-w")
        source.enabled = False
        with self.assertRaisesRegex(RuntimeError, "disabled"):
            source._press_keyboard("w", "physical-w")
        rows = audit.drain_audit()
        self.assertEqual([r["operation"] for r in rows], ["press", "move", "release", "press"])
        self.assertEqual(rows[0]["held_after"], ["w"])
        self.assertEqual(rows[1]["dx"], 180)
        self.assertEqual(rows[1]["dy"], -20)
        self.assertEqual(rows[3]["error"], "RuntimeError:disabled")
        self.assertEqual(source.held_snapshot, {})
        self.assertEqual(source.sweeps, [(180, -20)])
        self.assertTrue(all(row["source"] == "maintenance" for row in rows))
        audit.detach()
        source._release_keyboard("w", "physical-w")
        self.assertEqual(audit.drain_audit(), [])


if __name__ == "__main__":
    unittest.main()
