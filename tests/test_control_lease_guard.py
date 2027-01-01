"""Bounded lease read races: real JSON file, fake clock and fake input backend."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from pvpbot.control.control_lease import ControlLease, ControlLeaseReadGuard
from pvpbot2.input_runtime import ActionRequest, InputRuntime
from tests.test_input_runtime import FakeBackend, FakeLock, until


class LeaseReadGuardTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "lease.json"
        self.now = 10.0
        self.payload = {"schema": "pvpbot_control_lease_v1", "lease_id": "expected",
                        "renewed_monotonic": 10., "expires_monotonic": 20., "revoked": False}
        self.write()
        self.lease = ControlLease(self.path, "expected", 9999)  # TTL must never extend stored expiry.
        self.guard = ControlLeaseReadGuard(self.lease, clock=lambda: self.now)

    def write(self):
        self.path.write_text(json.dumps(self.payload), encoding="utf-8")

    def test_transient_missing_and_permission_errors_need_a_previously_valid_read(self):
        for failure in (PermissionError(13, "sharing"), FileNotFoundError("replacing")):
            with self.subTest(failure=type(failure).__name__):
                guard = ControlLeaseReadGuard(self.lease, clock=lambda: self.now)
                with patch.object(Path, "read_text", side_effect=failure):
                    self.assertFalse(guard.status()[0])
                self.assertTrue(guard.status()[0])
                with patch.object(Path, "read_text", side_effect=failure):
                    self.assertEqual(guard.status()[:2], (True, "lease_valid_cached_after_transient_read"))
                self.assertEqual(guard.snapshot()["actual_expires_monotonic"], 20.)

    def test_continuous_read_failure_has_exact_100ms_bound_without_sleep_retries(self):
        self.assertTrue(self.guard.status()[0])
        self.now = first_failure = 10.01
        with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")) as read:
            self.assertTrue(self.guard.status()[0])
            self.now = first_failure + .099
            self.assertTrue(self.guard.status()[0])
            self.now = first_failure + .1
            self.assertEqual(self.guard.status()[:2], (False, "lease_read_failure_window_exceeded"))
            self.assertEqual(read.call_count, 3)
            self.now += .01
            self.assertFalse(self.guard.status()[0])  # Cannot restart grace after it failed.

    def test_original_expiry_wins_even_when_100ms_grace_remains(self):
        self.payload["expires_monotonic"] = 10.07
        self.write()
        self.assertTrue(self.guard.status()[0])
        self.now = 10.02
        with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")):
            self.assertTrue(self.guard.status()[0])
            self.assertEqual(self.guard.snapshot()["cached_read_deadline_monotonic"], 10.07)
            self.now = 10.07
            self.assertEqual(self.guard.status()[:2], (False, "lease_expired"))

    def test_explicit_revocation_wrong_id_corrupt_json_and_bad_expiry_immediately_clear_cache(self):
        changes = (("revoked", True, "lease_revoked"), ("lease_id", "wrong", "lease_id_mismatch"),
                   ("expires_monotonic", float("nan"), "lease_expiry_invalid"),
                   ("expires_monotonic", 10., "lease_expired"))
        for key, value, reason in changes:
            with self.subTest(reason=reason):
                self.payload.update(revoked=False, lease_id="expected", expires_monotonic=20.)
                self.write()
                guard = ControlLeaseReadGuard(self.lease, clock=lambda: self.now)
                self.assertTrue(guard.status()[0])
                self.payload[key] = value
                self.write()
                self.assertEqual(guard.status()[:2], (False, reason))
                with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")):
                    self.assertFalse(guard.status()[0])
        self.payload.update(revoked=False, lease_id="expected", expires_monotonic=20.)
        self.write()
        self.assertTrue(self.guard.status()[0])
        self.path.write_text("{broken JSON", encoding="utf-8")
        self.assertEqual(self.guard.status()[:2], (False, "lease_file_invalid"))
        with patch.object(Path, "read_text", side_effect=FileNotFoundError()):
            self.assertFalse(self.guard.status()[0])

    def test_other_io_errors_are_not_shared_file_grace(self):
        self.assertTrue(self.guard.status()[0])
        with patch.object(Path, "read_text", side_effect=OSError(5, "device IO failure")):
            self.assertEqual(self.guard.status()[:2], (False, "lease_file_invalid"))

    def test_recovered_read_resets_failure_window_without_renewing_stored_expiry(self):
        self.assertTrue(self.guard.status()[0])
        with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")):
            self.now = 10.01
            self.assertTrue(self.guard.status()[0])
        self.now = 10.05
        self.assertTrue(self.guard.status()[0])
        with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")):
            self.now = 10.1
            self.assertTrue(self.guard.status()[0])
            self.assertEqual(self.guard.snapshot()["actual_expires_monotonic"], 20.)
            self.assertAlmostEqual(self.guard.snapshot()["cached_read_deadline_monotonic"], 10.2)

    def test_slow_failed_read_consumes_its_grace_and_slow_success_rechecks_expiry(self):
        self.assertTrue(self.guard.status()[0])
        def slow_failure(*_args, **_kwargs):
            self.now += .11
            raise PermissionError(13, "slow sharing error")
        with patch.object(Path, "read_text", side_effect=slow_failure):
            self.assertEqual(self.guard.status()[:2], (False, "lease_read_failure_window_exceeded"))
        def slow_success(*_args, **_kwargs):
            self.now = 20.
            return json.dumps(self.payload)
        with patch.object(Path, "read_text", side_effect=slow_success):
            self.assertEqual(self.guard.status()[:2], (False, "lease_expired"))

    def test_runtime_keeps_short_authenticated_grace_then_releases_at_original_expiry(self):
        self.payload["expires_monotonic"] = 10.08
        self.write()
        backend = FakeBackend()
        runtime = InputRuntime(backend, exclusive_lock=FakeLock(), heartbeat_timeout_s=2,
                               lease_status=self.guard.status)
        runtime.start()
        self.addCleanup(runtime.close)
        runtime.submit(ActionRequest("held", direction=1))
        until(lambda: "w" in backend.held)
        with patch.object(Path, "read_text", side_effect=PermissionError(13, "busy")):
            self.now = 10.01
            until(lambda: self.guard.snapshot()["cached"])
            self.assertIsNone(runtime.fault_reason)
            self.assertIn("w", backend.held)
            self.now = 10.08
            until(lambda: runtime.fault_reason is not None)
            self.assertEqual(runtime.fault_reason, "control_lease_invalid:lease_expired")
            self.assertEqual(backend.held, set())


if __name__ == "__main__":
    unittest.main()
