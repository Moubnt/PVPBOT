import pytest

from scripts.disable_node_quickedit import (
    ENABLE_EXTENDED_FLAGS,
    ENABLE_QUICK_EDIT_MODE,
    ERROR_INVALID_PARAMETER,
    _positive_pid,
    disable_quick_edit,
)


class FakeConsoleApi:
    def __init__(self, mode=ENABLE_QUICK_EDIT_MODE | 0x0001, *, attach=True, apply_set=True):
        self.mode = mode
        self.attach = attach
        self.apply_set = apply_set
        self.error = ERROR_INVALID_PARAMETER
        self.events = []

    def last_error(self):
        return self.error

    def free_console(self):
        self.events.append("free")
        return len([event for event in self.events if event == "free"]) > 1

    def attach_console(self, pid):
        self.events.append(("attach", pid))
        if not self.attach:
            self.error = 5
        return self.attach

    def open_console_input(self):
        self.events.append("open:CONIN$")
        return "handle"

    def get_console_mode(self, handle):
        assert handle == "handle"
        self.events.append("get")
        return self.mode

    def set_console_mode(self, handle, mode):
        assert handle == "handle"
        self.events.append(("set", mode))
        if self.apply_set:
            self.mode = mode

    def close_handle(self, handle):
        assert handle == "handle"
        self.events.append("close")


def test_explicit_pid_console_mode_update_returns_before_after_and_always_detaches():
    api = FakeConsoleApi()
    proof = disable_quick_edit(29652, api=api)

    expected = (ENABLE_QUICK_EDIT_MODE | 0x0001 | ENABLE_EXTENDED_FLAGS) & ~ENABLE_QUICK_EDIT_MODE
    assert proof["pid"] == 29652 and proof["attached_via_explicit_pid"]
    assert proof["before_mode"] == ENABLE_QUICK_EDIT_MODE | 0x0001
    assert proof["after_mode"] == proof["verified_mode"] == expected
    assert proof["quick_edit_before"] and not proof["quick_edit_after"]
    assert proof["extended_flags_after"] and proof["console_freed"]
    assert proof["network_or_input_control"] is False
    assert api.events == ["free", ("attach", 29652), "open:CONIN$", "get", ("set", expected), "get", "close", "free"]


def test_clean_mode_skips_write_but_still_closes_and_frees():
    api = FakeConsoleApi(mode=ENABLE_EXTENDED_FLAGS | 0x0001)
    proof = disable_quick_edit(7, api=api)
    assert "set" not in [event if isinstance(event, str) else event[0] for event in api.events]
    assert proof["before_mode"] == proof["after_mode"] and proof["console_freed"]
    assert api.events[-2:] == ["close", "free"]


def test_attach_or_verification_failure_never_leaves_the_target_console_attached():
    attach_failure = FakeConsoleApi(attach=False)
    with pytest.raises(OSError, match="AttachConsole"):
        disable_quick_edit(9, api=attach_failure)
    assert attach_failure.events == ["free", ("attach", 9)]

    verification_failure = FakeConsoleApi(apply_set=False)
    with pytest.raises(RuntimeError, match="verification"):
        disable_quick_edit(10, api=verification_failure)
    assert verification_failure.events[-2:] == ["close", "free"]


@pytest.mark.parametrize("value", ["0", "-1", "not-a-pid"])
def test_cli_pid_parser_rejects_nonpositive_or_nonnumeric_values(value):
    with pytest.raises(Exception):
        _positive_pid(value)
    for invalid in (False, 0, -1, 1.0):
        with pytest.raises(ValueError):
            disable_quick_edit(invalid, api=FakeConsoleApi())
