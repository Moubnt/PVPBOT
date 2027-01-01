"""Local temporary JSON only; native reading closes before parsing/replacement."""
import json
import os

import pytest

from pvpbot2 import atomic_files


def test_atomic_replacement_at_parse_time_keeps_complete_old_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "命令与配置.json"
    old = {"command_seq": 1, "说明": "旧命令"}
    new = {"command_seq": 2, "说明": "新命令"}
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    pending = tmp_path / "新版本.tmp"
    pending.write_text(json.dumps(new, ensure_ascii=False), encoding="utf-8")
    original_loads = json.loads
    parsed = []
    def replace_during_parse(data):
        parsed.append(data)
        os.replace(pending, path)  # read handle must already be closed
        return original_loads(data)
    with monkeypatch.context() as patch:
        patch.setattr(atomic_files.json, "loads", replace_during_parse)
        assert atomic_files.read_json_shared(path) == old
    assert len(parsed) == 1
    assert atomic_files.read_json_shared(path) == new


def test_parse_failure_closes_handle_and_preserves_json_error(tmp_path, monkeypatch):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    replacement = tmp_path / "replacement.tmp"
    replacement.write_text("{}", encoding="utf-8")
    original_loads = json.loads
    def parse(data):
        os.replace(replacement, path)  # even failing parsing cannot hold the file
        return original_loads(data)
    monkeypatch.setattr(atomic_files.json, "loads", parse)
    with pytest.raises(json.JSONDecodeError):
        atomic_files.read_json_shared(path)
    assert path.read_bytes() == b"{}"


def test_missing_file_and_explicit_utf8_bom_encoding(tmp_path):
    with pytest.raises(OSError):
        atomic_files.read_json_shared(tmp_path / "missing.json")
    path = tmp_path / "bom.json"
    path.write_text('{"ok":true}', encoding="utf-8-sig")
    assert atomic_files.read_json_shared(path, encoding="utf-8-sig") == {"ok": True}
