"""Configuration/file/module-set checks without touching a game process."""
import hashlib
import json

import pytest

from pvpbot2 import game_semantics as semantics


def write_profile(root, payload):
    path = root / "configs/local/game_semantics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def profile(root, *, require_loaded=True):
    dll = root / "mechanism.dll"
    dll.write_bytes(b"synthetic fingerprint fixture")
    return {"schema": semantics.PROFILE_SCHEMA, "enabled": True, "mechanism_id": "fixture-v1",
            "files": [{"path": "mechanism.dll", "sha256": hashlib.sha256(dll.read_bytes()).hexdigest(),
                       "require_loaded": require_loaded}]}


def test_missing_or_disabled_never_inspects_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(semantics, "_running_game_modules", lambda: pytest.fail("must stay disabled"))
    assert semantics.verify_game_semantics(tmp_path)["reason"] == "profile_missing"
    write_profile(tmp_path, {"enabled": False, "files": [{"path": "nonexistent"}]})
    result = semantics.verify_game_semantics(tmp_path)
    assert result["enabled"] is False and result["verified"] is False and result["reason"] == "profile_disabled"


@pytest.mark.parametrize("field,value,match", [
    ("enabled", "false", "Boolean"), ("schema", "unknown", "schema"),
    ("mechanism_id", "", "mechanism_id"), ("files", [], "files list")])
def test_enabled_configuration_errors_are_rejected(tmp_path, field, value, match):
    data = profile(tmp_path)
    data[field] = value
    write_profile(tmp_path, data)
    with pytest.raises(semantics.GameSemanticsError, match=match):
        semantics.verify_game_semantics(tmp_path)


def test_hash_mismatch_rejected_before_process_inspection(tmp_path, monkeypatch):
    data = profile(tmp_path)
    write_profile(tmp_path, data)
    (tmp_path / "mechanism.dll").write_bytes(b"changed")
    monkeypatch.setattr(semantics, "_running_game_modules", lambda: pytest.fail("hash must fail first"))
    with pytest.raises(semantics.GameSemanticsError, match="SHA256 mismatch"):
        semantics.verify_game_semantics(tmp_path)


def test_loaded_module_requires_full_path_and_whitelisted_manifest(tmp_path, monkeypatch):
    data = profile(tmp_path)
    data["token"] = "must-never-be-returned"
    write_profile(tmp_path, data)
    wrong = tmp_path / "different_location/mechanism.dll"
    process = {"pid": 123, "executable_path": str(tmp_path / "eldenring.exe"), "module_paths": [str(wrong)]}
    monkeypatch.setattr(semantics, "_running_game_modules", lambda: process)
    with pytest.raises(semantics.GameSemanticsError, match="not loaded"):
        semantics.verify_game_semantics(tmp_path)
    process["module_paths"] = [str(tmp_path / "mechanism.dll")]
    result = semantics.verify_game_semantics(tmp_path)
    assert result["enabled"] is True and result["verified"] is True
    assert result["mechanism_id"] == "fixture-v1" and result["loaded_game"]["pid"] == 123
    assert result["files"][0]["loaded_module_path"] == str(tmp_path / "mechanism.dll")
    assert "must-never-be-returned" not in json.dumps(result)


def test_nonmodule_fingerprints_and_strict_loaded_boolean(tmp_path, monkeypatch):
    data = profile(tmp_path, require_loaded=False)
    write_profile(tmp_path, data)
    monkeypatch.setattr(semantics, "_running_game_modules", lambda: pytest.fail("no loaded DLL requested"))
    result = semantics.verify_game_semantics(tmp_path)
    assert result["verified"] is True and result["loaded_game"] is None
    data["files"][0]["require_loaded"] = 1
    write_profile(tmp_path, data)
    with pytest.raises(semantics.GameSemanticsError, match="explicit Boolean"):
        semantics.verify_game_semantics(tmp_path)
