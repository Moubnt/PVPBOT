"""Offline checks for selecting the verified pool of the current game process."""
from datetime import datetime
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pvpbot2 import practice_pool as pool


STAMP = datetime(2026, 12, 28, 4, 5, 6)
STARTED = STAMP.timestamp()
BASE_CONFIG = "config_DenMaps_1.7.0-beta19.toml"


def session(config, *paths):
    # The settings loader and resolved path logger use different encodings.
    prefix = f"[{STAMP:%Y-%m-%d %H:%M:%S}.125] [modengine2] [info] "
    lines = [
        (prefix + "Attempting to load global config at global.toml").encode("ascii"),
        (prefix + f"Attempting to load mod settings config at {config}").encode("gbk"),
    ]
    lines.extend((prefix + f"Resolved mod path to {path}").encode("utf-8") for path in paths)
    return b"\r\n".join(lines) + b"\r\n"


@pytest.fixture
def standard(tmp_path, monkeypatch):
    project = tmp_path / "project"
    project.mkdir()
    base = tmp_path / "v2.0.3denmap泳池2026.11.12"
    config = base / pool.DEN / BASE_CONFIG
    data = base / pool.DATA
    data.mkdir(parents=True)
    table = data / "regulation.bin"
    table.write_bytes(b"original pool data")
    config.write_bytes(b'[extension.mod_loader]\nenabled = true\n'
                       b'mods = [{enabled=true,name="den",path="mod_files/file_modding"}]\n')
    log = base / pool.ENGINE / "modengine2/logs/modengine_2026-12-28.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(session(config, data))
    monkeypatch.setattr(pool, "base_launcher", lambda: base / "Play Mod.bat")
    monkeypatch.setattr(pool, "BASE_HASH", sha256(table.read_bytes()).hexdigest())
    monkeypatch.setattr(pool, "BASE_CONFIG_HASH", sha256(config.read_bytes()).hexdigest())
    verify = Mock(side_effect=ValueError("fixture has no training edition"))
    monkeypatch.setattr(pool, "verify", verify)
    return SimpleNamespace(root=project, base=base, data=data, config=config,
                           table=table, log=log, verify=verify)


def test_standard_accepts_mixed_encoding_and_only_current_session(standard):
    s = standard
    previous = session(s.base.parent / pool.NAME / pool.CONFIG,
                       s.base.parent / pool.NAME / pool.OVERLAY, s.data)
    s.log.write_bytes(previous + session(s.config, s.data))
    result = pool.verify_duel_pool(s.root, STARTED)
    assert result["edition"] == "pool_203_standard"
    assert result["table_sha256"] == result["base_table_sha256"] == pool.BASE_HASH
    assert result["configuration_sha256"] == pool.BASE_CONFIG_HASH
    assert result["process_started"] == STARTED
    assert result["log"] == str(s.log)
    s.verify.assert_not_called()


@pytest.mark.parametrize("delta", [10, -60])
def test_standard_rejects_launch_outside_current_process_window(standard, delta):
    with pytest.raises(ValueError):
        pool.verify_duel_pool(standard.root, STARTED + delta)


@pytest.mark.parametrize("file", ["table", "config"])
def test_standard_rejects_changed_file_with_expected_name(standard, file):
    path = getattr(standard, file)
    path.write_bytes(path.read_bytes() + b"!")
    with pytest.raises(ValueError):
        pool.verify_duel_pool(standard.root, STARTED)


@pytest.mark.parametrize("bad", [
    "wrong_config", "same_config_name_elsewhere", "same_data_suffix_elsewhere",
    "missing_data", "extra_first", "extra_last", "duplicate",
])
def test_standard_rejects_unrelated_config_and_mixed_overlays(standard, bad):
    s = standard
    overlay = s.base.parent / pool.NAME / pool.OVERLAY
    other = s.base.parent / "另一份泳池"
    # Alternate files have the same valid content and suffix, but a different root.
    (other / pool.DATA).mkdir(parents=True)
    (other / pool.DEN / BASE_CONFIG).write_bytes(s.config.read_bytes())
    (other / pool.DATA / "regulation.bin").write_bytes(s.table.read_bytes())
    config, paths = {
        "wrong_config": (s.config.with_name("other.toml"), [s.data]),
        "same_config_name_elsewhere": (other / pool.DEN / BASE_CONFIG, [s.data]),
        "same_data_suffix_elsewhere": (s.config, [other / pool.DATA]),
        "missing_data": (s.config, []),
        "extra_first": (s.config, [overlay, s.data]),
        "extra_last": (s.config, [s.data, overlay]),
        "duplicate": (s.config, [s.data, s.data]),
    }[bad]
    # A good block earlier in this log must not validate an invalid last block.
    s.log.write_bytes(s.log.read_bytes() + session(config, *paths))
    with pytest.raises(ValueError):
        pool.verify_duel_pool(s.root, STARTED)
    s.verify.assert_not_called()


@pytest.mark.parametrize("bad", ["no_start", "no_config", "two_configs"])
def test_latest_log_requires_one_unambiguous_config(standard, bad):
    s = standard
    start, config, data = s.log.read_bytes().splitlines(keepends=True)
    latest = s.log.with_name("modengine_2026-12-29.log")
    latest.write_bytes({
        "no_start": config + data,
        "no_config": start + data,
        "two_configs": start + config + config + data,
    }[bad])
    with pytest.raises(ValueError):
        pool.verify_duel_pool(s.root, STARTED)
    s.verify.assert_not_called()


def test_training_edition_still_uses_original_verifier(standard):
    s = standard
    training = s.base.parent / pool.NAME
    s.log.write_bytes(s.log.read_bytes() + session(training / pool.CONFIG,
                                                  training / pool.OVERLAY, s.data))
    receipt = {"edition": "pool_203_crab_v1", "table_sha256": pool.TABLE_HASH}
    s.verify.side_effect = None
    s.verify.return_value = receipt
    assert pool.verify_duel_pool(s.root, STARTED) == receipt
    s.verify.assert_called_once_with(s.root, STARTED)
    s.verify.side_effect = ValueError("invalid custom overlay")
    with pytest.raises(ValueError, match="invalid custom overlay"):
        pool.verify_duel_pool(s.root, STARTED)
