import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import export_run_evidence as export


class EvidenceExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.run = 'closed_fixture'
        self.source = self.root / 'runs' / self.run / 'partner'
        self.source.mkdir(parents=True)
        self.status = dict(run_id=self.run, phase='stopped', runtime=dict(enabled=False, held=[], pending={}),
                           os_keys=[], maintenance_disabled=True)
        for name in export.REQUIRED:
            (self.source / name).write_text(json.dumps(self.status) if name == 'status.json' else '{"event":"test"}\n', encoding='utf-8')

    def test_closed_roundtrip_exact_files_and_no_overwrite(self):
        (self.source / 'secret.txt').write_text('not exported', encoding='utf-8')
        manifest = export.export_closed_run(self.root, self.run, 'export_one')
        archive = Path(manifest['export_directory']) / 'evidence.zip'
        result = export.safe_unpack(archive, manifest, self.root / 'verified')
        self.assertFalse((result / 'secret.txt').exists())
        for name in export.REQUIRED:
            self.assertEqual((self.source / name).read_bytes(), (result / name).read_bytes())
        with self.assertRaises(FileExistsError):
            export.safe_unpack(archive, manifest, result)
        with self.assertRaises(FileExistsError):
            export.export_closed_run(self.root, self.run, 'export_one')

    def test_active_or_unreleased_status_and_escaping_source_rejected(self):
        for mutation in ({'phase':'opponent'}, {'os_keys':['w']}, {'maintenance_disabled':False}):
            (self.source / 'status.json').write_text(json.dumps(dict(self.status, **mutation)), encoding='utf-8')
            with self.assertRaises(ValueError):
                export.export_closed_run(self.root, self.run, 'bad')
        with self.assertRaises(ValueError):
            export.export_closed_run(self.root, '../closed_fixture', 'bad')
        self.assertFalse((self.root / 'runs/evidence_exports').exists())

    def test_stale_stopping_requires_matching_independent_release_and_closed_journals(self):
        stale = dict(self.status, schema='pvpbot2_game_status_v1', node_id='partner', round_id=4,
                     phase='stopping', inputs_disabled=True, maintenance_disabled=False,
                     error=None, updated_wall=100)
        writer = dict(thread_alive=False, file_closed=True, drain_complete=True, error=None)
        final = dict(stale, phase='stopped', os_keys_verified=True, maintenance_disabled=True,
                     worker_exit_error=None, updated_wall=101, status_publication_error='PermissionError(13)',
                     status_publisher=dict(writer_alive=False, pending=0),
                     command_reader=dict(accepting=False, closed=True, thread_alive=False),
                     event_writer=writer, input_event_writer=writer, private_event_writer=writer)
        status_path, result_path = self.source / 'status.json', self.source / 'result.json'
        status_path.write_text(json.dumps(stale))
        with self.assertRaises(ValueError):
            export.export_closed_run(self.root, self.run, 'no_result')
        for side in ('status', 'result'):
            changes = [{'node_id':'learner'}, {'run_id':'other'}, {'round_id':3}, {'inputs_disabled':False},
                       {'phase':'combat'}, {'os_keys':['w']}, {'error':'interrupted'}, {'updated_wall':None},
                       {'runtime':dict(self.status['runtime'], held=['w'])},
                       {'runtime':dict(self.status['runtime'], enabled=True)},
                       {'runtime':dict(self.status['runtime'], pending={'roll':1})}]
            if side == 'result':
                changes.extend([{'worker_exit_error':'failed'}, {'updated_wall':99}, {'phase':'stopping'},
                                {'maintenance_disabled':False}, {'os_keys_verified':False},
                                {'status_publication_error':None}, {'status_publisher':dict(writer_alive=True, pending=0)},
                                {'status_publisher':dict(writer_alive=False, pending=1)},
                                {'command_reader':dict(final['command_reader'], thread_alive=True)},
                                {'input_event_writer':dict(writer, drain_complete=False)}])
            for change in changes:
                with self.subTest(side=side, change=change):
                    status_path.write_text(json.dumps(dict(stale, **change) if side == 'status' else stale))
                    result_path.write_text(json.dumps(dict(final, **change) if side == 'result' else final))
                    with self.assertRaises(ValueError):
                        export.export_closed_run(self.root, self.run, 'unsafe')
        result_path.write_text(json.dumps(final))
        with self.assertRaises(ValueError):
            export.export_closed_run(self.root, self.run, 'missing_proof', files=export.REQUIRED)
        manifest = export.export_closed_run(self.root, self.run, 'released')
        proof = manifest['closed_status']
        self.assertEqual((proof['phase'], proof['stale_status_phase']), ('stopped', 'stopping'))
        self.assertEqual(proof['release_evidence_sha256'], hashlib.sha256(result_path.read_bytes()).hexdigest())
        result = export.safe_unpack(Path(manifest['export_directory']) / 'evidence.zip',
                                    manifest, self.root / 'verified')
        for path in (status_path, result_path):
            self.assertEqual(path.read_bytes(), (result / path.name).read_bytes())

    def test_changed_source_fails_without_complete_manifest(self):
        original = export._fingerprint
        calls = 0
        def changing(path):
            nonlocal calls
            result = original(path)
            if path.name == 'samples.jsonl':
                calls += 1
                if calls == 1:
                    path.write_text('changed bytes', encoding='utf-8')
            return result
        with patch.object(export, '_fingerprint', side_effect=changing):
            with self.assertRaises(ValueError):
                export.export_closed_run(self.root, self.run, 'changed')
        self.assertFalse((self.root / 'runs/evidence_exports/changed/manifest.json').exists())

    def test_released_external_interrupt_preserves_failure_and_requires_witnesses(self):
        failed = dict(self.status, phase='external_interrupt',
                      error='observation_external_interruption', inputs_disabled=True)
        status_path = self.source / 'status.json'
        for mutation in ({'inputs_disabled': False}, {'error': None}, {'os_keys': ['w']},
                         {'runtime': dict(enabled=True, held=[], pending={})},
                         {'maintenance_disabled': False}):
            status_path.write_text(json.dumps(dict(failed, **mutation)), encoding='utf-8')
            with self.assertRaises(ValueError):
                export.export_closed_run(self.root, self.run, 'unsafe_failure')
        status_path.write_text(json.dumps(failed), encoding='utf-8')
        manifest = export.export_closed_run(self.root, self.run, 'safe_failure')
        result = export.safe_unpack(Path(manifest['export_directory']) / 'evidence.zip',
                                    manifest, self.root / 'failure_verified')
        self.assertEqual(json.loads((result / 'status.json').read_text()), failed)

    def test_archive_or_member_tamper_rejected_before_unpack(self):
        manifest = export.export_closed_run(self.root, self.run, 'export_one')
        archive = Path(manifest['export_directory']) / 'evidence.zip'
        broken = dict(manifest, files=[dict(row) for row in manifest['files']])
        broken['files'][0]['sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            export.safe_unpack(archive, broken, self.root / 'tampered_member')
        self.assertFalse((self.root / 'tampered_member').exists())
        with archive.open('ab') as handle:
            handle.write(b'changed')
        with self.assertRaises(ValueError):
            export.safe_unpack(archive, manifest, self.root / 'tampered_archive')
        self.assertFalse((self.root / 'tampered_archive').exists())


if __name__ == '__main__':
    unittest.main()
def test_physical_exit_needs_fresh_matching_idle_receipt(tmp_path):
    import hashlib
    from scripts.export_run_evidence import _closed_status
    run_id='live_test'
    path=tmp_path/'runs'/run_id/'partner/status.json'
    path.parent.mkdir(parents=True)
    row=dict(run_id=run_id,phase='stopped',inputs_disabled=True,maintenance_disabled=True,
             runtime=dict(enabled=False,held=[],pending={}),os_keys=['a'],os_keys_verified=True)
    path.write_text(json.dumps(row))
    path.with_name('result.json').write_text(json.dumps(row))
    path.with_name('human_capture_result.json').write_text(json.dumps(dict(
        human_side='partner',automated_combat_requests_allowed=False)))
    proof=tmp_path/'runs/practice_idle/live_test.json'
    proof.parent.mkdir()
    import pytest
    with pytest.raises(ValueError):
        _closed_status(path,run_id)
    proof.write_text(json.dumps(dict(run_id=run_id,status_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     os_keys=[],quiet_seconds=.45)))
    assert _closed_status(path,run_id)['exit_os_keys']==['a']
    path.with_name('result.json').write_text(json.dumps(dict(row,maintenance_disabled=False)))
    with pytest.raises(ValueError):
        _closed_status(path,run_id)
    path.with_name('result.json').write_text(json.dumps(row))
    path.write_text(json.dumps(dict(row,latest_observation_sequence=7)))
    with pytest.raises(ValueError):
        _closed_status(path,run_id)
