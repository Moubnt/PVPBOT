"""Temporary plain files only; no imports from runtime, model or device code."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from pvpbot2.source_snapshot import SourceSnapshotError, save_source_snapshot


class SourceSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = {'pvpbot2/core.py': b'print("exact version")\n',
                      'pvpbot/memory/reader.py': b'# copied reader\n',
                      'scripts/worker.py': b'# inert fixture\n',
                      'requirements-lock.txt': b'example==1\n',
                      'configs/actions/base_actions.toml': b'version=2\n'}
        self.hashes = {}
        for relative, data in self.files.items():
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            self.hashes[relative] = hashlib.sha256(data).hexdigest()

    def test_archive_has_exact_manifest_bytes_and_no_local_credentials(self):
        private = self.root / 'configs/local/pair.json'
        private.parent.mkdir(parents=True)
        private.write_text('DO NOT COPY', encoding='utf-8')
        # New source after the manifest was made must not masquerade as old code.
        (self.root / 'pvpbot2/new_after_run_start.py').write_text('# new', encoding='utf-8')
        result = save_source_snapshot(self.root, 'snapshot', self.hashes)
        with zipfile.ZipFile(result['archive_path']) as archive:
            self.assertEqual(set(archive.namelist()), set(self.files))
            for path, data in self.files.items():
                self.assertEqual(archive.read(path), data)
        self.assertEqual(result['archive_sha256'], hashlib.sha256(Path(result['archive_path']).read_bytes()).hexdigest())
        self.assertEqual(json.loads(Path(result['manifest_path']).read_text(encoding='utf-8'))['source_manifest_hashes'], self.hashes)

    def test_existing_even_empty_target_never_overwritten(self):
        target = self.root / 'exists'
        target.mkdir()
        with self.assertRaises(FileExistsError):
            save_source_snapshot(self.root, target, self.hashes)
        self.assertEqual(list(target.iterdir()), [])

    def test_changed_historical_file_fails_before_target_is_created(self):
        (self.root / 'pvpbot2/core.py').write_bytes(b'# different version')
        with self.assertRaises(SourceSnapshotError) as error:
            save_source_snapshot(self.root, 'changed', self.hashes)
        self.assertFalse(error.exception.report['complete'])
        self.assertIn('cannot_reconstruct_historical_bytes_from_hash', str(error.exception))
        self.assertFalse((self.root / 'changed').exists())

    def test_sensitive_traversal_alias_and_noncode_manifest_paths_rejected(self):
        for relative in ['configs/local/pair.json', 'configs/actions/../local/pair.json',
                         'scripts/../pvpbot2/core.py', 'scripts\\worker.py', 'scripts/worker.py:secret',
                         'data/frame_data/1.17/animations.json', 'scripts/con.py',
                         'pvpbot2/subtree/file.py']:
            with self.subTest(relative=relative), self.assertRaises(SourceSnapshotError):
                save_source_snapshot(self.root, 'bad', {relative: '0'*64})
        with self.assertRaises(SourceSnapshotError):
            save_source_snapshot(self.root, 'bad', {'scripts/A.py':'0'*64, 'scripts/a.py':'0'*64})
        self.assertFalse((self.root / 'bad').exists())

    def test_source_alias_and_missing_file_cannot_be_claimed_as_snapshot(self):
        (self.root / 'scripts/worker.py').unlink()
        with self.assertRaises(SourceSnapshotError):
            save_source_snapshot(self.root, 'missing', self.hashes)
        # resolve aliases are rejected without needing Windows symlink privileges.
        original = Path.resolve
        def aliased(path, *args, **kwargs):
            if path == self.root / 'pvpbot2/core.py':
                return self.root / 'configs/local/credentials.py'
            return original(path, *args, **kwargs)
        with patch.object(Path, 'resolve', aliased), self.assertRaises(SourceSnapshotError):
            save_source_snapshot(self.root, 'aliased', {'pvpbot2/core.py':self.hashes['pvpbot2/core.py']})

    def test_archive_copies_verified_buffer_not_a_later_live_file_edit(self):
        original = zipfile.ZipFile.writestr
        def edit_during_write(archive, info, data, *args, **kwargs):
            (self.root / 'pvpbot2/core.py').write_bytes(b'# edited after capture')
            return original(archive, info, data, *args, **kwargs)
        with patch.object(zipfile.ZipFile, 'writestr', edit_during_write):
            result = save_source_snapshot(self.root, 'captured', self.hashes)
        with zipfile.ZipFile(result['archive_path']) as archive:
            self.assertEqual(archive.read('pvpbot2/core.py'), self.files['pvpbot2/core.py'])

    def test_size_bound_and_write_failure_do_not_publish_complete_manifest(self):
        with self.assertRaises(SourceSnapshotError):
            save_source_snapshot(self.root, 'too_large', self.hashes, max_total_bytes=3)
        self.assertFalse((self.root / 'too_large').exists())
        with patch.object(zipfile.ZipFile, 'writestr', side_effect=OSError('fixture full disk')):
            with self.assertRaises(SourceSnapshotError):
                save_source_snapshot(self.root, 'failed', self.hashes)
        self.assertFalse((self.root / 'failed/manifest.json').exists())
        with self.assertRaises(FileExistsError):
            save_source_snapshot(self.root, 'failed', self.hashes)

    def test_exact_total_bound_allows_remaining_empty_python_file(self):
        (self.root / 'scripts/zzz_empty.py').write_bytes(b'')
        hashes = {**self.hashes, 'scripts/zzz_empty.py':hashlib.sha256(b'').hexdigest()}
        result = save_source_snapshot(self.root, 'exact_bound', hashes,
                                      max_total_bytes=sum(map(len, self.files.values())))
        self.assertTrue(result['complete'])
        self.assertEqual(result['file_count'], len(hashes))


if __name__ == '__main__':
    unittest.main()
