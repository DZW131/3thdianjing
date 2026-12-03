from pathlib import Path
import tempfile
import unittest

from prepare_sarcomere_sequence_benchmark import SNAPSHOT_NAMES, digest, verify_frozen_case


class FrozenInputTests(unittest.TestCase):
    def test_snapshots_do_not_depend_on_original_source_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in SNAPSHOT_NAMES:
                (root/name).write_bytes(name.encode())
            spec = dict(source_graph='nonexistent/original.json',
                        snapshot_sha256={name: digest(root/name) for name in SNAPSHOT_NAMES})
            verify_frozen_case(root, spec)
            (root/'region_ids.tif').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                verify_frozen_case(root, spec)

    def test_legacy_and_missing_snapshot_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'Missing complete'):
                verify_frozen_case(folder, dict(source_graph='mutable/source.json'))
            spec = dict(snapshot_sha256={name: 'missing' for name in SNAPSHOT_NAMES})
            with self.assertRaisesRegex(ValueError, 'missing or changed'):
                verify_frozen_case(folder, spec)


if __name__ == '__main__':
    unittest.main()
