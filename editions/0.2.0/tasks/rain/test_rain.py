"""Run with python -m unittest discover -s tasks/rain."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from audit_data import audit
import prepare
import score


class TestRadar(unittest.TestCase):
    def test_window_coverage(self):
        for event_id in ('A', 'B', 'C', 'D'):
            starts = [prepare.windows('test', event_id, i)[0] for i in range(3)]
            self.assertEqual(sorted(starts), [0, 12, 24])
            self.assertEqual(prepare.windows('train', event_id, 0), [0, 12, 24])
            self.assertEqual(prepare.windows('dev', event_id, 0, 'full'), [0, 12, 24])

    def test_inclusive_and_empty(self):
        # Include equality at every threshold. Compare to literal scalar decisions.
        t = np.array([[[0, 16, 74, 133, 160, 181, 219, 255]]])
        p = np.array([[[16., 15.99, 74., 133., 181., 0., 219., 16.]]])
        nums = score.counts(p, t)
        for i, threshold in enumerate((16, 74, 133, 160, 181, 219)):
            hits = sum(min(x, y) >= threshold for x, y in zip(p.flat, t.flat))
            missed = sum(x < threshold <= y for x, y in zip(p.flat, t.flat))
            false = sum(y < threshold <= x for x, y in zip(p.flat, t.flat))
            np.testing.assert_array_equal(nums[i, 0], [hits, missed, false])
        np.testing.assert_array_equal(score.csi(np.zeros((6, 3))), np.zeros(6))

    def test_pooled_counts_and_aggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for fold, (hits, missed) in enumerate(((1, 0), (0, 5), (1, 3))):
                nums = np.zeros((6, 12, 3), dtype=np.int64)
                nums[:, fold, :] = [hits, missed, 0]
                stats = score.metrics(nums, 9., 1)
                stats.update(fold=fold, scale='pilot', split='test', events_sha256='cohort')
                path = Path(tmp) / f'{fold}.json'
                path.write_text(json.dumps(stats))
                paths.append(path)
            result = score.aggregate(paths)
            self.assertEqual(result['n'], 3)
            self.assertAlmostEqual(result['score'], 2 / (10 + 1e-4))
            self.assertAlmostEqual(result['mse'], 9 / (255**2 * np.prod(score.SHAPE)))
            with self.assertRaises(ValueError):
                score.aggregate([paths[0], paths[0], paths[1]])
            stats['events_sha256'] = 'other'
            paths[2].write_text(json.dumps(stats))
            with self.assertRaises(ValueError):
                score.aggregate(paths)

    def test_safe_forecast(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'forecast.npy'
            arr = np.zeros(score.SHAPE, dtype=np.float32, order='F')
            arr[0, 2, 7] = 74.
            np.save(path, arr)
            np.testing.assert_array_equal(score.load_forecast(path), arr)
            for bad in (np.nan, np.inf, -1., 256.):
                arr[0, 0, 0] = bad
                np.save(path, arr)
                with self.assertRaises(ValueError):
                    score.load_forecast(path)
            for bad in (arr.astype(bool), arr[:1], np.array([None], dtype=object)):
                np.save(path, bad)
                with self.assertRaises(ValueError):
                    score.load_forecast(path)
            np.save(path, np.zeros(score.SHAPE, dtype='u1'))
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                score.load_forecast(path)
            link = Path(tmp) / 'link.npy'
            link.symlink_to(path)
            with self.assertRaises(ValueError):
                score.load_forecast(link)

    def test_transfer_sidecars_and_frame_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = dict(scale='pilot', fold=0, splits={})
            # Constant dry frames may repeat natively. Distinguish those from scored echoes.
            for split in ('train', 'dev', 'test'):
                inp = root / split / 'input'
                gold = root / 'private' if split == 'test' else root / split / 'target'
                inp.mkdir(parents=True)
                gold.mkdir()
                manifest['splits'][split] = []
                for start in prepare.windows(split, split, 0):
                    name = f'{split}{start}.npy'
                    manifest['splits'][split].append(dict(id=split, start=start, name=name))
                    np.save(inp / name, np.zeros((13, 384, 384), dtype='u1'))
                    np.save(gold / name, np.zeros(score.SHAPE, dtype='u1'))
            (root / 'manifest.json').write_text(json.dumps(manifest))
            result = audit(root)
            self.assertEqual(result['shared_private_frames'], 12)
            self.assertEqual(result['shared_frames_at_or_above_16'], 0)
            (root / 'test/input/._extra.npy').touch()
            with self.assertRaises(ValueError):
                audit(root)

    def test_no_missing_or_extra(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'pred').mkdir()
            (root / 'manifest.json').write_text(json.dumps(dict(splits={'test': [{'name': 'a.npy'}]})))
            with self.assertRaises(ValueError):
                score.score(root, root / 'pred')
            for f in ['a.npy', 'b.npy']:
                (root / 'pred' / f).touch()
            with self.assertRaises(ValueError):
                score.score(root, root / 'pred')


if __name__ == '__main__':
    unittest.main()
