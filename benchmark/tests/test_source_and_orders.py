"""Paper-only contracts for the public Flickr8k layout and nominated source."""

import tempfile
import unittest
from pathlib import Path

from hlbench import audit
from hlbench.records import write

if not (Path(__file__).resolve().parents[1] / "tasks/vision").is_dir():
    raise unittest.SkipTest("Task is not installed")

from tasks.vision.prepare import orders_for
from tasks.vision.tests import audit as vision


class PublicOrder(unittest.TestCase):
    def test_fresh_test_and_exact_public_orders(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "orders.json"
            first, second = orders_for(path), orders_for(path)
            public = {key: first[key] for key in ("train", "dev")}
            # Independent commitment from the two historical preview cohorts.
            self.assertEqual(
                audit.digest(public),
                "db1f561eaf1767263556dc798f3439572b825d7f61a34671b1d43d47c14db401",
            )
            for key in public:
                self.assertEqual(first[key], second[key])
            for i, size in enumerate((1000, 5000)):
                self.assertEqual(sorted(first["test"][i]), list(range(size)))
                self.assertNotEqual(first["test"][i], second["test"][i])
            write(path, first)
            self.assertEqual(orders_for(path), first)
            self.assertEqual(orders_for(path.with_name("new"), path), first)

    def test_existing_and_supplied_order_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "orders.json"
            orders = orders_for(path)
            for split in ("train", "dev"):
                for axis in orders[split]:
                    axis[0], axis[1] = axis[1], axis[0]
                    write(path, orders)
                    with self.assertRaisesRegex(ValueError, "train/dev order"):
                        orders_for(path)
                    with self.assertRaisesRegex(ValueError, "train/dev order"):
                        orders_for(path.with_name("new"), path)
                    with self.assertRaisesRegex(ValueError, "train/dev order"):
                        vision._check_public_vision(orders, {})
                    axis[0], axis[1] = axis[1], axis[0]
