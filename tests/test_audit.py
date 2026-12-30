"""数据审计的关键错误路径：损坏图片与训练/验证泄漏。"""

import tempfile
from pathlib import Path
import unittest

from PIL import Image

from captioning.data.audit import audit


class AuditTests(unittest.TestCase):
    def test_reports_corrupt_and_cross_split_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            train = root / "Train"
            val = root / "Val"
            train.mkdir()
            val.mkdir()
            image = Image.new("RGB", (8, 8), color="red")
            image.save(train / "a.jpg")
            (val / "same.jpg").write_bytes((train / "a.jpg").read_bytes())
            (val / "broken.jpg").write_bytes(b"not a jpeg")
            config = {"dataset": {
                "train_dir": "Train", "val_dir": "Val",
                "expected_train_count": 1, "expected_val_count": 2,
            }}

            records, summary = audit(config, root)

            self.assertEqual(len(records), 3)
            self.assertEqual(summary["counts"], {"train": 1, "val": 2})
            self.assertEqual(len(summary["invalid_images"]), 1)
            self.assertEqual(len(summary["cross_split_duplicate_groups"]), 1)


if __name__ == "__main__":
    unittest.main()
