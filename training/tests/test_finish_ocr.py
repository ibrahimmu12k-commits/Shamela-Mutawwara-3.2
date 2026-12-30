import sqlite3
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finish_ocr import create_shortcut, integrity


class FinishTest(unittest.TestCase):
    def test_valid_and_corrupt_databases_are_not_modified(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            db_dir = root / "database"
            db_dir.mkdir()
            book = db_dir / "كتاب #1.db"
            with closing(sqlite3.connect(book)) as db:
                db.execute("CREATE TABLE page (id INTEGER)")
            bad = db_dir / "bad.sqlite"
            bad.write_bytes(b"not a database")
            before = {p: p.read_bytes() for p in db_dir.iterdir()}
            report = integrity(root)
            self.assertTrue(report["database/كتاب #1.db"]["ok"])
            self.assertFalse(report["database/bad.sqlite"]["ok"])
            self.assertEqual(before, {p: p.read_bytes() for p in db_dir.iterdir()})

    def test_no_database_is_not_success(self):
        with TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            integrity(Path(folder))

    def test_other_installation_is_rejected(self):
        with TemporaryDirectory() as folder, patch("finish_ocr.subprocess.run") as run:
            with self.assertRaises(RuntimeError):
                create_shortcut(Path(folder))
            run.assert_not_called()
