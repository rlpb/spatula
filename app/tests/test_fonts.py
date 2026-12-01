from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from font_loader import BUNDLED_FONT_FAMILY, bundled_font_paths, load_bundled_fonts


class BundledFontTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_all_declared_font_files_are_bundled(self):
        paths = bundled_font_paths()

        self.assertGreaterEqual(len(paths), 3)
        self.assertTrue(all(path.is_file() for path in paths))
        self.assertTrue(all(path.stat().st_size > 10_000 for path in paths))

    def test_bundled_font_loads_without_system_fonts(self):
        family = load_bundled_fonts()

        self.assertEqual(family, BUNDLED_FONT_FAMILY)
        self.assertIn(BUNDLED_FONT_FAMILY, QFontDatabase.families())


if __name__ == "__main__":
    unittest.main()
