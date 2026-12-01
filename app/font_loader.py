from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication


APP_DIR = Path(__file__).resolve().parent
FONT_DIR = APP_DIR / "assets" / "fonts"
BUNDLED_FONT_FAMILY = "Poppins"
FONT_FILES = (
    "Poppins-Regular.ttf",
    "Poppins-SemiBold.ttf",
    "Poppins-Bold.ttf",
)
_loaded = False


def bundled_font_paths() -> tuple[Path, ...]:
    return tuple(FONT_DIR / name for name in FONT_FILES)


def load_bundled_fonts() -> str:
    global _loaded
    if _loaded and BUNDLED_FONT_FAMILY in QFontDatabase.families():
        return BUNDLED_FONT_FAMILY
    if QApplication.instance() is None:
        raise RuntimeError("A QApplication must exist before loading fonts.")

    missing = [path.name for path in bundled_font_paths() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Bundled fonts missing: {', '.join(missing)}")

    loaded_families = set()
    for path in bundled_font_paths():
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id < 0:
            raise RuntimeError(f"Cannot load font: {path.name}")
        loaded_families.update(QFontDatabase.applicationFontFamilies(font_id))

    if BUNDLED_FONT_FAMILY not in loaded_families:
        raise RuntimeError(
            f"Unexpected font family: {sorted(loaded_families)}"
        )
    _loaded = True
    return BUNDLED_FONT_FAMILY
