from __future__ import annotations

import unittest
from pathlib import Path

import yaml


APP_DIR = Path(__file__).resolve().parents[1]


class PortabilityTests(unittest.TestCase):
    def test_runtime_config_paths_stay_inside_app_folder(self):
        config = yaml.safe_load((APP_DIR / "assets" / "config.yaml").read_text(encoding="utf-8"))
        configured_paths = [
            config["project_root"],
            config["data"]["dataset_dir"],
            config["data"]["top_dir"],
            config["data"]["angled_dir"],
            config["segmentation"]["model_path"],
        ]

        for value in configured_paths:
            candidate = Path(value)
            self.assertFalse(candidate.is_absolute(), value)
            resolved = (APP_DIR / candidate).resolve()
            self.assertTrue(resolved.is_relative_to(APP_DIR), value)


if __name__ == "__main__":
    unittest.main()
