import tomllib
import unittest
from pathlib import Path

from oilrouter import Router, __version__
from oilrouter.manifest import FILES, hashes
from oilrouter.router import Router as Implementation
from oilrouter.storage import ROOT


class ReleaseTests(unittest.TestCase):
    def test_complete_source_inventory(self):
        expected = {"README.md", "pyproject.toml", "uv.lock", "config.yaml", "frontier.yaml"}
        for directory in ("oilrouter", "tests"):
            expected.update(
                p.relative_to(ROOT).as_posix() for p in (ROOT / directory).rglob("*.py")
            )
        self.assertEqual(len(FILES), len(set(FILES)))
        self.assertEqual(set(FILES), expected)
        self.assertTrue(all(not Path(p).is_absolute() and ".." not in Path(p).parts for p in FILES))
        self.assertEqual(set(hashes()), expected)

    def test_public_api_and_project_name(self):
        self.assertIs(Router, Implementation)
        with (ROOT / "pyproject.toml").open("rb") as f:
            project = tomllib.load(f)["project"]
        self.assertEqual((project["name"], project["version"]), ("oilrouter", __version__))
