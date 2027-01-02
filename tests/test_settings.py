import unittest
from configparser import ConfigParser, MissingSectionHeaderError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from simsio import settings


class TestRcContext(unittest.TestCase):
    def setUp(self):
        self.rc = ConfigParser(interpolation=None)
        self.rc["DEFAULT"] = {"keep": "original"}
        self.rc["configs"] = {"directory": "original"}
        self.enterContext(patch.object(settings, "rc", self.rc))
        self.path = Path(self.enterContext(TemporaryDirectory())) / "override.ini"
        self.path.write_text(
            "[DEFAULT]\nkeep = changed\nextra = temporary\n[configs]\ndirectory = override\n",
            encoding="utf-8",
        )

    def check_restored(self):
        self.assertIs(settings.rc, self.rc)
        self.assertEqual(self.rc["configs"]["directory"], "original")
        self.assertEqual(self.rc.defaults(), {"keep": "original"})

    def test_normal_exit(self):
        with settings.rc_context(self.path, reset=True):
            self.assertEqual(self.rc["configs"]["directory"], "override")
            self.assertEqual(self.rc["DEFAULT"]["extra"], "temporary")
        self.check_restored()

    def test_body_error(self):
        with (
            self.assertRaisesRegex(RuntimeError, "interrupted"),
            settings.rc_context(self.path, reset=False),
        ):
            self.assertEqual(self.rc["configs"]["directory"], "override")
            raise RuntimeError("interrupted")
        self.check_restored()

    def test_read_error(self):
        self.path.write_text("missing section\n", encoding="utf-8")
        with (
            self.assertRaises(MissingSectionHeaderError),
            settings.rc_context(self.path, reset=True),
        ):
            self.fail("invalid input should prevent entry")
        self.check_restored()

    def test_nested_context(self):
        with patch.object(settings, "RC_FILE", self.path), settings.rc_context([]):
            with settings.rc_context([], reset=False):
                self.rc["configs"]["directory"] = "inner"
            self.assertEqual(self.rc["configs"]["directory"], "override")
        self.check_restored()
