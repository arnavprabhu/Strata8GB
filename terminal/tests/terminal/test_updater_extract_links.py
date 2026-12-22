"""Regression tests for symlink path traversal protection in updater._extract_with_links."""

from __future__ import annotations

import io
import os
import tarfile
import tempfile
import unittest
from pathlib import Path

from strata_control import components, updater


def _make_tar(archive_path: Path, entries: list[tuple[str, str, bytes | str]]) -> Path:
    """Build a .tar.gz archive from (kind, name, payload) tuples.

    kind is one of 'file', 'dir', or 'symlink'.
    """
    with tarfile.open(archive_path, "w:gz") as tar:
        for kind, name, payload in entries:
            info = tarfile.TarInfo(name=name)
            if kind == "dir":
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            elif kind == "file":
                data = payload if isinstance(payload, bytes) else payload.encode("utf-8")
                info.type = tarfile.REGTYPE
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = str(payload)
                tar.addfile(info)
            else:
                raise ValueError(f"unsupported kind: {kind}")
    return archive_path


class ExtractWithLinksSecurityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="strata-extract-links-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_chained_relative_symlinks_are_refused(self):
        archive = _make_tar(self.root / "chained.tar.gz", [
            ("symlink", "a/b", ".."),
            ("symlink", "a/b/escape", ".."),
            ("symlink", "a/b/escape/canary_link", "."),
        ])
        dest = self.root / "dest"
        with self.assertRaises(updater.UpdateError):
            updater.extract(archive, dest, "tar.gz", installed_bytes=1024 * 1024, allow_links=True)
        self.assertFalse((dest.parent / "canary_link").is_symlink())
        self.assertFalse(dest.exists())

        with self.assertRaises(components.UnsafeArchive):
            updater._extract_with_links(archive, self.root / "direct", "tar.gz")
        self.assertFalse((self.root / "canary_link").is_symlink())

    def test_symlink_to_symlink_target_chain_escaping_root_is_refused(self):
        archive = _make_tar(self.root / "chain_target.tar.gz", [
            ("symlink", "a/b", ".."),
            ("symlink", "c", "a/b/.."),
        ])
        dest = self.root / "dest"
        with self.assertRaises(updater.UpdateError):
            updater.extract(archive, dest, "tar.gz", installed_bytes=1024 * 1024, allow_links=True)
        self.assertFalse(dest.exists())

        with self.assertRaises(components.UnsafeArchive):
            updater._extract_with_links(archive, self.root / "direct", "tar.gz")

    def test_file_or_dir_traversing_symlink_ancestor_is_refused_in_either_order(self):
        for order_name, entries in (
            ("symlink_first", [
                ("symlink", "a/b", ".."),
                ("file", "a/b/payload.txt", b"escape"),
            ]),
            ("file_first", [
                ("file", "a/b/payload.txt", b"escape"),
                ("symlink", "a/b", ".."),
            ]),
            ("dir_under_symlink", [
                ("symlink", "a/b", ".."),
                ("dir", "a/b/sub", b""),
            ]),
        ):
            with self.subTest(order_name):
                archive = _make_tar(self.root / f"{order_name}.tar.gz", entries)
                dest = self.root / f"dest-{order_name}"
                with self.assertRaises(updater.UpdateError):
                    updater.extract(archive, dest, "tar.gz", installed_bytes=1024 * 1024, allow_links=True)
                self.assertFalse(dest.exists())
                self.assertFalse((self.root / "payload.txt").exists())

    def test_duplicate_and_colliding_symlink_paths_are_refused(self):
        cases = (
            ("duplicate_symlink", [
                ("symlink", "lib/foo", "bar"),
                ("symlink", "lib/foo", "baz"),
            ]),
            ("file_then_symlink", [
                ("file", "lib/foo", b"data"),
                ("symlink", "lib/foo", "bar"),
            ]),
            ("symlink_then_file", [
                ("symlink", "lib/foo", "bar"),
                ("file", "lib/foo", b"data"),
            ]),
            ("dir_then_symlink", [
                ("dir", "lib/foo", b""),
                ("symlink", "lib/foo", "bar"),
            ]),
            ("symlink_then_dir", [
                ("symlink", "lib/foo", "bar"),
                ("dir", "lib/foo", b""),
            ]),
        )
        for case_name, entries in cases:
            with self.subTest(case_name):
                archive = _make_tar(self.root / f"{case_name}.tar.gz", entries)
                with self.assertRaises(components.UnsafeArchive):
                    updater._extract_with_links(archive, self.root / f"dest-{case_name}", "tar.gz")

    def test_symlink_loop_is_refused(self):
        cases = (
            ("mutual", [
                ("symlink", "a", "b"),
                ("symlink", "b", "a"),
            ]),
            ("self", [
                ("symlink", "self", "self"),
            ]),
            ("via_dir_symlink", [
                ("symlink", "d", "."),
                ("symlink", "e", "d/e"),
            ]),
        )
        for case_name, entries in cases:
            with self.subTest(case_name):
                archive = _make_tar(self.root / f"loop-{case_name}.tar.gz", entries)
                dest = self.root / f"dest-loop-{case_name}"
                with self.assertRaises(updater.UpdateError):
                    updater.extract(archive, dest, "tar.gz", installed_bytes=1024 * 1024, allow_links=True)
                self.assertFalse(dest.exists())

    def test_legitimate_relative_symlinks_extract_cleanly(self):
        archive = _make_tar(self.root / "valid.tar.gz", [
            ("dir", "lib", b""),
            ("file", "lib/libpython.so.1.0", b"elf-bytes"),
            ("symlink", "lib/libpython.so", "libpython.so.1.0"),
            # Forward-referenced symlink chain staying inside root
            ("symlink", "bin/py", "py3"),
            ("symlink", "bin/py3", "../lib/libpython.so"),
            # Dangling relative symlink staying inside root
            ("symlink", "lib/dangling.so", "missing.so.1"),
        ])
        dest = self.root / "valid-dest"
        updater.extract(archive, dest, "tar.gz", installed_bytes=1024 * 1024, allow_links=True)
        self.assertTrue((dest / "lib" / "libpython.so").is_symlink())
        self.assertEqual(os.readlink(dest / "lib" / "libpython.so"), "libpython.so.1.0")
        self.assertEqual((dest / "lib" / "libpython.so").read_bytes(), b"elf-bytes")
        self.assertEqual((dest / "bin" / "py").read_bytes(), b"elf-bytes")
        self.assertTrue((dest / "lib" / "dangling.so").is_symlink())
        self.assertEqual(os.readlink(dest / "lib" / "dangling.so"), "missing.so.1")


if __name__ == "__main__":
    unittest.main()
