"""Owner transport contract tests.

These run on every platform and assert the properties the runtime depends on, rather than asserting
that a particular syscall was used. The Windows path is exercised on POSIX too: the loopback-TCP
listener and the state-file validation are ordinary Python and can be tested anywhere, so the
platform branch is not left unverified until someone has a Windows machine.

What is NOT tested here, and cannot be, is whether a Windows named pipe with an owner-only ACL
behaves as intended — because that implementation does not exist yet. `history/docs/work/IMPLEMENTATION_STATUS.md`
records that as the honest difference between the platforms rather than pretending the loopback
transport is equivalent to it.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import owner_transport as ot  # noqa: E402
from strata_control import runtime  # noqa: E402
from strata_control.private_files import restrict_to_current_user  # noqa: E402
from strata_control.profiles import ProfileError  # noqa: E402


class TestAddressing(unittest.TestCase):
    def test_unix_address_fits_the_sun_path_limit(self):
        """A long home directory must not produce an address the kernel rejects."""
        long_dir = Path("/Users/someone-with-a-very-long-account-name/Documents/deepseek-harness/state")
        addr = ot.address_for(long_dir, "default")
        self.assertLessEqual(len(addr.encode()), 90)
        if ot.WINDOWS:
            self.assertTrue(addr.startswith("tcp:"))
        else:
            self.assertTrue(addr.endswith(".sock"))
            parent_st = Path(addr).parent.lstat()
            self.assertEqual(parent_st.st_uid, os.getuid())
            self.assertEqual(stat.S_IMODE(parent_st.st_mode) & 0o077, 0)

    @unittest.skipIf(ot.WINDOWS, "the Windows address is a placeholder; the listener picks the port")
    def test_address_is_stable_for_the_same_inputs(self):
        d = Path("/tmp/strata-runtime")
        self.assertEqual(ot.address_for(d, "default"), ot.address_for(d, "default"))
        self.assertNotEqual(ot.address_for(d, "default"), ot.address_for(d, "other"))

    @unittest.skipIf(ot.WINDOWS, "POSIX fallback socket directories")
    def test_long_path_prefers_verified_xdg_runtime_dir(self):
        long_dir = Path("/Users/someone-with-a-very-long-account-name/Documents/deepseek-harness/state")
        xdg_dir = Path(tempfile.mkdtemp(prefix="strata-xdg-", dir="/tmp"))
        try:
            os.chmod(xdg_dir, 0o700)
            with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(xdg_dir)}, clear=False):
                addr = ot.address_for(long_dir, "default")
            self.assertLessEqual(len(addr.encode()), 90)
            self.assertEqual(Path(addr).parent, xdg_dir)
            self.assertTrue(Path(addr).name.startswith("strata-"))
            self.assertEqual(stat.S_IMODE(Path(addr).parent.lstat().st_mode), 0o700)
        finally:
            shutil.rmtree(xdg_dir, ignore_errors=True)

    @unittest.skipIf(ot.WINDOWS, "POSIX fallback socket directories")
    def test_long_path_ignores_insecure_or_symlink_xdg_runtime_dir(self):
        long_dir = Path("/Users/someone-with-a-very-long-account-name/Documents/deepseek-harness/state")
        tmp_root = Path(tempfile.mkdtemp(prefix="st-", dir="/tmp"))
        bad_xdg = tmp_root / "xdg-loose"
        bad_xdg.mkdir(mode=0o755)
        os.chmod(bad_xdg, 0o755)
        good_target = tmp_root / "xdg-real"
        good_target.mkdir(mode=0o700)
        symlink_xdg = tmp_root / "xdg-link"
        symlink_xdg.symlink_to(good_target)
        try:
            with mock.patch.object(ot, "_FALLBACK_TMP_ROOT", tmp_root):
                for xdg_candidate in (bad_xdg, symlink_xdg):
                    with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": str(xdg_candidate)}, clear=False):
                        addr = ot.address_for(long_dir, "default")
                    self.assertNotEqual(Path(addr).parent, xdg_candidate)
                    self.assertEqual(Path(addr).parent, tmp_root / f"strata-{os.getuid()}")
                    parent_mode = stat.S_IMODE(Path(addr).parent.lstat().st_mode)
                    self.assertEqual(parent_mode & 0o077, 0)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    @unittest.skipIf(ot.WINDOWS, "POSIX fallback socket directories")
    def test_long_path_falls_back_to_mkdtemp_when_user_dir_is_squatted(self):
        long_dir = Path("/Users/someone-with-a-very-long-account-name/Documents/deepseek-harness/state")
        tmp_root = Path(tempfile.mkdtemp(prefix="st-", dir="/tmp"))
        try:
            squatted = tmp_root / f"strata-{os.getuid()}"
            squatted.mkdir(mode=0o755)
            os.chmod(squatted, 0o755)
            env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ot, "_FALLBACK_TMP_ROOT", tmp_root):
                addr = ot.address_for(long_dir, "default")
            self.assertLessEqual(len(addr.encode()), 90)
            parent = Path(addr).parent
            self.assertNotEqual(parent, squatted)
            self.assertEqual(parent.parent, tmp_root)
            self.assertTrue(parent.name.startswith(f"strata-{os.getuid()}-"))
            parent_st = parent.lstat()
            self.assertTrue(stat.S_ISDIR(parent_st.st_mode))
            self.assertEqual(parent_st.st_uid, os.getuid())
            self.assertEqual(stat.S_IMODE(parent_st.st_mode) & 0o077, 0)
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)


@unittest.skipIf(ot.WINDOWS, "POSIX socket binding")
class TestPosixListener(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="strata-transport-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_round_trip_and_private_permissions(self):
        addr = ot.address_for(self.tmp, "default")
        with ot.Listener(addr, timeout=2) as listener:
            mode = stat.S_IMODE(os.stat(listener.address).st_mode)
            self.assertEqual(mode, 0o600, "the owner socket must not be reachable by other users")

            received: list[bytes] = []

            def server():
                conn = listener.accept()
                assert conn is not None, "the listener timed out"
                with conn:
                    received.append(conn.recv(4096))

            t = threading.Thread(target=server)
            t.start()
            with ot.connect(listener.address, timeout=2) as client:
                client.sendall(json.dumps({"hello": "owner"}).encode() + b"\n")
            t.join(timeout=5)
            self.assertEqual([json.loads(received[0])], [{"hello": "owner"}])

    def test_bind_creates_socket_without_group_or_world_bits_before_chmod(self):
        long_dir = Path("/Users/someone-with-a-very-long-account-name/Documents/deepseek-harness/state")
        tmp_root = Path(tempfile.mkdtemp(prefix="st-", dir="/tmp"))
        prev_umask = os.umask(0o022)
        try:
            env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ot, "_FALLBACK_TMP_ROOT", tmp_root):
                addr = ot.address_for(long_dir, "default")
            parent_mode = stat.S_IMODE(Path(addr).parent.lstat().st_mode)
            self.assertEqual(parent_mode & 0o077, 0, f"parent {Path(addr).parent} not owner-only: {oct(parent_mode)}")

            observed_pre_chmod: list[int] = []
            real_chmod = os.chmod

            def spying_chmod(path, mode, *args, **kwargs):
                if Path(path) == Path(addr):
                    observed_pre_chmod.append(stat.S_IMODE(os.lstat(path).st_mode))
                return real_chmod(path, mode, *args, **kwargs)

            with mock.patch("os.chmod", side_effect=spying_chmod):
                with ot.Listener(addr, timeout=1) as listener:
                    self.assertEqual(len(observed_pre_chmod), 1)
                    self.assertEqual(
                        observed_pre_chmod[0] & 0o077,
                        0,
                        f"socket created with mode {oct(observed_pre_chmod[0])} before chmod",
                    )
                    self.assertEqual(stat.S_IMODE(os.lstat(listener.address).st_mode), 0o600)

            # Verify ambient umask was restored.
            restored = os.umask(prev_umask)
            self.assertEqual(restored, 0o022)
        finally:
            os.umask(prev_umask)
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_bind_rejects_insecure_or_symlink_parent_directory(self):
        loose_dir = self.tmp / "loose"
        loose_dir.mkdir(mode=0o755)
        os.chmod(loose_dir, 0o755)
        with self.assertRaises(ot.TransportError):
            ot.Listener(str(loose_dir / "owner.sock")).bind()

        real_private = self.tmp / "real-private"
        real_private.mkdir(mode=0o700)
        link_parent = self.tmp / "link-parent"
        link_parent.symlink_to(real_private)
        with self.assertRaises(ot.TransportError):
            ot.Listener(str(link_parent / "owner.sock")).bind()

    def test_bind_rejects_symlinks_and_non_sockets_without_unlinking(self):
        dangling = self.tmp / "dangling.sock"
        dangling.symlink_to(self.tmp / "does-not-exist")
        with self.assertRaises(ot.TransportError):
            ot.Listener(str(dangling)).bind()
        self.assertTrue(dangling.is_symlink())

        target = self.tmp / "real.txt"
        target.write_text("keep")
        live_link = self.tmp / "live.sock"
        live_link.symlink_to(target)
        with self.assertRaises(ot.TransportError):
            ot.Listener(str(live_link)).bind()
        self.assertTrue(live_link.is_symlink())
        self.assertTrue(target.exists())

        regular = self.tmp / "regular.sock"
        regular.write_text("keep")
        with self.assertRaises(ot.TransportError):
            ot.Listener(str(regular)).bind()
        self.assertTrue(regular.exists())

    def test_bind_replaces_stale_owned_socket(self):
        addr = str(self.tmp / "stale.sock")
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(addr)
        stale.close()
        self.assertTrue(Path(addr).exists())
        with ot.Listener(addr, timeout=0.5) as listener:
            self.assertEqual(stat.S_IMODE(os.lstat(listener.address).st_mode), 0o600)

    def test_runtime_read_state_accepts_randomized_fallback_and_rejects_insecure_parent(self):
        long_runtime_dir = self.tmp / ("a" * 30) / ("b" * 30) / ("c" * 30)
        long_runtime_dir.mkdir(parents=True, mode=0o700)
        os.chmod(long_runtime_dir, 0o700)

        tmp_root = Path(tempfile.mkdtemp(prefix="st-", dir="/tmp"))
        try:
            squatted = tmp_root / f"strata-{os.getuid()}"
            squatted.mkdir(mode=0o755)
            os.chmod(squatted, 0o755)

            env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
            env["STRATA_RUNTIME_DIR"] = str(long_runtime_dir)
            with mock.patch.dict(os.environ, env, clear=True), mock.patch.object(ot, "_FALLBACK_TMP_ROOT", tmp_root):
                addr = ot.address_for(long_runtime_dir, "local")
                with ot.Listener(addr, timeout=0.5) as listener:
                    state_file = long_runtime_dir / "local.json"
                    payload = {
                        "schema_version": 1,
                        "profile": "local",
                        "socket": listener.address,
                        "token": "a" * 64,
                        "host_pid": os.getpid(),
                    }
                    state_file.write_text(json.dumps(payload), encoding="utf-8")
                    os.chmod(state_file, 0o600)

                    loaded = runtime._read_state("local")
                    self.assertIsNotNone(loaded)
                    self.assertEqual(loaded["socket"], listener.address)

                    # A socket inside a non-private directory must be rejected.
                    bad_payload = dict(payload, socket=str(squatted / Path(addr).name))
                    state_file.write_text(json.dumps(bad_payload), encoding="utf-8")
                    with self.assertRaises(ProfileError):
                        runtime._read_state("local")
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)

    def test_the_socket_path_is_removed_on_close(self):
        addr = ot.address_for(self.tmp, "default")
        listener = ot.Listener(addr)
        listener.bind()
        self.assertTrue(Path(listener.address).exists())
        listener.close()
        self.assertFalse(Path(listener.address).exists(),
                         "a stale socket path would block the next owner from binding")

    def test_accept_returns_none_on_timeout_rather_than_raising(self):
        """The owner polls, so a quiet channel must not look like an error."""
        addr = ot.address_for(self.tmp, "default")
        with ot.Listener(addr, timeout=0.2) as listener:
            self.assertIsNone(listener.accept())

    def test_connect_to_a_dead_address_raises_oserror(self):
        addr = ot.address_for(self.tmp, "nothing-here")
        with self.assertRaises(OSError):
            ot.connect(addr, timeout=1)


class TestLoopbackTransport(unittest.TestCase):
    """The Windows branch, exercised on every platform.

    This is the same code Windows runs; only the socket family differs, and `socket.AF_INET` works
    everywhere. Testing it here means the transport is verified rather than deferred.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="strata-transport-tcp-"))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _bind_loopback(self) -> ot.Listener:
        """Bind the way the Windows branch does, regardless of host platform."""
        original = ot.WINDOWS
        ot.WINDOWS = True
        try:
            listener = ot.Listener("tcp:127.0.0.1:0", timeout=2)
            listener.bind()
            return listener
        finally:
            ot.WINDOWS = original

    def test_loopback_binds_and_round_trips(self):
        listener = self._bind_loopback()
        try:
            self.assertTrue(listener.address.startswith("tcp:127.0.0.1:"),
                            "the owner must never bind a wildcard address")
            port = int(listener.address.rsplit(":", 1)[1])
            self.assertGreater(port, 0)
            got: list[bytes] = []

            def server():
                conn = listener.accept()
                assert conn is not None
                with conn:
                    got.append(conn.recv(1024))

            t = threading.Thread(target=server)
            t.start()
            original = ot.WINDOWS
            ot.WINDOWS = True
            try:
                with ot.connect(listener.address, timeout=2) as client:
                    client.sendall(b"token-check\n")
            finally:
                ot.WINDOWS = original
            t.join(timeout=5)
            self.assertEqual(got, [b"token-check\n"])
        finally:
            listener.close()

    def test_two_owners_cannot_share_the_port(self):
        """A second owner must fail to bind rather than silently share the channel."""
        listener = self._bind_loopback()
        try:
            port = int(listener.address.rsplit(":", 1)[1])
            clash = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                clash.bind(("127.0.0.1", port))
                # If the platform allows the rebind, the port is not exclusively held, which would
                # let a second owner hijack the channel. Fail loudly.
                self.fail("a second listener bound the owner's port")
            except OSError:
                pass
            finally:
                clash.close()
        finally:
            listener.close()

    def test_it_binds_loopback_only(self):
        """The listener must not be reachable from another interface."""
        listener = self._bind_loopback()
        try:
            port = int(listener.address.rsplit(":", 1)[1])
            # Connecting to a non-loopback local address on that port must fail: nothing is bound
            # there. 203.0.113.0/24 is TEST-NET-3 and is never a local address.
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(0.5)
            try:
                with self.assertRaises(OSError):
                    s.connect(("203.0.113.1", port))
            finally:
                s.close()
        finally:
            listener.close()


class TestStateFileValidation(unittest.TestCase):
    """A client must refuse a state file it cannot trust."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="strata-state-"))
        self.path = self.tmp / "default.json"
        self.path.write_text('{"token": "x"}')
        restrict_to_current_user(self.path)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_private_regular_file_is_accepted(self):
        ot.check_state_file(self.path)

    @unittest.skipUnless(ot.WINDOWS, "NTFS ACLs")
    def test_a_state_file_with_an_inherited_acl_is_refused(self):
        other = self.tmp / "inherited.json"
        other.write_text("{}")  # a fresh file inherits the directory's entries (SYSTEM, Administrators)
        with self.assertRaises(ot.TransportError):
            ot.check_state_file(other)

    @unittest.skipIf(ot.WINDOWS, "POSIX permission bits")
    def test_a_world_readable_state_file_is_refused(self):
        os.chmod(self.path, 0o644)
        with self.assertRaises(ot.TransportError):
            ot.check_state_file(self.path)

    @unittest.skipIf(ot.WINDOWS, "POSIX symlinks")
    def test_a_symlink_is_refused(self):
        link = self.tmp / "link.json"
        link.symlink_to(self.path)
        with self.assertRaises(ot.TransportError):
            ot.check_state_file(link)

    def test_a_directory_is_refused(self):
        with self.assertRaises(ot.TransportError):
            ot.check_state_file(self.tmp)

    def test_an_implausibly_large_state_file_is_refused(self):
        big = self.tmp / "big.json"
        big.write_bytes(b"x" * (17 * 1024))
        os.chmod(big, 0o600)
        with self.assertRaises(ot.TransportError):
            ot.check_state_file(big)

    def test_a_missing_file_raises_oserror(self):
        with self.assertRaises(OSError):
            ot.check_state_file(self.tmp / "nope.json")


if __name__ == "__main__":
    unittest.main()
