"""Owner transport: the private channel between a Strata Control owner and its clients.

There is exactly one owner per installation. Clients attach to it over a channel that must be
reachable only by the same user, and the design differs per platform for a concrete reason:

**POSIX (macOS, Linux)** uses an ``AF_UNIX`` stream socket inside the owner's private runtime
directory (mode ``0700``), with the socket itself at ``0600``. Access control is the filesystem's:
another user cannot open the path. This is the implementation the terminal layer already used and it
is preserved unchanged here.

**Windows** cannot create a named pipe from the Python standard library — there is no
``socket.AF_UNIX`` that carries a security descriptor, and ``CreateNamedPipe`` is not exposed. The
transport is therefore a **loopback TCP listener owned by the owner process**, protected by three
things rather than by a pipe ACL:

1. it binds ``127.0.0.1`` only, never ``0.0.0.0``, and it never enables a wildcard or IPv6-any
   listener that would also accept remote traffic;
2. every request carries the owner's 256-bit control token, compared in constant time, which the
   client reads from a state file in the owner's private directory (``0700``, owner-only);
3. a connection that fails the token check is dropped immediately and counts toward a small
   per-owner failure budget, so the port cannot be used as a token oracle.

A local TCP port is reachable by other users on the same machine *if* they can guess it and *if*
they have the token. That is a weaker guarantee than a pipe ACL, and it is recorded as such: on
Windows the security of the owner channel rests on the token, exactly as it does for a Jupyter
server or any other loopback-authenticated service. A native ``CreateNamedPipe`` implementation with
``SDDL`` restricting the pipe to the owner is a scoped improvement, not a prerequisite, and
``history/docs/work/IMPLEMENTATION_STATUS.md`` tracks it as the honest difference between the platforms.

This module is deliberately small: it provides the two operations the runtime needs (listen,
connect), plus the addressing helpers. It owns no policy, no identity and no lifecycle.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import socket
import stat
import sys
import tempfile
import threading
from pathlib import Path

#: The largest single message either side will read. Both the state file and the socket protocol
#: assume it, so it lives here with the transport rather than with either caller.
MAX_MESSAGE = 64 * 1024

WINDOWS = sys.platform == "win32"

_SUN_PATH_LIMIT = 90
_FALLBACK_TMP_ROOT = Path("/tmp")
_UMASK_LOCK = threading.Lock()


class TransportError(OSError):
    """The channel could not be established, with the reason the caller should report."""


def _socket_digest(runtime_dir: Path, name: str) -> str:
    return hashlib.sha256(f"{runtime_dir}\0{name}".encode()).hexdigest()[:16]


def _is_verified_private_dir(path: Path, *, require_0700: bool = False) -> bool:
    """Return True iff ``path`` is a real directory owned by this user with no group/world bits."""
    try:
        st = path.lstat()
    except OSError:
        return False
    if path.is_symlink() or stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        return False
    if require_0700 and mode != 0o700:
        return False
    return (mode & 0o700) == 0o700


def _verify_private_parent_dir(parent: Path) -> None:
    """Raise TransportError unless ``parent`` is an owner-only 0700 directory owned by this user."""
    try:
        st = parent.lstat()
    except OSError as exc:
        raise TransportError(f"socket parent directory is unavailable: {parent}") from exc
    if parent.is_symlink() or stat.S_ISLNK(st.st_mode):
        raise TransportError(f"socket parent directory must not be a symlink: {parent}")
    if not stat.S_ISDIR(st.st_mode):
        raise TransportError(f"socket parent is not a directory: {parent}")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise TransportError(f"socket parent directory is owned by another user: {parent}")
    mode = stat.S_IMODE(st.st_mode)
    if (mode & 0o077) != 0 or (mode & 0o700) != 0o700:
        raise TransportError(f"socket parent directory must be owner-only (0700): {parent} ({oct(mode)})")


def _fallback_socket_dir() -> tuple[Path, bool]:
    """Return ``(directory, is_xdg)`` for a verified owner-only fallback socket directory."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    if xdg:
        xdg_dir = Path(xdg)
        if xdg_dir.is_absolute() and _is_verified_private_dir(xdg_dir, require_0700=True):
            return xdg_dir, True

    uid = os.getuid()
    tmp_root = _FALLBACK_TMP_ROOT
    fallback_dir = tmp_root / f"strata-{uid}"
    try:
        os.mkdir(fallback_dir, 0o700)
    except (FileExistsError, OSError):
        pass
    if _is_verified_private_dir(fallback_dir):
        return fallback_dir, False

    private_dir = Path(tempfile.mkdtemp(prefix=f"strata-{uid}-", dir=str(tmp_root)))
    if not _is_verified_private_dir(private_dir):
        raise TransportError(f"fallback socket directory is not owner-only: {private_dir}")
    return private_dir, False


def address_for(runtime_dir: Path, name: str) -> str:
    """The address a client connects to, stored in the owner's state file.

    On POSIX this is the socket path. The digest keeps it inside the ``AF_UNIX`` length limit
    (``sun_path`` is about 104 bytes on macOS and 108 on Linux), which a long home directory would
    otherwise exceed; when even the private-directory form is too long the address falls back to an
    owner-only ``0700`` directory (preferring ``XDG_RUNTIME_DIR``, then ``/tmp/strata-<uid>``, and
    finally a private ``mkdtemp`` directory if that name is squatted).
    """
    if WINDOWS:
        # The port is chosen by the listener and written into the state file; the address here is
        # only a placeholder that the caller always overwrites with the real one.
        return f"tcp:127.0.0.1:0"
    digest = _socket_digest(runtime_dir, name)
    candidate = runtime_dir / f"{digest}.sock"
    if len(str(candidate).encode()) <= _SUN_PATH_LIMIT:
        return str(candidate)

    fallback_dir, is_xdg = _fallback_socket_dir()
    filename = f"strata-{digest}.sock" if is_xdg else f"{digest}.sock"
    fallback_candidate = fallback_dir / filename
    if is_xdg and len(str(fallback_candidate).encode()) > _SUN_PATH_LIMIT:
        # XDG_RUNTIME_DIR was too long for sun_path; fall back to /tmp/strata-<uid> or mkdtemp.
        uid = os.getuid()
        tmp_root = _FALLBACK_TMP_ROOT
        user_dir = tmp_root / f"strata-{uid}"
        try:
            os.mkdir(user_dir, 0o700)
        except (FileExistsError, OSError):
            pass
        if _is_verified_private_dir(user_dir):
            fallback_candidate = user_dir / f"{digest}.sock"
        else:
            private_dir = Path(tempfile.mkdtemp(prefix=f"strata-{uid}-", dir=str(tmp_root)))
            if not _is_verified_private_dir(private_dir):
                raise TransportError(f"fallback socket directory is not owner-only: {private_dir}")
            fallback_candidate = private_dir / f"{digest}.sock"

    if len(str(fallback_candidate).encode()) > _SUN_PATH_LIMIT:
        raise TransportError(f"fallback socket path exceeds sun_path limit: {fallback_candidate}")
    return str(fallback_candidate)


def is_valid_socket_address(runtime_dir: Path, name: str, address: object) -> bool:
    """Validate a socket address read from the runtime state file without creating directories."""
    if not isinstance(address, str) or not address:
        return False
    if WINDOWS:
        return bool(re.fullmatch(r"tcp:127\.0\.0\.1:[1-9][0-9]{0,4}", address))
    digest = _socket_digest(runtime_dir, name)
    primary = runtime_dir / f"{digest}.sock"
    if len(str(primary).encode()) <= _SUN_PATH_LIMIT:
        return address == str(primary)
    if len(address.encode()) > _SUN_PATH_LIMIT:
        return False
    sock_path = Path(address)
    if not sock_path.is_absolute():
        return False
    if sock_path.name not in (f"{digest}.sock", f"strata-{digest}.sock"):
        return False
    if not _is_verified_private_dir(sock_path.parent):
        return False
    try:
        st = sock_path.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if sock_path.is_symlink() or stat.S_ISLNK(st.st_mode) or not stat.S_ISSOCK(st.st_mode):
        return False
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return False
    return (stat.S_IMODE(st.st_mode) & 0o077) == 0


class Listener:
    """An accepting endpoint for the owner's private channel.

    Use as a context manager. ``accept()`` returns a connected socket, or ``None`` on timeout so the
    owner can service its other work between polls.
    """

    def __init__(self, address: str, *, timeout: float = 1.0) -> None:
        self.requested = address
        self.address = address
        self._sock: socket.socket | None = None
        self._timeout = timeout
        self._bound = False

    def bind(self) -> str:
        if WINDOWS:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            # Loopback only, and no SO_REUSEADDR: a second owner must fail to bind rather than
            # silently share the port with the first.
            sock.bind(("127.0.0.1", 0))
            self.address = f"tcp:127.0.0.1:{sock.getsockname()[1]}"
        else:
            path = Path(self.requested)
            _verify_private_parent_dir(path.parent)
            if path.is_symlink():
                raise TransportError(f"refusing to bind over symlink: {path}")
            try:
                existing = path.lstat()
            except FileNotFoundError:
                existing = None
            if existing is not None:
                if stat.S_ISLNK(existing.st_mode):
                    raise TransportError(f"refusing to bind over symlink: {path}")
                if not stat.S_ISSOCK(existing.st_mode):
                    raise TransportError(f"refusing to bind over non-socket path: {path}")
                if hasattr(os, "getuid") and existing.st_uid != os.getuid():
                    raise TransportError(f"refusing to remove socket owned by another user: {path}")
                # A leftover socket from a crashed owner. Only unlink when nothing is listening,
                # which is exactly what the caller's stale check established before calling bind.
                path.unlink()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                with _UMASK_LOCK:
                    old_umask = os.umask(0o077)
                    try:
                        sock.bind(str(path))
                    finally:
                        os.umask(old_umask)
                os.chmod(path, 0o600)
            except BaseException:
                sock.close()
                raise
        sock.listen(5)
        sock.settimeout(self._timeout)
        self._sock = sock
        self._bound = True
        return self.address

    def accept(self) -> socket.socket | None:
        if self._sock is None:
            raise TransportError("the listener is not bound")
        try:
            conn, _ = self._sock.accept()
        except socket.timeout:
            return None
        except OSError as e:
            if e.errno in (errno.EINTR, errno.EAGAIN):
                return None
            raise
        return conn

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
        if not WINDOWS and self._bound:
            # Remove the path so a later owner can bind it; ignore a racing removal.
            try:
                Path(self.requested).unlink()
            except OSError:
                pass
        self._bound = False

    def __enter__(self) -> "Listener":
        self.bind()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def connect(address: str, *, timeout: float = 5.0) -> socket.socket:
    """Connect to an owner's private channel."""
    sock = socket.socket(socket.AF_INET if WINDOWS else socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        if WINDOWS:
            _, host, port = address.split(":", 2)
            sock.connect((host, int(port)))
        else:
            sock.connect(address)
    except OSError:
        sock.close()
        raise
    return sock


def check_state_file(path: Path) -> None:
    """Validate that a state file is one this user may trust.

    Refuses anything that is not a regular file, is not owned by this user, or is group/world
    accessible. This is what stops another account from pointing a client at its own listener.
    """
    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise TransportError("the runtime state file is a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise TransportError("the runtime state file is not a regular file")
    if st.st_size > 16 * 1024:
        raise TransportError("the runtime state file is implausibly large")
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        raise TransportError("the runtime state file is owned by another user")
    if WINDOWS:
        # NTFS has no mode bits: the promise is a protected ACL naming this user only.
        from strata_control.private_files import is_private
        if not is_private(path):
            raise TransportError("the runtime state file is readable by other users")
    elif st.st_mode & 0o077:
        raise TransportError("the runtime state file is readable by other users")
