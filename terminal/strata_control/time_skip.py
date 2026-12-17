"""Real Time-skip: retain a good result, try a bounded improvement, check it, and decide honestly.

This replaces the supplied 28-second scripted flow. The contract it implements is the integration
specification's section 5:

    queued -> checkpointing -> generating -> checking -> decision -> completed
    with repeated generating/checking for bounded attempts, and the alternate terminal states
    cancelled, failed, interrupted, needs_user_review.

Design rules that are load-bearing, and the reason each one exists:

* **Nothing is fabricated.** A check that did not run is ``unknown``, never ``passed``. A run whose
  evidence is insufficient ends ``needs_user_review``; it never invents an objective score. There is
  no timer that decides anything: phases advance because work completed, not because time passed.
* **The last good version survives everything.** Checkpoints are content-addressed snapshots taken
  before any speculative work. Cancel, crash and failure leave the selected checkpoint intact.
* **Candidates are isolated.** Each attempt writes into its own directory; nothing is applied to the
  workspace until an explicit ``apply``, which refuses if the destination changed since it was
  captured. A user edit becomes a conflict, never a silent overwrite.
* **Only deterministic checks gate.** A model's opinion can advise, but it cannot assert objective
  correctness, so it is recorded as advice and never promotes a candidate on its own.
* **Applying is a separate, verified, reversible step.** It checks digests, writes a rollback copy,
  and restores on failure.

The module is deliberately stdlib-only: the terminal distribution's serving path and the App Host
both import it, and neither may depend on the agent runtime or a web framework.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Callable, Iterable, Sequence

from strata_control import atomic

SCHEMA_VERSION = 1

# --------------------------------------------------------------------------- phases and states

PHASES = ("queued", "checkpointing", "generating", "checking", "decision", "completed")
TERMINAL = ("completed", "cancelled", "failed", "interrupted", "needs_user_review")

#: Every phase that a run can be observed in, including terminal states.
STATES = PHASES + TERMINAL

#: Outcome vocabulary for one check. `unknown` is a real answer and must survive to the report.
CHECK_OUTCOMES = ("passed", "failed", "unknown", "error")

#: The most attempts after the baseline. The specification's default is at most two revisions.
DEFAULT_MAX_ATTEMPTS = 2


class TimeSkipError(RuntimeError):
    """A refusal the caller should surface verbatim."""


class UntrustedChecksError(TimeSkipError):
    """Raised when `.strata/checks.json` declares command checks that have not been approved."""

    def __init__(
        self,
        message: str,
        *,
        workspace: Path,
        path: Path,
        digest: str,
        commands: Sequence[tuple[str, Any]],
        modified: bool = False,
    ) -> None:
        super().__init__(message)
        self.workspace = Path(workspace)
        self.path = Path(path)
        self.digest = digest
        self.commands = list(commands)
        self.modified = modified


_SHELL_METACHARS = frozenset(";|&<>()`\n\r")
_SHA256_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _is_sha256_hex(value: str) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in _SHA256_HEX_CHARS for c in value)


def _format_command_preview(command: str | Sequence[str]) -> str:
    if isinstance(command, str):
        return command
    return shlex.join(str(arg) for arg in command)


def _tokenize_command(command: str | Sequence[str], check_id: str = "") -> list[str]:
    """Convert a check command into an explicit argv list for ``shell=False`` execution.

    Accepts either an explicit list/tuple of argument strings or a command string without shell
    metacharacters (pipelines, redirects, chaining, or command substitution).
    """
    prefix = f"check {check_id}: " if check_id else ""
    if isinstance(command, (list, tuple)):
        if not command:
            raise TimeSkipError(f"{prefix}command list must not be empty")
        argv: list[str] = []
        for idx, item in enumerate(command):
            if not isinstance(item, str):
                raise TimeSkipError(f"{prefix}command argument {idx} must be a string")
            if "\x00" in item:
                raise TimeSkipError(f"{prefix}command argument contains a NUL byte")
            argv.append(item)
        if not argv[0].strip():
            raise TimeSkipError(f"{prefix}command executable must not be empty")
        return argv

    if not isinstance(command, str):
        raise TimeSkipError(f"{prefix}command must be a string or list of strings")
    if "\x00" in command:
        raise TimeSkipError(f"{prefix}command contains a NUL byte")

    in_single = False
    in_double = False
    escaped = False
    n = len(command)
    for i, ch in enumerate(command):
        if escaped:
            escaped = False
            continue
        if in_single:
            if ch == "'":
                in_single = False
            continue
        if in_double:
            if ch == "\\":
                if os.name != "nt" or (i + 1 < n and command[i + 1] == '"'):
                    escaped = True
            elif ch == '"':
                in_double = False
            elif ch == "`":
                raise TimeSkipError(
                    f"{prefix}command contains disallowed shell command substitution '`'; "
                    "pass an argv list without shell syntax"
                )
            elif ch == "$" and i + 1 < n and command[i + 1] == "(":
                raise TimeSkipError(
                    f"{prefix}command contains disallowed shell command substitution '$('; "
                    "pass an argv list without shell syntax"
                )
            elif ch in ("\n", "\r"):
                raise TimeSkipError(f"{prefix}command must not contain newlines")
            continue

        if ch == "\\" and os.name != "nt":
            escaped = True
        elif ch == "'":
            in_single = True
        elif ch == '"':
            in_double = True
        elif ch in _SHELL_METACHARS:
            raise TimeSkipError(
                f"{prefix}command contains disallowed shell metacharacter {ch!r}; "
                "pass an argv list without shell operators"
            )
        elif ch == "$" and i + 1 < n and command[i + 1] == "(":
            raise TimeSkipError(
                f"{prefix}command contains disallowed shell command substitution '$('; "
                "pass an argv list without shell operators"
            )

    try:
        tokens = shlex.split(command, posix=(os.name != "nt"))
    except ValueError as e:
        raise TimeSkipError(f"{prefix}invalid command syntax: {e}") from e
    if os.name == "nt":
        unquoted: list[str] = []
        for tok in tokens:
            if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                unquoted.append(tok[1:-1])
            else:
                unquoted.append(tok)
        tokens = unquoted
    if not tokens or not tokens[0].strip():
        raise TimeSkipError(f"{prefix}command must not be empty")
    return tokens


def _validate_relative_file_spec(file_spec: str, check_id: str = "") -> None:
    """Reject absolute paths, Windows drive/UNC prefixes, and parent-directory traversal."""
    prefix = f"check {check_id}: " if check_id else ""
    if not isinstance(file_spec, str) or not file_spec.strip():
        raise TimeSkipError(f"{prefix}file path must be a non-empty relative path")
    if "\x00" in file_spec:
        raise TimeSkipError(f"{prefix}file path contains a NUL byte")
    if (
        Path(file_spec).is_absolute()
        or PurePosixPath(file_spec).is_absolute()
        or PureWindowsPath(file_spec).is_absolute()
        or bool(PureWindowsPath(file_spec).drive)
    ):
        raise TimeSkipError(f"{prefix}file path must be relative to the workspace: {file_spec!r}")
    normalized = file_spec.replace("\\", "/")
    if any(part == ".." for part in PurePosixPath(normalized).parts):
        raise TimeSkipError(f"{prefix}file path must not escape the workspace: {file_spec!r}")


def _is_symlink_or_junction(path: Path) -> bool:
    """True if ``path`` is a symbolic link or (on Windows/Python 3.12+) a directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    if callable(is_junction):
        try:
            return bool(is_junction())
        except OSError:
            return False
    return False


def _ensure_confined_destination_path(dest: Path, rel: Path | str, *, allow_root: bool = False) -> Path:
    """Validate that ``dest / rel`` traverses no symlinks and resolves inside ``dest``."""
    if _is_symlink_or_junction(dest):
        raise TimeSkipError(f"refusing to apply into symlinked destination: {dest}")
    rel_path = Path(rel)
    if rel_path == Path(".") or not rel_path.parts:
        if not allow_root:
            raise TimeSkipError("destination path must refer to a path inside the workspace")
        try:
            return dest.resolve()
        except (OSError, RuntimeError) as e:
            raise TimeSkipError(f"could not resolve destination workspace {dest}: {e}") from e

    rel_str = rel_path.as_posix()
    _validate_relative_file_spec(rel_str)

    current = dest
    for part in rel_path.parts:
        if part in ("", "."):
            continue
        current = current / part
        if _is_symlink_or_junction(current):
            raise TimeSkipError(
                f"refusing to apply across symlink in workspace: {current.relative_to(dest).as_posix()!r}"
            )

    try:
        base = dest.resolve()
        target = current.resolve()
    except (OSError, RuntimeError) as e:
        raise TimeSkipError(f"could not resolve destination path {rel_str!r}: {e}") from e
    if not target.is_relative_to(base):
        raise TimeSkipError(f"destination path resolves outside the workspace: {rel_str!r}")
    if not allow_root and target == base:
        raise TimeSkipError(f"destination path must stay inside the workspace: {rel_str!r}")
    return target


def _copy_file_confined(src: Path, dest: Path, rel: Path) -> None:
    """Copy regular file ``src`` to ``dest / rel`` without following symlinks at the destination."""
    if _is_symlink_or_junction(src) or not src.is_file():
        raise TimeSkipError(f"refusing to apply non-regular file from candidate: {rel.as_posix()!r}")
    target = _ensure_confined_destination_path(dest, rel)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(target, flags, 0o666)
    with os.fdopen(fd, "wb") as dst_fh, src.open("rb") as src_fh:
        shutil.copyfileobj(src_fh, dst_fh)
    if not _is_symlink_or_junction(target):
        shutil.copystat(src, target, follow_symlinks=False)


def _resolve_confined_file(workdir: Path, file_spec: str, check_id: str = "") -> Path:
    """Resolve ``workdir / file_spec`` and ensure it stays strictly inside ``workdir``."""
    _validate_relative_file_spec(file_spec, check_id)
    prefix = f"check {check_id}: " if check_id else ""
    try:
        base = workdir.resolve()
        target = (base / file_spec).resolve()
    except (OSError, RuntimeError) as e:
        raise TimeSkipError(f"{prefix}could not resolve file path {file_spec!r}: {e}") from e
    if not target.is_relative_to(base):
        raise TimeSkipError(f"{prefix}file path resolves outside the workspace: {file_spec!r}")
    if target == base:
        raise TimeSkipError(f"{prefix}file path must refer to a file inside the workspace: {file_spec!r}")
    return target


# --------------------------------------------------------------------------- checks

@dataclass(frozen=True)
class CheckSpec:
    """One declared check.

    ``kind`` is ``deterministic`` or ``advice``. Only deterministic checks can gate a decision,
    which is how a model critique is kept from asserting objective correctness.
    """

    id: str
    command: str | tuple[str, ...] | None = None
    #: A path whose existence and digest is the check (used when no command is declared).
    file: str | None = None
    #: Expected content digest of `file`, if the check is a content assertion.
    sha256: str | None = None
    kind: str = "deterministic"
    description: str = ""
    timeout_s: float = 300.0

    @staticmethod
    def from_dict(raw: dict[str, Any]) -> "CheckSpec":
        if not isinstance(raw, dict) or not raw.get("id"):
            raise TimeSkipError("each check needs an id")
        check_id = str(raw["id"])
        kind = raw.get("kind", "deterministic")
        if kind not in ("deterministic", "advice"):
            raise TimeSkipError(f"check {check_id}: kind must be 'deterministic' or 'advice'")
        raw_command = raw.get("command")
        raw_file = raw.get("file")
        if not raw_command and not raw_file:
            raise TimeSkipError(f"check {check_id}: needs a command or a file")
        command: str | tuple[str, ...] | None = None
        if raw_command is not None:
            argv = _tokenize_command(raw_command, check_id)
            command = tuple(argv) if isinstance(raw_command, (list, tuple)) else raw_command
        file_spec: str | None = None
        if raw_file is not None:
            _validate_relative_file_spec(raw_file, check_id)
            file_spec = raw_file
        return CheckSpec(
            id=check_id,
            command=command,
            file=file_spec,
            sha256=raw.get("sha256"),
            kind=kind,
            description=str(raw.get("description") or ""),
            timeout_s=float(raw.get("timeout_s") or 300.0),
        )


@dataclass
class CheckResult:
    id: str
    kind: str
    outcome: str
    detail: str = ""
    exit_code: int | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""
    sha256: str | None = None
    duration_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v not in ("", None) or k in ("id", "kind", "outcome")}


#: cmd.exe's own "command not found" exit code.
CMD_NOT_FOUND = 9009
#: Things cmd.exe runs itself, so there is no program to look up.
_CMD_BUILTINS = frozenset((
    "assoc call cd chdir cls copy date del dir echo endlocal erase exit for ftype goto if md mkdir mklink "
    "move path pause popd prompt pushd rd rem ren rename rmdir set setlocal shift start time title type "
    "ver verify vol").split())
_CMD_OPERATORS = set("&|<>^%")


def _shell_could_not_run(command: str, returncode: int, env: dict[str, str]) -> bool:
    """True when the shell reported that the program does not exist or cannot be executed.

    POSIX ``sh`` says so with 126/127. ``cmd.exe`` says 9009 from a batch context but often a plain 1
    from ``cmd /c`` (and the message is localised), so for exit 1 the first word is looked up on PATH
    instead of trusting the code. A real failure of an existing program stays ``failed``.
    """
    if os.name != "nt":
        return returncode in (126, 127)
    if returncode == CMD_NOT_FOUND:
        return True
    if returncode != 1:
        return False
    text = command.strip()
    if not text or _CMD_OPERATORS & set(text):
        return False  # a pipeline or redirect: the failing part is unknowable from here
    if text.startswith('"'):
        program = text[1:].split('"', 1)[0]
    else:
        program = text.split(None, 1)[0]
    if program.lower() in _CMD_BUILTINS:
        return False
    return shutil.which(program, path=env.get("PATH") or env.get("Path")) is None


def _run_shell(argv: Sequence[str], cwd: str, timeout: float, env: dict[str, str]) -> "subprocess.CompletedProcess[str]":
    """Run an explicit ``argv`` with ``shell=False`` and stop the process tree on timeout.

    On Windows a timed-out check's child tree is killed with ``taskkill /F /T`` so grandchildren
    do not hold the output pipes open.
    """
    cmd = list(argv)
    if os.name != "nt":
        return subprocess.run(cmd, shell=False, cwd=cwd, capture_output=True, text=True, errors="replace",
                              timeout=timeout, env=env)
    with subprocess.Popen(cmd, shell=False, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace", env=env) as process:
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
            process.communicate()
            raise
        return subprocess.CompletedProcess(cmd, process.returncode, out, err)


def run_check(spec: CheckSpec, workdir: Path, env: dict[str, str] | None = None) -> CheckResult:
    """Run one check and report what actually happened.

    A check that could not be run is ``unknown``; a check that ran and crashed is ``error``. Neither
    is ever reported as ``passed``.
    """
    started = time.time()
    if spec.command:
        argv = _tokenize_command(spec.command, spec.id)
        try:
            proc = _run_shell(argv, str(workdir), spec.timeout_s, {**os.environ, **(env or {})})
        except subprocess.TimeoutExpired:
            return CheckResult(spec.id, spec.kind, "unknown",
                               detail=f"timed out after {spec.timeout_s:.0f}s",
                               duration_ms=int((time.time() - started) * 1000))
        except OSError as e:
            return CheckResult(spec.id, spec.kind, "unknown",
                               detail=f"the check's command could not be run: {e}",
                               duration_ms=int((time.time() - started) * 1000))
        tail = lambda s: (s or "")[-2000:]  # noqa: E731 - a local shorthand
        outcome = "passed" if proc.returncode == 0 else "failed"
        return CheckResult(spec.id, spec.kind, outcome, exit_code=proc.returncode,
                           stdout_tail=tail(proc.stdout), stderr_tail=tail(proc.stderr),
                           duration_ms=int((time.time() - started) * 1000))

    # file assertion (strictly confined inside workdir)
    target = _resolve_confined_file(workdir, spec.file or "", spec.id)
    if not target.exists():
        return CheckResult(spec.id, spec.kind, "failed", detail=f"{spec.file} is missing")
    if target.is_dir():
        return CheckResult(spec.id, spec.kind, "failed", detail=f"{spec.file} is a directory, not a file")
    digest = sha256_file(target)
    if spec.sha256 and digest != spec.sha256:
        return CheckResult(spec.id, spec.kind, "failed",
                           detail=f"{spec.file} digest {digest[:12]} does not match the expected "
                                  f"{spec.sha256[:12]}", sha256=digest)
    return CheckResult(spec.id, spec.kind, "passed", sha256=digest,
                       duration_ms=int((time.time() - started) * 1000))


def summarise(results: Sequence[CheckResult]) -> dict[str, Any]:
    """Count outcomes without collapsing `unknown` into anything friendlier."""
    counts = {k: 0 for k in CHECK_OUTCOMES}
    for r in results:
        counts[r.outcome] = counts.get(r.outcome, 0) + 1
    return {"total": len(results), **counts}


# --------------------------------------------------------------------------- digests and snapshots

def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def inventory(root: Path, ignore: Iterable[str] = (".git", "__pycache__", ".strata")) -> list[dict[str, Any]]:
    """A sorted relative-path/digest inventory of a directory tree.

    Digests are what make a checkpoint an identity rather than a label. Directories that belong to
    tooling rather than to the user's work are skipped.
    """
    skip = set(ignore)
    out: list[dict[str, Any]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in skip)
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.is_symlink():
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            rel = p.relative_to(root).as_posix()
            out.append({"path": rel, "bytes": st.st_size, "sha256": sha256_file(p)})
    return out


def inventory_digest(items: Sequence[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for it in items:
        h.update(f"{it['path']}\0{it['bytes']}\0{it['sha256']}\n".encode())
    return h.hexdigest()


def copy_tree(src: Path, dst: Path, ignore: Iterable[str] = (".git", "__pycache__", ".strata")) -> None:
    skip = set(ignore)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in skip]
        rel = Path(dirpath).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for name in filenames:
            s = Path(dirpath) / name
            if s.is_symlink():
                continue
            shutil.copy2(s, dst / rel / name, follow_symlinks=False)


# --------------------------------------------------------------------------- the run

@dataclass
class Checkpoint:
    id: str
    label: str
    path: str
    digest: str
    inventory: list[dict[str, Any]] = field(default_factory=list)
    checks: list[dict[str, Any]] = field(default_factory=list)
    parent: str | None = None
    created_at: float = field(default_factory=time.time)


@dataclass
class Attempt:
    index: int
    prompt: str
    path: str
    checkpoint: str | None = None
    checks: list[dict[str, Any]] = field(default_factory=list)
    decision: str | None = None          # keep | reject | inconclusive
    reason: str = ""
    created_at: float = field(default_factory=time.time)


class TimeSkipRun:
    """One Time-skip run, durable on disk after every transition.

    The runner is injected so this module never has to know how an agent is driven: the App Host
    passes a callable that performs one bounded revision attempt. That keeps the ownership boundary
    (Harness owns the loop) while Strata Control owns the job and its evidence.
    """

    def __init__(self, root: Path, workspace: Path, prompt: str,
                 checks: Sequence[CheckSpec], max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                 run_id: str | None = None, clock: Callable[[], float] = time.time) -> None:
        self.id = run_id or uuid.uuid4().hex
        self.root = root / self.id
        self.workspace = Path(workspace)
        self.prompt = prompt
        self.checks = list(checks)
        self.max_attempts = max(0, int(max_attempts))
        self.clock = clock
        self.state = "queued"
        self.started_at = self.clock()
        self.finished_at: float | None = None
        self.checkpoints: list[Checkpoint] = []
        self.attempts: list[Attempt] = []
        self.selected_checkpoint: str | None = None
        self.events: list[dict[str, Any]] = []
        self.error: str | None = None
        self.decision: dict[str, Any] | None = None
        self._cancel_requested = False
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- persistence -----------------------------------------------------

    @property
    def state_file(self) -> Path:
        return self.root / "run.json"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "id": self.id,
            "workspace": str(self.workspace),
            "prompt": self.prompt,
            "state": self.state,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "max_attempts": self.max_attempts,
            "checks": [c.__dict__ for c in self.checks],
            "checkpoints": [c.__dict__ for c in self.checkpoints],
            "attempts": [a.__dict__ for a in self.attempts],
            "selected_checkpoint": self.selected_checkpoint,
            "events": self.events,
            "error": self.error,
            "decision": self.decision,
            "cancel_requested": self._cancel_requested,
        }

    def save(self) -> None:
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        atomic.replace(tmp, self.state_file)

    @staticmethod
    def load(root: Path, run_id: str) -> dict[str, Any]:
        p = Path(root) / run_id / "run.json"
        if not p.exists():
            raise TimeSkipError(f"no Time-skip run {run_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    # ---- cancellation ----------------------------------------------------

    def request_cancel(self) -> None:
        """Ask the run to stop at the next phase boundary.

        Cancellation is cooperative and never claims the work stopped before it did: the run reaches
        `cancelled` when the running phase observes the flag, and the last complete checkpoint stays
        selected throughout.
        """
        self._cancel_requested = True
        self.save()

    def _check_cancel(self) -> None:
        if self._cancel_requested:
            raise _Cancelled()

    # ---- events ----------------------------------------------------------

    def _enter(self, state: str, **extra: Any) -> None:
        if state not in STATES:
            raise TimeSkipError(f"unknown state {state!r}")
        self.state = state
        self.events.append({"seq": len(self.events), "at": self.clock(), "state": state, **extra})
        self.save()

    # ---- phases ----------------------------------------------------------

    def checkpoint(self, label: str, source: Path | None = None, parent: str | None = None) -> Checkpoint:
        """Snapshot a directory and record what it contained."""
        src = Path(source or (self.workspace if label == "baseline" else self.workspace))
        # `pending` holds speculative work; the workspace itself is only read here.
        cp_id = f"cp{len(self.checkpoints) + 1}-{label}"
        dest = self.root / "checkpoints" / cp_id
        copy_tree(src, dest)
        items = inventory(dest)
        cp = Checkpoint(id=cp_id, label=label, path=str(dest), digest=inventory_digest(items),
                        inventory=items, parent=parent)
        self.checkpoints.append(cp)
        self.save()
        return cp

    def run(self, revise: Callable[[Path, str, int], str | None]) -> dict[str, Any]:
        """Execute the whole state machine.

        `revise(candidate_dir, prompt, attempt_index)` performs one bounded revision attempt in an
        isolated directory and returns an optional note. It must not touch the workspace.
        """
        try:
            self._enter("checkpointing")
            # 1. Retain the current good version before any speculative work.
            baseline_dir = self.root / "baseline"
            copy_tree(self.workspace, baseline_dir)
            baseline = self.checkpoint("baseline", source=baseline_dir)
            self.selected_checkpoint = baseline.id
            self._check_cancel()

            # 2. Check the baseline, so a candidate has something real to be compared against.
            baseline.checks = [r.to_dict() for r in self._run_checks(baseline_dir)]
            self.save()
            self._check_cancel()

            # 3. Bounded attempts, each from the *selected* checkpoint, never from a rejected one.
            for index in range(1, self.max_attempts + 1):
                self._check_cancel()
                self._enter("generating", attempt=index)
                attempt_dir = self.root / "candidates" / f"attempt{index}"
                copy_tree(self._source_of(self.selected_checkpoint), attempt_dir)
                note = revise(attempt_dir, self.prompt, index)
                attempt = Attempt(index=index, prompt=self.prompt, path=str(attempt_dir),
                                  checkpoint=self.selected_checkpoint,
                                  checks=[])
                if note:
                    attempt.reason = note
                self.attempts.append(attempt)
                self.save()
                self._check_cancel()

                self._enter("checking", attempt=index)
                attempt.checks = [r.to_dict() for r in self._run_checks(attempt_dir)]
                self.save()
                self._check_cancel()

                self._enter("decision", attempt=index)
                verdict, reason = self._decide(self._checks_of(self.selected_checkpoint), attempt.checks)
                attempt.decision = verdict
                attempt.reason = reason
                if verdict == "keep":
                    kept = self.checkpoint(f"attempt{index}", source=attempt_dir,
                                           parent=self.selected_checkpoint)
                    kept.checks = attempt.checks
                    self.selected_checkpoint = kept.id
                self.save()

            self.decision = self._final_decision()
            self._enter("completed")
            self.finished_at = self.clock()
            self.save()
            return self.to_dict()

        except _Cancelled:
            self.finished_at = self.clock()
            self.state = "cancelled"
            self.events.append({"seq": len(self.events), "at": self.clock(), "state": "cancelled"})
            self.save()
            return self.to_dict()
        except Exception as e:  # noqa: BLE001 - a failed run is a recorded outcome, not a crash
            self.error = f"{type(e).__name__}: {e}"
            self.finished_at = self.clock()
            self.state = "failed"
            self.events.append({"seq": len(self.events), "at": self.clock(), "state": "failed",
                                "error": self.error})
            self.save()
            return self.to_dict()

    # ---- helpers ---------------------------------------------------------

    def _source_of(self, checkpoint_id: str | None) -> Path:
        if checkpoint_id is None:
            raise TimeSkipError("no checkpoint is selected")
        for cp in self.checkpoints:
            if cp.id == checkpoint_id:
                return Path(cp.path)
        raise TimeSkipError(f"checkpoint {checkpoint_id} is not in this run")

    def _checks_of(self, checkpoint_id: str | None) -> dict[str, dict[str, Any]]:
        """The checks recorded on a checkpoint, keyed by id.

        The gate compares a candidate against the version it was derived from, so a regression is
        measured against the retained evidence rather than against an ideal.
        """
        for cp in self.checkpoints:
            if cp.id == checkpoint_id:
                return {c["id"]: c for c in cp.checks}
        return {}

    def _run_checks(self, workdir: Path) -> list[CheckResult]:
        return [run_check(spec, workdir) for spec in self.checks]

    def _decide(self, previous: dict[str, dict[str, Any]],
                candidate: Sequence[dict[str, Any]]) -> tuple[str, str]:
        """Non-regression gate over deterministic checks only.

        The rule is the integration specification's: **every previously passing check must still
        pass**, there must be no hard errors, and there must be evidence of an intended improvement.
        Advice checks are recorded but never gate, because a model's opinion cannot assert objective
        correctness.

        Outcomes:
          * a previously passing deterministic check now fails -> ``reject``
          * a deterministic check could not be evaluated       -> ``inconclusive``
          * deterministic checks pass but nothing improved      -> ``inconclusive``
          * deterministic checks pass and something improved    -> ``keep``
        """
        det = [c for c in candidate if c.get("kind") == "deterministic"]
        if not det:
            return "inconclusive", "no deterministic checks were declared, so nothing can justify a change"

        regressed = [c["id"] for c in det
                     if c["outcome"] == "failed" and previous.get(c["id"], {}).get("outcome") == "passed"]
        if regressed:
            return "reject", f"previously passing check(s) now fail: {', '.join(regressed)}"

        hard_failed = [c["id"] for c in det if c["outcome"] == "failed"]
        if hard_failed:
            return "reject", f"deterministic check(s) failed: {', '.join(hard_failed)}"

        unevaluated = [c["id"] for c in det if c["outcome"] in ("unknown", "error")]
        if unevaluated:
            return "inconclusive", f"check(s) could not be evaluated: {', '.join(unevaluated)}"

        improved = [c["id"] for c in det
                    if c["outcome"] == "passed" and previous.get(c["id"], {}).get("outcome") != "passed"]
        if not improved:
            return "inconclusive", ("every deterministic check already passed and none changed, so "
                                    "the evidence does not show an intended improvement")
        return "keep", f"every deterministic check passed; newly passing: {', '.join(improved)}"

    def _final_decision(self) -> dict[str, Any]:
        """Compare the selected checkpoint with the baseline and say what is actually known."""
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        kept = next((c for c in self.checkpoints if c.id == self.selected_checkpoint), None)
        base_checks = {c["id"]: c["outcome"] for c in (baseline.checks if baseline else [])}
        kept_checks = {c["id"]: c["outcome"] for c in (kept.checks if kept else [])}
        regressions = sorted(k for k, v in base_checks.items()
                             if v == "passed" and kept_checks.get(k) == "failed")
        improvements = sorted(k for k, v in kept_checks.items()
                              if v == "passed" and base_checks.get(k) != "passed")
        if not self.attempts:
            outcome = "inconclusive"
            why = "no revision was attempted"
        elif any(a.decision == "reject" for a in self.attempts) and not improvements:
            outcome = "inconclusive"
            why = "every candidate was rejected; the retained version is the baseline"
        elif improvements and not regressions:
            outcome = "accepted"
            why = f"improved: {', '.join(improvements)}"
        elif improvements and regressions:
            outcome = "conflict"
            why = f"improved {', '.join(improvements)} but regressed {', '.join(regressions)}"
        else:
            outcome = "inconclusive"
            why = "no check changed outcome; the evidence does not justify a change"
        return {
            "outcome": outcome,
            "reason": why,
            "retained": self.selected_checkpoint,
            "baseline": baseline.id if baseline else None,
            "improvements": improvements,
            "regressions": regressions,
            "attempts": [{"index": a.index, "decision": a.decision, "reason": a.reason} for a in self.attempts],
            "checks": {"baseline": base_checks, "retained": kept_checks},
            "needs_user_review": outcome in ("inconclusive", "conflict"),
        }

    # ---- applying --------------------------------------------------------

    def apply(self, destination: Path | None = None, dry_run: bool = False,
              attempt: int | None = None) -> dict[str, Any]:
        """Apply the retained checkpoint to the workspace, transactionally.

        ``attempt`` names a revision attempt the *person* chose after looking at it (a run whose checks
        could not decide leaves the baseline retained, and the person is asked). The same safety
        applies: a changed destination is a conflict, and a failure rolls back.

        Refuses when the destination no longer matches what was captured, which is how a concurrent
        user edit becomes a conflict instead of being overwritten. On any failure the previous
        content is restored from the rollback copy.
        """
        dest = Path(destination or self.workspace)
        if _is_symlink_or_junction(dest):
            raise TimeSkipError(f"refusing to apply into symlinked destination: {dest}")
        if attempt is None:
            kept = self._source_of(self.selected_checkpoint)
        else:
            chosen = next((a for a in self.attempts if a.index == attempt), None)
            if chosen is None or not Path(chosen.path).is_dir():
                raise TimeSkipError(f"this run has no revision attempt {attempt} to apply")
            kept = Path(chosen.path)
        if _is_symlink_or_junction(kept):
            raise TimeSkipError(f"refusing to apply from symlinked source: {kept}")
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        if baseline is None:
            raise TimeSkipError("this run has no baseline to compare the destination against")

        # The destination must still be what the baseline captured.
        current = inventory(dest)
        if inventory_digest(current) != baseline.digest:
            changed = _first_difference(baseline.inventory, current)
            return {"applied": False, "conflict": True,
                    "reason": "the destination changed since the run started; refusing to overwrite it",
                    "changed_path": changed}

        kept_inv = inventory(kept)
        applied = [it["path"] for it in kept_inv if not _same_in(baseline.inventory, it)]
        removed = [it["path"] for it in baseline.inventory if not _exists_in(kept_inv, it["path"])]

        # Validate all candidate entries and touched destination paths before mutating anything.
        try:
            kept_root = kept.resolve()
        except (OSError, RuntimeError) as e:
            raise TimeSkipError(f"could not resolve candidate source {kept}: {e}") from e
        dirs_to_create: list[Path] = []
        files_to_copy: list[tuple[Path, Path]] = []
        for rel in removed:
            _ensure_confined_destination_path(dest, rel)
        for dirpath, dirnames, filenames in os.walk(kept):
            cur_dir = Path(dirpath)
            rel_dir = cur_dir.relative_to(kept)
            if rel_dir != Path("."):
                _ensure_confined_destination_path(dest, rel_dir)
                dirs_to_create.append(rel_dir)
            for dname in sorted(dirnames):
                src_dir = cur_dir / dname
                if _is_symlink_or_junction(src_dir):
                    rel_bad = src_dir.relative_to(kept).as_posix()
                    raise TimeSkipError(f"refusing to apply symlinked directory from candidate: {rel_bad!r}")
            for name in sorted(filenames):
                src_file = cur_dir / name
                rel_file = rel_dir / name if rel_dir != Path(".") else Path(name)
                if _is_symlink_or_junction(src_file):
                    raise TimeSkipError(f"refusing to apply symlink from candidate: {rel_file.as_posix()!r}")
                try:
                    resolved_src = src_file.resolve()
                except (OSError, RuntimeError) as e:
                    raise TimeSkipError(f"could not resolve candidate file {rel_file.as_posix()!r}: {e}") from e
                if not resolved_src.is_relative_to(kept_root):
                    raise TimeSkipError(f"candidate file resolves outside source tree: {rel_file.as_posix()!r}")
                _ensure_confined_destination_path(dest, rel_file)
                files_to_copy.append((src_file, rel_file))

        if dry_run:
            return {"applied": False, "dry_run": True, "would_write": applied, "would_remove": removed}

        rollback = self.root / "rollback"
        copy_tree(dest, rollback)
        try:
            for rel in removed:
                target = _ensure_confined_destination_path(dest, rel)
                if target.exists() and not _is_symlink_or_junction(target):
                    target.unlink()
            for rel_dir in dirs_to_create:
                target_dir = _ensure_confined_destination_path(dest, rel_dir)
                target_dir.mkdir(parents=True, exist_ok=True)
            for src_file, rel_file in files_to_copy:
                _copy_file_confined(src_file, dest, rel_file)
        except Exception as e:  # noqa: BLE001 - restore and report, never leave a half-applied tree
            copy_tree(rollback, dest)
            return {"applied": False, "rolled_back": True,
                    "reason": f"apply failed and was rolled back: {type(e).__name__}: {e}"}
        return {"applied": True, "wrote": applied, "removed": removed,
                "rollback": str(rollback),
                "checkpoint": self.selected_checkpoint if attempt is None else f"attempt{attempt}"}

    def restore_original(self, destination: Path | None = None) -> dict[str, Any]:
        """Put the baseline back, whatever else has happened."""
        dest = Path(destination or self.workspace)
        baseline = next((c for c in self.checkpoints if c.label == "baseline"), None)
        if baseline is None:
            raise TimeSkipError("this run has no baseline to restore")
        copy_tree(Path(baseline.path), dest)
        self.selected_checkpoint = baseline.id
        self.decision = self._final_decision() if self.decision else None
        self.save()
        return {"restored": True, "checkpoint": baseline.id}


class _Cancelled(Exception):
    pass


# --------------------------------------------------------------------------- helpers

def _exists_in(items: Sequence[dict[str, Any]], path: str) -> bool:
    return any(i["path"] == path for i in items)


def _same_in(items: Sequence[dict[str, Any]], other: dict[str, Any]) -> bool:
    for i in items:
        if i["path"] == other["path"]:
            return i["sha256"] == other["sha256"] and i["bytes"] == other["bytes"]
    return False


def _first_difference(before: Sequence[dict[str, Any]], after: Sequence[dict[str, Any]]) -> str | None:
    b = {i["path"]: i["sha256"] for i in before}
    a = {i["path"]: i["sha256"] for i in after}
    for path in sorted(set(b) | set(a)):
        if b.get(path) != a.get(path):
            return path
    return None


# --------------------------------------------------------------------------- job store

def _canonical_workspace_key(workspace: Path) -> str:
    return os.path.normcase(str(Path(workspace).resolve()))


class TimeSkipStore:
    """The runs on disk, so the UI and the CLI read the same durable truth."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def trust_file(self) -> Path:
        return self.root / "trusted_checks.json"

    def _load_trust_registry(self) -> dict[str, dict[str, Any]]:
        if not self.trust_file.is_file():
            return {}
        try:
            data = json.loads(self.trust_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        workspaces = data.get("workspaces") if isinstance(data, dict) else None
        return dict(workspaces) if isinstance(workspaces, dict) else {}

    def _record_trust(self, workspace: Path, digest: str) -> None:
        workspaces = self._load_trust_registry()
        workspaces[_canonical_workspace_key(workspace)] = {
            "sha256": digest.lower(),
            "approved_at": time.time(),
        }
        payload = {"schema_version": SCHEMA_VERSION, "workspaces": workspaces}
        tmp = self.trust_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        atomic.replace(tmp, self.trust_file)

    def checks_digest(self, workspace: Path) -> str | None:
        path = Path(workspace) / ".strata" / "checks.json"
        if not path.exists():
            return None
        return sha256_file(path)

    def is_checks_trusted(self, workspace: Path, digest: str | None = None) -> bool:
        expected = digest or self.checks_digest(workspace)
        if not expected:
            return False
        entry = self._load_trust_registry().get(_canonical_workspace_key(workspace))
        if not isinstance(entry, dict):
            return False
        saved = entry.get("sha256")
        return isinstance(saved, str) and hmac.compare_digest(saved.lower(), expected.lower())

    def trust_checks(self, workspace: Path, digest: str | None = None) -> str:
        """Explicitly approve the current `.strata/checks.json` digest for a workspace."""
        actual = self.checks_digest(workspace)
        if actual is None:
            raise TimeSkipError(f"no .strata/checks.json found in {workspace}")
        if digest is not None:
            if not _is_sha256_hex(digest.strip()):
                raise TimeSkipError("approved digest must be a 64-character SHA-256 hex string")
            if not hmac.compare_digest(digest.strip().lower(), actual.lower()):
                raise TimeSkipError(
                    f".strata/checks.json digest {actual} does not match expected {digest.strip().lower()}"
                )
        self._record_trust(workspace, actual)
        return actual

    def list(self) -> list[dict[str, Any]]:
        out = []
        for d in sorted(self.root.iterdir()):
            if not d.is_dir():
                continue
            f = d / "run.json"
            if f.is_file():
                try:
                    data = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                out.append({k: data.get(k) for k in
                            ("id", "state", "workspace", "prompt", "started_at", "finished_at", "decision")})
        return out

    def get(self, run_id: str) -> dict[str, Any]:
        return TimeSkipRun.load(self.root, run_id)

    def load_checks(
        self,
        workspace: Path,
        *,
        trusted: bool = False,
        approved_digest: str | None = None,
        persist_trust: bool = False,
    ) -> list[CheckSpec]:
        """Read the declared checks for a workspace.

        `.strata/checks.json` holds ``{"checks": [...]}``. Absent file means no checks, which makes
        every run inconclusive by construction rather than accidentally successful.

        Command checks are refused unless the workspace and `.strata/checks.json` SHA-256 digest
        have been explicitly approved in Strata's user-owned state directory, or opted in via
        ``trusted=True`` or a matching ``approved_digest``.
        """
        ws = Path(workspace)
        path = ws / ".strata" / "checks.json"
        if not path.exists():
            return []
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        raw = json.loads(raw_bytes.decode("utf-8"))
        items = raw.get("checks") if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise TimeSkipError(f"{path}: expected a list of checks")

        command_items: list[tuple[str, Any]] = []
        for idx, item in enumerate(items):
            if isinstance(item, dict) and item.get("command") is not None:
                cid = str(item.get("id") or f"#{idx + 1}")
                command_items.append((cid, item.get("command")))

        if command_items:
            approved = False
            digest_mismatch = False
            if approved_digest is not None:
                cand = approved_digest.strip()
                if not _is_sha256_hex(cand):
                    raise TimeSkipError("approved checks digest must be a 64-character SHA-256 hex string")
                if hmac.compare_digest(cand.lower(), digest):
                    approved = True
                else:
                    digest_mismatch = True
            elif trusted or self.is_checks_trusted(ws, digest):
                approved = True

            if not approved:
                prior = self._load_trust_registry().get(_canonical_workspace_key(ws))
                modified = bool(isinstance(prior, dict) and prior.get("sha256") and prior.get("sha256") != digest)
                listing = "; ".join(
                    f"{cid}: {_format_command_preview(cmd)}" for cid, cmd in command_items
                )
                if digest_mismatch:
                    reason = (
                        f"refusing to run command checks from {path}: manifest SHA-256 {digest} "
                        f"does not match approved digest {approved_digest.strip().lower()}"
                    )
                elif modified:
                    reason = (
                        f"refusing to run command checks from {path}: manifest was modified since "
                        f"last approval (SHA-256 {digest})"
                    )
                else:
                    reason = (
                        f"refusing to run unapproved command checks from {path} "
                        f"(SHA-256 {digest})"
                    )
                raise UntrustedChecksError(
                    f"{reason}. Unapproved command check(s): {listing}. "
                    f"Re-run with --trust-checks or --trust-checks-digest {digest} after reviewing them.",
                    workspace=ws,
                    path=path,
                    digest=digest,
                    commands=command_items,
                    modified=modified,
                )

        specs = [CheckSpec.from_dict(i) for i in items]
        if command_items and persist_trust and (trusted or approved_digest is not None):
            self._record_trust(ws, digest)
        return specs
