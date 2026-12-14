"""Strata8GB fork setup orchestration overlay: local `q4_lite` and `qwen36` engine builds, fallback guards, and `--update` checks.

All Strata8GB-specific setup orchestration lives in this module (alongside `fork_profile.py`) so upstream rebases from
`Niko1221/Strata` only touch minimal one-line dispatch hooks in `terminal/setup.py`.

Every helper takes the `setup` module object (`s`) and resolves `setup` globals and helpers through it, preserving
`setup.CONTROL` behavior (`app-gate`) and all `setup.*` monkeypatch points used by unit tests.

Nothing in this module imports outside the Python standard library at load time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


class _GlobalsProxy:
    """Live attribute view over a module's `globals()` dict (works even when loaded via `exec_module` outside `sys.modules`)."""
    __slots__ = ("_ns",)

    def __init__(self, ns: dict[str, Any]) -> None:
        self._ns = ns

    def __getattr__(self, name: str) -> Any:
        try:
            return self._ns[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def proxy(ns: dict[str, Any]) -> _GlobalsProxy:
    """Return a live attribute proxy for `setup.py`'s module globals."""
    return _GlobalsProxy(ns)


def fork_q4_lite_dir(s: Any) -> Path:
    """Strata8GB: the folder of the locally compiled q4_lite engine (build_shape_engine's engine-q4_lite)."""
    return s.home() / s.fork_profile.ENGINE_DIR_NAME


def fork_q4_lite_fresh(s: Any, hip: bool) -> Path | None:
    """Strata8GB: the locally compiled q4_lite engine when it is there, for this backend, and built from this source (its BUILD.json carries this
    source's hash and the binary is this source's version): nothing to compile.  None otherwise (also for a build stamped "local" by an older overlay)."""
    from strata_control import shape_engine
    eng = s.fork_q4_lite_dir()
    exe = eng / shape_engine.exe_name(s.fork_profile.Q4_LITE_SHAPE)
    try:
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    want = "hip" if hip else ("metal" if sys.platform == "darwin" else "cuda")
    if not exe.is_file() or not isinstance(meta, dict) or meta.get("shape") != s.fork_profile.Q4_LITE_SHAPE or meta.get("backend") != want:
        return None
    if meta.get("src") != s.source_hash(s.ENGINE_SOURCES) or s.stale_binary(exe):
        return None
    return eng


def fork_q4_lite_missing_tools(s: Any, gpu: dict, toolkit=None) -> list:
    """Strata8GB: what an automatic CUDA compile of q4_lite lacks on this PC ([] = it can compile without installing anything).
    Every card the compile gets code for counts (local_build_archs: the same list shape_engine_cuda_defs builds), and so does
    the toolkit those cards need: an RTX 50 card in the PC needs CUDA 13, a Pascal card needs the CUDA 12 build.  Anything
    missing makes the automatic path fall back to the signed engine; it never installs the tools itself."""
    archs = [int(x) for x in ((gpu or {}).get("archs") or [(gpu or {}).get("arch") or 0])]
    archs = s.local_build_archs(archs, s.gpus())
    old = int(toolkit or (gpu or {}).get("toolkit") or (12 if min(archs) < s.CUDA13_MIN_ARCH else 13)) == 12
    nvcc, cuda_v = s.find_nvcc(below=(13, 0)) if old else s.find_nvcc()

    def has_cxx() -> bool:
        if s.WIN:
            return nvcc is not None and s.find_vcvars(cuda_v) is not None
        return s.shutil.which("g++") is not None
    return s.fork_profile.missing_cuda_build_prereqs(
        which=s.shutil.which,
        find_nvcc=lambda: (nvcc, cuda_v),
        has_cxx=has_cxx,
        archs=archs,
        old_toolkit=old,
    )


def fork_q4_lite_planned(s: Any, a: Any, gpu: Any, hip: bool, build: Any) -> bool:
    """Strata8GB, before step 4 (the context menu): will this run start the locally compiled q4_lite engine?  The same rule as fork_q4_lite_engine."""
    mode = s.fork_profile.local_build_mode(a, gpu, build=build, gguf_builds=s.qwen4_family.GGUF_BUILDS, hip=hip, control=s.CONTROL)
    if mode == "auto":
        return s.fork_q4_lite_fresh(hip) is not None or not s.fork_q4_lite_missing_tools(gpu, getattr(a, "cuda", None))
    return mode == "explicit"


def fork_q4_lite_running(s: Any) -> bool:
    """Strata8GB: does this run's config start the locally compiled q4_lite engine (the only engine the 8 GB settings are written for)?"""
    exe = s.SHAPE_ENGINE.get("local_exe")
    return s.SHAPE_ENGINE.get("shape") == s.fork_profile.Q4_LITE_SHAPE and bool(exe) and Path(str(exe)).parent == s.fork_q4_lite_dir()


def fork_q4_lite_context(s: Any, ctx: int, asked: int | None) -> int:
    """Strata8GB: the context to write when the automatic local compile failed and the signed engine is used.  The 256K default
    (fork_profile.default_context) belongs to the q4_lite engine; a signed-engine run keeps setup's usual 128K unless the person
    asked for a context (`--context`, `asked`), which always stays."""
    try:
        wanted = int(ctx)
    except (TypeError, ValueError):
        return ctx
    if asked is None and wanted == s.fork_profile.QWEN4_8GB_CONTEXT and not s.fork_q4_lite_running():
        return s.qwen4_family.DEFAULT_CONTEXT
    return ctx


def fork_q4_lite_try_build(s: Any, gpu: Any, hip: bool, cuda_tk=None, *, yes: bool = False, install_tools: bool = True) -> tuple[Path | None, str]:
    """Compile q4_lite where setup can go on without it.  Returns (the engine folder, "") or (None, the reason it failed); a failure
    inside recoverable_build() is recorded instead of stopping setup, so the caller can fall back to the signed engine (an explicit
    --build never comes here: its failure still stops setup; `install_tools=False` is the automatic path, which never installs them)."""
    errors: list[str] = []
    with s.recoverable_build() as errors:
        try:
            built = s.build_shape_engine(s.fork_profile.Q4_LITE_SHAPE, gpu, hip, cuda_tk, yes, install_tools=install_tools)
        except (Exception, SystemExit) as e:
            if not errors:
                errors.append(str(e) or "the compile did not finish")
            built = None
    if built is None:
        return None, (errors[-1] if errors else "the compile did not finish")
    return built, ""


def fork_interactive(s: Any, a: Any) -> bool:
    """True when setup can prompt the person interactively (not `--yes` and attached to a terminal)."""
    return not getattr(a, "yes", False) and bool(s.sys.stdin.isatty() and s.sys.stdout.isatty())


def fork_fallback_guard(s: Any, a: Any, *, missing: list[str] | None = None, why: str = "", engine_label: str = "Strata8GB engine") -> str:
    """Strata8GB: guard against silent fallback to an unoptimized upstream binary.
    Returns `"build"` (user chose to install build tools and compile now) or `"upstream"` (user explicitly chose to continue
    with the upstream prebuilt binary); otherwise stops setup via `fail(...)`."""
    if missing:
        if s.fork_interactive(a):
            header, options, prompt = s.fork_profile.missing_tools_fallback_prompt(missing, engine_label=engine_label, is_windows=s.WIN)
            s.warn(header)
            for line in options:
                s.say("  " + line)
            choice = s.ask(prompt, ["1", "2", "3"], "2", False)
            if choice == "1":
                return "build"
            if choice == "3":
                return "upstream"
            msg, hint = s.fork_profile.missing_tools_noninteractive_error(missing, engine_label=engine_label, is_windows=s.WIN)
            s.fail(msg, hint)
        msg, hint = s.fork_profile.missing_tools_noninteractive_error(missing, engine_label=engine_label, is_windows=s.WIN)
        s.fail(msg, hint)
    if s.fork_interactive(a):
        header, options, prompt = s.fork_profile.compile_failed_fallback_prompt(why, engine_label=engine_label, is_windows=s.WIN)
        s.warn(header)
        for line in options:
            s.say("  " + line)
        choice = s.ask(prompt, ["1", "2"], "1", False)
        if choice == "2":
            return "upstream"
        msg, hint = s.fork_profile.compile_failed_noninteractive_error(why, engine_label=engine_label, is_windows=s.WIN)
        s.fail(msg, hint)
    msg, hint = s.fork_profile.compile_failed_noninteractive_error(why, engine_label=engine_label, is_windows=s.WIN)
    s.fail(msg, hint)
    return "upstream"


def fork_engine_fresh(s: Any, toolkit=None, vision: str = "none") -> Path | None:
    """Strata8GB: the locally compiled main engine (`engine/` or `engine-cuda12/`) when it is already up to date with this source."""
    eng = s.engine_dir(toolkit or 13)
    exe = eng / s.EXE
    try:
        meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not exe.is_file() or not isinstance(meta, dict) or meta.get("source") != "local":
        return None
    if meta.get("src") != s.source_hash(s.ENGINE_SOURCES) or s.stale_binary(exe):
        return None
    if vision != "none" and (not (eng / s.VEXE).is_file() or meta.get("vision_src") != s.source_hash(s.VISION_SOURCES)):
        return None
    return eng


def fork_engine_try_build(s: Any, gpu: Any, vision: str, yes: bool, llama: Any, toolkit=None, *, install_tools: bool = False) -> tuple[Path | None, str]:
    """Compile the main `engine/` locally while capturing errors for the fallback guard."""
    errors: list[str] = []
    with s.recoverable_build() as errors:
        try:
            built = s.build_engine(gpu, vision, yes, llama, toolkit=toolkit, install_tools=install_tools)
        except (Exception, SystemExit) as e:
            if not errors:
                errors.append(str(e) or "the compile did not finish")
            built = None
    if built is None:
        return None, (errors[-1] if errors else "the compile did not finish")
    return built, ""


def fork_q4_lite_engine(s: Any, a: Any, gpu: Any, hip: bool, cuda_tk=None) -> Path | None:
    """Strata8GB, step 4 of a Qwen4 model: the q4_lite engine folder compiled here (fork_profile.local_build_mode: --build for a GGUF build, or
    by itself for the 8 GB profile's build on an 8 GB NVIDIA card when the tools are already there), or None: the signed component, as upstream.
    A .strata build always gets the signed component: its program, strata-q4-lite, is not built from this source.  The app's Control and
    `strata launch` run in CONTROL mode and never take this path: they start the signed component, so they get no 8 GB overlay either."""
    mode = s.fork_profile.local_build_mode(
        a, gpu,
        build=s.SHAPE_ENGINE.get("build"),
        program=s.SHAPE_ENGINE.get("program"),
        gguf_builds=s.qwen4_family.GGUF_BUILDS,
        hip=hip,
        control=s.CONTROL,
    )
    if mode is None:
        if s.CONTROL:
            return None
        if s.SHAPE_ENGINE.get("program") == s.qwen4_family.STRATA_PROGRAM:
            if getattr(a, "build", False):
                s.say(f"  --build: {s.qwen4_family.STRATA_PROGRAM}, the engine of the .strata builds, is not built from this source: the signed engine package is used")
        elif s.fork_profile.use_upstream_prebuilt_requested(a):
            s.say("  the signed ready-made engine package is used (--use-upstream-prebuilt): the Strata8GB engine changes and its 8 GB settings are not")
        return None
    if mode == "auto" and not getattr(a, "build", False):
        eng = s.fork_q4_lite_fresh(hip)
        if eng is not None:
            s.ok(f"Strata8GB q4_lite engine: {eng} (built from this source; --build compiles it again)")
            return eng
        missing = s.fork_q4_lite_missing_tools(gpu, cuda_tk)
        if missing:
            action = s.fork_fallback_guard(a, missing=missing, engine_label="Strata8GB q4_lite engine")
            if action == "build":
                return s.build_shape_engine(s.fork_profile.Q4_LITE_SHAPE, gpu, hip, cuda_tk, getattr(a, "yes", False))
            return None
        s.say("  compiling the Strata8GB q4_lite engine for this 8 GB NVIDIA card (--use-upstream-prebuilt uses the ready-made engine instead)")
        eng, why = s.fork_q4_lite_try_build(gpu, hip, cuda_tk, yes=getattr(a, "yes", False), install_tools=False)
        if eng is None:
            s.fork_fallback_guard(a, why=why, engine_label="Strata8GB q4_lite engine")
        return eng
    return s.build_shape_engine(s.fork_profile.Q4_LITE_SHAPE, gpu, hip, cuda_tk, getattr(a, "yes", False))


def fork_engine_step_select(s: Any, a: Any, gpu: Any, hip: bool, cuda_tk: Any, vision: str, llama: Any) -> Path | None:
    """Strata8GB, step 4 for non-shape models (e.g., Qwen3.6 `UD-Q4_K_XL` on 8 GB NVIDIA GPUs): auto-compile `engine/`
    or fall back cleanly to the upstream prebuilt engine when requested or confirmed."""
    fork_fam = s.FORK_ENGINE_TARGET.get("family") or getattr(a, "family", None)
    fork_mod = s.FORK_ENGINE_TARGET.get("model") or getattr(a, "model", None)
    fork_mode = s.fork_profile.engine_local_build_mode(a, gpu, family=fork_fam, build=fork_mod, hip=hip, control=s.CONTROL)
    if fork_mode == "auto" and not s.prebuilt_explicit(a.prebuilt):
        eng = s.fork_engine_fresh(cuda_tk, vision)
        if eng is not None:
            s.ok(f"Strata8GB engine: {eng} (built from this source; --build compiles it again)")
            return eng
        missing = s.fork_q4_lite_missing_tools(gpu, cuda_tk)
        if missing:
            action = s.fork_fallback_guard(a, missing=missing, engine_label="Strata8GB engine")
            if action == "build":
                return s.build_engine(gpu, vision, a.yes, llama, toolkit=cuda_tk)
            return s.get_prebuilt(a.prebuilt, gpu, vision, **({"toolkit": 12} if cuda_tk == 12 else {}))
        s.say("  compiling the Strata8GB engine for this 8 GB NVIDIA card (--use-upstream-prebuilt uses the ready-made engine instead)")
        eng, why = s.fork_engine_try_build(gpu, vision, a.yes, llama, cuda_tk, install_tools=False)
        if eng is None:
            s.fork_fallback_guard(a, why=why, engine_label="Strata8GB engine")
            return s.get_prebuilt(a.prebuilt, gpu, vision, **({"toolkit": 12} if cuda_tk == 12 else {}))
        return eng
    if not hip and s.fork_profile.use_upstream_prebuilt_requested(a) and fork_fam in s.fork_profile.FORK_ENGINE_AUTO_BUILDS:
        s.say("  the signed ready-made engine package is used (--use-upstream-prebuilt): the Strata8GB engine changes are not")
    return None if a.build or hip else s.get_prebuilt(a.prebuilt, gpu, vision, **({"toolkit": 12} if cuda_tk == 12 else {}))


def fork_q4_lite_update(s: Any, have: list, a: Any) -> list:
    """Strata8GB, `--update`: upstream's update_installed_engine looks at engine/ only, so the q4_lite engine compiled here (engine-q4_lite) that a run
    config starts is compiled again when this source changed, or with --build.  A local engine/ (or engine-cuda12/) build, such as Qwen3.6
    `UD-Q4_K_XL`'s, is compiled again by update_installed_engine itself (called just before): here it is only checked, never compiled a second
    time.  No question is asked and no build tool is installed.  Returns what could not be updated, one line each ([] when up to date or no model
    starts a local fork engine)."""
    from strata_control import shape_engine
    problems: list[str] = []
    eng = s.fork_q4_lite_dir()
    exe = eng / shape_engine.exe_name(s.fork_profile.Q4_LITE_SHAPE)
    users = []
    main_engines: dict[int, Path] = {}
    for p in have:
        try:
            cfg = json.loads(Path(p).read_text(encoding="utf-8-sig"))
            ref = str(cfg.get("exe") or "")
        except (OSError, ValueError, AttributeError):
            continue
        if not ref or s.engine_component.is_reference(ref):
            continue
        parent = Path(ref).parent
        if parent == eng:
            users.append(p)
        elif parent in (s.engine_dir(13), s.engine_dir(12)):
            tk = 12 if parent == s.engine_dir(12) else 13
            main_engines[tk] = parent
    if users:
        try:
            meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        hip = meta.get("backend") == "hip"
        if s.fork_profile.use_upstream_prebuilt_requested(a):
            problems.append(f"the Strata8GB q4_lite engine in {eng} was not updated (--use-upstream-prebuilt). To move the model to the ready-made engine, set it up again "
                            f"with --use-upstream-prebuilt")
        elif not getattr(a, "build", False) and s.fork_q4_lite_fresh(hip) is not None:
            s.ok(f"Strata8GB q4_lite engine: up to date ({meta.get('version')}, {eng})")
        else:
            locked = False
            if exe.is_file():
                try:                                           # a running engine cannot be replaced (Windows keeps it locked; Linux refuses to write a running program)
                    with open(exe, "r+b"):
                        pass
                except OSError:
                    problems.append(f"the Strata8GB q4_lite engine in {eng} is in use: close the model and run this again to compile it")
                    locked = True
            if not locked:
                gpu: dict = {}
                can_build = True
                if meta.get("backend", "cuda") == "cuda":
                    gpu = s.update_engine_gpu(13) or {}
                    if not gpu:
                        problems.append(f"the Strata8GB q4_lite engine in {eng} was not compiled again: no NVIDIA GPU found")
                        can_build = False
                    else:
                        missing = s.fork_q4_lite_missing_tools(gpu)
                        if missing:
                            problems.append(f"the Strata8GB q4_lite engine in {eng} was not compiled again: this PC lacks " + ", ".join(missing) +
                                            f" (install them, or run {'START-HERE.bat' if s.WIN else './setup.sh'} --setup --build to have setup install them)")
                            can_build = False
                if can_build:
                    s.say(f"  compiling the Strata8GB q4_lite engine again ({'--build' if getattr(a, 'build', False) else 'its source changed'}) ...")
                    built, why = s.fork_q4_lite_try_build(gpu, hip, install_tools=False)      # `--update` never installs build tools (the precheck above says what is missing)
                    if built is None:
                        problems.append(f"the Strata8GB q4_lite engine in {eng} could not be compiled again ({why}): the installed one still starts")
    for tk, meng in sorted(main_engines.items()):      # engine/ and engine-cuda12/ were already compiled again by update_installed_engine (source
        try:                                            # changed, or --build): only say when a local fork build is still behind this source
            mmeta = json.loads((meng / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            mmeta = {}
        if not isinstance(mmeta, dict) or mmeta.get("source") != "local" or mmeta.get("backend") == "hip":
            continue
        if s.fork_engine_fresh(tk, mmeta.get("vision") or "none") is not None:
            s.ok(f"Strata8GB engine: up to date ({mmeta.get('version')}, {meng})")
        else:
            problems.append(f"the Strata8GB engine in {meng} is older than this source and was not compiled again (see the note above): "
                            f"the installed one still starts. Run {'START-HERE.bat' if s.WIN else './setup.sh'} --update --build to compile it")
    return problems
