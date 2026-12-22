#!/usr/bin/env python3
"""Check Strata8GB version and two-tier 8 GB regression-gate metadata consistency.

    python tools/check_8gb_metadata.py

Verifies (standard library only, no GPU, no network):
  1. engine/CMakeLists.txt `project(strata VERSION ...)` equals docs/data/release.json control_version, and every
     strata-control-<version>-<platform> asset of the release carries that same version (the packages people install).
  2. Every upstream version claim in docs/QWEN4_8GB.md and README.md ("source version `X`", "rebased onto upstream `X`",
     "engine `X`" after "tracks upstream", "`X` version metadata") equals that version, and both pages cite the same
     upstream commit.  When the cited commit is in the local git object store, its engine/CMakeLists.txt must say the
     same version too (a shallow clone without the object is reported, not failed; --require-upstream fails it).
  3. engine/CMakePresets.json defines the `q4lite-sm89-check` configure, build and test presets with
     STRATA_CUDA_SPILL_GUARD=ON, STRATA_Q4_8GB_PARITY_TEST=ON and STRATA_GEOMETRY=q4_lite, builds the parity test and
     runs it; docs/QWEN4_8GB.md runs those presets from engine/ (cmake --build --preset and ctest --preset read the
     presets of the working directory, so `cmake -S engine --preset` from the root is not enough).
  4. tools/cuda_spill_baseline.json defines an `sm_89` baseline block and tools/exp_runner.py is committed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESET = "q4lite-sm89-check"
VERSION = r"([0-9]+(?:\.[0-9]+)+)"
CONTROL_ASSET_RE = re.compile(r"^strata-control-" + VERSION + r"-[A-Za-z0-9_]+-[A-Za-z0-9_]+\.(?:tar\.gz|zip)$")
# Narrow allowlist of upstream docs/ files permitted to differ from the cited upstream commit while tracked separately.
UPSTREAM_DOCS_ALLOWLIST: frozenset[str] = frozenset({"docs/NEMOCHONK.md"})

# version claims about the upstream / source tree on the Strata8GB pages
DOC_VERSION_PATTERNS = (
    r"source version\s+`" + VERSION + "`",
    r"rebased onto upstream\s+`" + VERSION + "`",
    r"tracks upstream[^\n]*?engine\s+`" + VERSION + "`",
    r"`" + VERSION + r"`\s+version metadata",
)
DOC_COMMIT_PATTERNS = (
    r"`main` at `([0-9a-f]{7,40})`",
    r"tracks upstream \[[^\]]+\]\([^)]+\) \(`([0-9a-f]{7,40})`",
)


def parse_cmake_version(text: str) -> str | None:
    m = re.search(r"^project\(strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)*)\b", text, re.M)
    return m.group(1) if m else None


def parse_doc_versions(text: str) -> list[str]:
    found: list[str] = []
    for pat in DOC_VERSION_PATTERNS:
        found += [m.group(1) for m in re.finditer(pat, text)]
    return found


# kept for callers of the first version of this script
parse_qwen4_doc_versions = parse_doc_versions


def parse_doc_commits(text: str) -> list[str]:
    found: list[str] = []
    for pat in DOC_COMMIT_PATTERNS:
        found += [m.group(1) for m in re.finditer(pat, text)]
    return found


def control_asset_versions(assets: list[str]) -> dict[str, str]:
    """{asset name: version} of the Control packages in a release's asset list."""
    out = {}
    for a in assets:
        m = CONTROL_ASSET_RE.match(a)
        if m:
            out[a] = m.group(1)
    return out


def upstream_cmake_version(root: Path, commit: str) -> tuple[str | None, str]:
    """(version, note): engine/CMakeLists.txt's project version at `commit` from the local object store, or (None, why)."""
    git = shutil.which("git")
    if not git:
        return None, "git is not installed"
    try:
        run = subprocess.run([git, "-C", str(root), "show", f"{commit}:engine/CMakeLists.txt"],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return None, f"git failed ({e})"
    if run.returncode != 0:
        return None, f"commit {commit} is not in this clone"
    v = parse_cmake_version(run.stdout)
    return (v, "") if v else (None, f"{commit}:engine/CMakeLists.txt has no project(strata VERSION ...)")


def documented_preset_commands_ok(doc: str) -> list[str]:
    problems = []
    if re.search(r"cmake\s+-S\s+engine\s+--preset", doc):
        problems.append("docs/QWEN4_8GB.md: `cmake -S engine --preset` from the root does not carry over to `cmake --build --preset` "
                        "and `ctest --preset`, which read engine/CMakePresets.json from the working directory: run them from engine/")
    for cmd in (f"cmake --preset {PRESET}", f"cmake --build --preset {PRESET}", f"ctest --preset {PRESET}"):
        at = doc.find(cmd)
        if at < 0:
            problems.append(f"docs/QWEN4_8GB.md: missing the preset command `{cmd}`")
            continue
        block = doc.rfind("```", 0, at)
        if "cd engine" not in doc[block if block >= 0 else 0:at]:
            problems.append(f"docs/QWEN4_8GB.md: `{cmd}` must run in engine/ (a `cd engine` before it in the same block)")
    return problems


def _flags_list_to_map(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    out: dict[str, str] = {}
    problems: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if not tok.startswith("--"):
            problems.append(f"unexpected positional token {tok!r} in engine flags")
            i += 1
            continue
        if i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
            problems.append(f"engine flag {tok} is missing a value")
            i += 1
            continue
        out[tok] = tokens[i + 1]
        i += 2
    return out, problems


def parse_production_launch_settings(doc: str) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Parse the `Production Launch Settings` flags and env fenced blocks from docs/QWEN4_8GB.md."""
    problems: list[str] = []
    m_sec = re.search(r"^###[^\n]*Production Launch Settings[^\n]*\n(.*?)(?=^#{2,3}\s|\Z)", doc, re.M | re.S)
    if not m_sec:
        return {}, {}, ["docs/QWEN4_8GB.md: missing `Production Launch Settings` section"]
    section = m_sec.group(1)

    flags: dict[str, str] = {}
    m_flags = re.search(r"Key engine flags:\s*\n```[^\n]*\n(.*?)```", section, re.S)
    if not m_flags:
        problems.append("docs/QWEN4_8GB.md: missing `Key engine flags:` code block in Production Launch Settings")
    else:
        tokens = shlex.split(m_flags.group(1))
        flags, fprobs = _flags_list_to_map(tokens)
        problems.extend(f"docs/QWEN4_8GB.md: {p}" for p in fprobs)

    env: dict[str, str] = {}
    m_env = re.search(r"Key environment variables:\s*\n```[^\n]*\n(.*?)```", section, re.S)
    if not m_env:
        problems.append("docs/QWEN4_8GB.md: missing `Key environment variables:` code block in Production Launch Settings")
    else:
        for raw in m_env.group(1).splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                problems.append(f"docs/QWEN4_8GB.md: malformed env line {line!r} in Production Launch Settings")
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

    return flags, env, problems


def check_noop_df2_max_drafts(env: dict[str, str], spec_val: str | int | None, source: str) -> list[str]:
    """Reject no-op STRATA_DF2_MAX_DRAFTS values (<= 0 or >= spec - 1) when --spec is active."""
    if "STRATA_DF2_MAX_DRAFTS" not in env or spec_val is None:
        return []
    try:
        cap = int(str(env["STRATA_DF2_MAX_DRAFTS"]).strip())
        spec = int(str(spec_val).strip())
    except ValueError:
        return [f"{source}: invalid integer for STRATA_DF2_MAX_DRAFTS ({env['STRATA_DF2_MAX_DRAFTS']!r}) or --spec ({spec_val!r})"]
    if cap <= 0 or cap >= spec - 1:
        return [f"{source}: STRATA_DF2_MAX_DRAFTS={cap} is a no-op with --spec {spec} (only trims when 1 <= cap < spec - 1)"]
    return []


def documented_sm89_spill_counts_ok(doc: str, baseline: dict) -> list[str]:
    """Verify documented sm_89 spill kernel counts in docs/QWEN4_8GB.md match tools/cuda_spill_baseline.json."""
    problems: list[str] = []
    sm89 = baseline.get("sm_89")
    if not isinstance(sm89, dict):
        return []
    toolkits = sm89.get("toolkits")
    if not isinstance(toolkits, dict) or not toolkits:
        return []
    for ver, info in sorted(toolkits.items()):
        instances = info.get("instances") if isinstance(info, dict) else None
        if not isinstance(instances, list):
            continue
        expected = len(instances)
        patterns = (
            rf"CUDA\s+{re.escape(ver)}\s+builds\s+(\d+)\s+`sm_89`\s+kernels",
            r"has the same\s+(\d+)\s+at the same bytes",
            r"one of the\s+(\d+)\s+with more bytes",
            r"The\s+(\d+)\s+were measured only with this preset",
            rf"The\s+(\d+)\s+kernels listed for\s+{re.escape(ver)}\b",
            r"all\s+(\d+)\s+were measured on\s+`main`",
        )
        found: list[int] = []
        for pat in patterns:
            for m in re.finditer(pat, doc):
                found.append(int(m.group(1)))
        if not found:
            problems.append(f"docs/QWEN4_8GB.md: missing documented sm_89 spill kernel count for CUDA {ver} (baseline has {expected})")
            continue
        for got in found:
            if got != expected:
                problems.append(f"docs/QWEN4_8GB.md: documents {got} sm_89 spill kernels for CUDA {ver}, but tools/cuda_spill_baseline.json lists {expected}")
    return problems


def _load_python_module(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_profile_parity(root: Path, doc: str) -> list[str]:
    """Verify exact iq4-256k profile parity between docs/QWEN4_8GB.md, fork_profile.py, and exp_runner.py."""
    problems: list[str] = []
    doc_flags, doc_env, parse_probs = parse_production_launch_settings(doc)
    problems.extend(parse_probs)

    fp_path = root / "terminal" / "strata_control" / "fork_profile.py"
    if not fp_path.exists():
        problems.append("terminal/strata_control/fork_profile.py: missing")
        return problems
    try:
        fp = _load_python_module(fp_path, "_check_8gb_fork_profile")
    except Exception as e:  # noqa: BLE001
        problems.append(f"terminal/strata_control/fork_profile.py: failed to load ({e})")
        return problems

    fp_env = dict(getattr(fp, "QWEN4_8GB_ENV", {}))
    fp_spec = getattr(fp, "DFLASH2_SPEC", None)
    problems.extend(check_noop_df2_max_drafts(fp_env, fp_spec, "terminal/strata_control/fork_profile.py"))
    problems.extend(check_noop_df2_max_drafts(doc_env, doc_flags.get("--spec"), "docs/QWEN4_8GB.md"))

    if hasattr(fp, "iq4_256k_flags"):
        fp_flags_list = list(fp.iq4_256k_flags())
    else:
        fp_flags_list = []
        problems.append("terminal/strata_control/fork_profile.py: missing iq4_256k_flags()")

    if fp_flags_list and doc_flags:
        fp_flags, fp_fprobs = _flags_list_to_map(fp_flags_list)
        problems.extend(f"terminal/strata_control/fork_profile.py: {p}" for p in fp_fprobs)
        if "--pool-cores" not in doc_flags or not doc_flags["--pool-cores"].strip():
            problems.append("docs/QWEN4_8GB.md: Production Launch Settings missing --pool-cores")
        doc_flags_cmp = {k: v for k, v in doc_flags.items() if k != "--pool-cores"}
        fp_flags_cmp = {k: v for k, v in fp_flags.items() if k != "--pool-cores"}
        for k in sorted(set(doc_flags_cmp) | set(fp_flags_cmp)):
            if k not in fp_flags_cmp:
                problems.append(f"profile flag drift: docs/QWEN4_8GB.md sets {k}={doc_flags_cmp[k]!r} not in fork_profile.py")
            elif k not in doc_flags_cmp:
                problems.append(f"profile flag drift: fork_profile.py sets {k}={fp_flags_cmp[k]!r} missing from docs/QWEN4_8GB.md")
            elif doc_flags_cmp[k] != fp_flags_cmp[k]:
                problems.append(f"profile flag drift: {k} is {doc_flags_cmp[k]!r} in docs/QWEN4_8GB.md vs {fp_flags_cmp[k]!r} in fork_profile.py")

    if doc_env:
        for k in sorted(set(doc_env) | set(fp_env)):
            if k not in fp_env:
                problems.append(f"profile env drift: docs/QWEN4_8GB.md sets {k}={doc_env[k]!r} not in fork_profile.py")
            elif k not in doc_env:
                problems.append(f"profile env drift: fork_profile.py sets {k}={fp_env[k]!r} missing from docs/QWEN4_8GB.md")
            elif doc_env[k] != fp_env[k]:
                problems.append(f"profile env drift: {k} is {doc_env[k]!r} in docs/QWEN4_8GB.md vs {fp_env[k]!r} in fork_profile.py")

    runner_path = root / "tools" / "exp_runner.py"
    if runner_path.exists():
        runner_text = runner_path.read_text(encoding="utf-8")
        if "IQ4_256K_FLAGS" in runner_text or "IQ4_256K_ENV" in runner_text:
            orig_sys_path = list(sys.path)
            saved_mods = {k: v for k, v in sys.modules.items() if k == "strata_control" or k.startswith("strata_control.")}
            try:
                for k in list(saved_mods):
                    sys.modules.pop(k, None)
                sys.path.insert(0, str(root / "terminal"))
                er = _load_python_module(runner_path, "_check_8gb_exp_runner")
                er_env = dict(getattr(er, "IQ4_256K_ENV", {}))
                er_flags_list = list(getattr(er, "IQ4_256K_FLAGS", ()))
                er_flags, _ = _flags_list_to_map(er_flags_list)
                problems.extend(check_noop_df2_max_drafts(er_env, er_flags.get("--spec"), "tools/exp_runner.py"))
                if er_env != fp_env:
                    problems.append("profile env drift: tools/exp_runner.py IQ4_256K_ENV differs from fork_profile.QWEN4_8GB_ENV")
                er_flags_cmp = {k: v for k, v in er_flags.items() if k != "--pool-cores"}
                fp_flags_cmp = {k: v for k, v in _flags_list_to_map(fp_flags_list)[0].items() if k != "--pool-cores"}
                if er_flags_cmp != fp_flags_cmp:
                    problems.append("profile flag drift: tools/exp_runner.py IQ4_256K_FLAGS differs from fork_profile.iq4_256k_flags()")
            except Exception as e:  # noqa: BLE001
                problems.append(f"tools/exp_runner.py: failed to load ({e})")
            finally:
                for k in [k for k in sys.modules if k == "strata_control" or k.startswith("strata_control.")]:
                    sys.modules.pop(k, None)
                sys.modules.update(saved_mods)
                sys.path[:] = orig_sys_path

    return problems


def check_fork_settings_docs(root: Path, doc_text: str | None = None, readme_text: str | None = None,
                             nemochonk_doc_text: str | None = None) -> list[str]:
    """Verify every non-retired fork setting in terminal/data/settings-register-fork.json appears in its 8 GB guide
    (docs/NEMOCHONK_8GB.md for NCX_*, docs/QWEN4_8GB.md for STRATA_*) and README.md."""
    fork_path = root / "terminal" / "data" / "settings-register-fork.json"
    if not fork_path.exists():
        return []
    try:
        data = json.loads(fork_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [f"terminal/data/settings-register-fork.json: failed to parse ({e})"]
    entries = data.get("settings")
    if not isinstance(entries, list):
        return ["terminal/data/settings-register-fork.json: missing 'settings' list"]

    if doc_text is None:
        doc_path = root / "docs" / "QWEN4_8GB.md"
        doc_text = doc_path.read_text(encoding="utf-8") if doc_path.exists() else ""
    if nemochonk_doc_text is None:
        nc_path = root / "docs" / "NEMOCHONK_8GB.md"
        nemochonk_doc_text = nc_path.read_text(encoding="utf-8") if nc_path.exists() else ""
    if readme_text is None:
        readme_path = root / "README.md"
        readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

    problems: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("status") == "retired":
            continue
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        pat = re.compile(rf"\b{re.escape(name)}\b")
        if name.startswith("NCX_"):
            if nemochonk_doc_text and not pat.search(nemochonk_doc_text):
                problems.append(f"docs/NEMOCHONK_8GB.md: missing fork setting {name} from terminal/data/settings-register-fork.json")
        else:
            if doc_text and not pat.search(doc_text):
                problems.append(f"docs/QWEN4_8GB.md: missing fork setting {name} from terminal/data/settings-register-fork.json")
        if readme_text and not pat.search(readme_text):
            problems.append(f"README.md: missing fork setting {name} from terminal/data/settings-register-fork.json")
    return problems


def check_nemochonk_docs(root: Path) -> list[str]:
    """Fail if upstream docs/NEMOCHONK.md contains an inline Strata8GB section (fork docs belong in docs/NEMOCHONK_8GB.md)."""
    problems: list[str] = []
    upstream_doc = root / "docs" / "NEMOCHONK.md"
    if upstream_doc.exists():
        text = upstream_doc.read_text(encoding="utf-8")
        if re.search(r"^#{1,6}\s+[^\n]*Strata8GB", text, re.M | re.I):
            problems.append("docs/NEMOCHONK.md: contains an inline Strata8GB section (keep fork docs in docs/NEMOCHONK_8GB.md)")
    return problems


def check_upstream_docs_isolation(root: Path, commit: str,
                                  allowlist: frozenset[str] = UPSTREAM_DOCS_ALLOWLIST) -> tuple[list[str], str | None]:
    """Verify no upstream file under docs/ differs from `commit` unless explicitly listed in `allowlist`.

    Returns (problems, note). When git is missing or `commit` is not in the local git object store
    (e.g. shallow clone), returns ([], note) so callers can report it or fail with --require-upstream.
    """
    git = shutil.which("git")
    if not git:
        return [], "git is not installed"
    try:
        verify = subprocess.run([git, "-C", str(root), "cat-file", "-e", f"{commit}^{{commit}}"],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return [], f"git failed ({e})"
    if verify.returncode != 0:
        return [], f"commit {commit} is not in this clone"

    try:
        ls = subprocess.run([git, "-C", str(root), "ls-tree", "-r", "--name-only", commit, "--", "docs/"],
                            capture_output=True, text=True, timeout=30)
        diff = subprocess.run([git, "-C", str(root), "diff", "--name-only", commit, "--", "docs/"],
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as e:
        return [], f"git failed ({e})"
    if ls.returncode != 0 or diff.returncode != 0:
        return [], f"git failed inspecting {commit}:docs/"

    upstream_docs = {line.strip() for line in ls.stdout.splitlines() if line.strip()}
    changed_docs = sorted(line.strip() for line in diff.stdout.splitlines() if line.strip())
    problems: list[str] = []
    for rel in changed_docs:
        if rel not in upstream_docs or rel in allowlist:
            continue
        problems.append(
            f"{rel}: modified upstream doc relative to {commit} "
            f"(keep fork docs in fork-owned files such as docs/FORK_CHANGES.md, docs/FORK_INSTALL.md, "
            f"docs/QWEN4_8GB.md, docs/SETTINGS_FORK.md, or docs/NEMOCHONK_8GB.md)"
        )
    return problems, None


def check_fork_routing_links(root: Path, readme_text: str | None = None) -> list[str]:
    """Reject upstream Niko1221/Strata release/issue routing URLs on Strata8GB entry points."""
    problems: list[str] = []
    if readme_text is None:
        readme_path = root / "README.md"
        readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

    if readme_text:
        if re.search(r'<a\s+href="https://github\.com/Niko1221/Strata/[^"]*"[^>]*>\s*<img\b[^>]*alt="Download Strata"', readme_text):
            problems.append("README.md: top Download Strata badge still links to Niko1221/Strata instead of #install--update-strata8gb-required-for-8-gb-optimizations")
        if re.search(r"\[Report a bug\]\(https://github\.com/Niko1221/Strata/[^)]*\)", readme_text):
            problems.append("README.md: 'Report a bug' link still points to Niko1221/Strata instead of arnavprabhu/Strata8GB")

    config_path = root / ".github" / "ISSUE_TEMPLATE" / "config.yml"
    if config_path.exists():
        cfg_text = config_path.read_text(encoding="utf-8")
        if "https://github.com/Niko1221/Strata" in cfg_text:
            problems.append(".github/ISSUE_TEMPLATE/config.yml: still links to Niko1221/Strata instead of arnavprabhu/Strata8GB")

    return problems


def check_repo(root: Path = ROOT, require_upstream: bool = False) -> list[str]:
    problems: list[str] = []
    notes: list[str] = []

    cmake_path = root / "engine" / "CMakeLists.txt"
    doc_path = root / "docs" / "QWEN4_8GB.md"
    nemochonk_doc_path = root / "docs" / "NEMOCHONK_8GB.md"
    readme_path = root / "README.md"
    release_path = root / "docs" / "data" / "release.json"
    presets_path = root / "engine" / "CMakePresets.json"
    baseline_path = root / "tools" / "cuda_spill_baseline.json"
    runner_path = root / "tools" / "exp_runner.py"

    cmake_ver = parse_cmake_version(cmake_path.read_text(encoding="utf-8"))
    if not cmake_ver:
        problems.append("engine/CMakeLists.txt: could not parse project(strata VERSION ...)")

    # 1. the release's Control version and its packages
    if release_path.exists():
        rel = json.loads(release_path.read_text(encoding="utf-8"))
        ctrl_ver = rel.get("control_version")
        if cmake_ver and ctrl_ver != cmake_ver:
            problems.append(f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, docs/data/release.json control_version is {ctrl_ver}")
        assets = control_asset_versions(list(rel.get("assets") or []))
        if not assets:
            problems.append("docs/data/release.json: the asset list has no strata-control-<version>-<platform> package")
        for name, v in sorted(assets.items()):
            if v != ctrl_ver:
                problems.append(f"docs/data/release.json: asset {name} is Control {v}, control_version is {ctrl_ver}")
    else:
        problems.append("docs/data/release.json: missing")

    # 2. the version and the upstream commit the Strata8GB pages name
    commits: dict[str, list[str]] = {}
    for path, label in ((doc_path, "docs/QWEN4_8GB.md"), (nemochonk_doc_path, "docs/NEMOCHONK_8GB.md"), (readme_path, "README.md")):
        if not path.exists():
            problems.append(f"{label}: missing")
            continue
        text = path.read_text(encoding="utf-8")
        vers = parse_doc_versions(text)
        if not vers:
            problems.append(f"{label}: could not find the documented upstream / source version")
        elif cmake_ver:
            for v in vers:
                if v != cmake_ver:
                    problems.append(f"version mismatch: engine/CMakeLists.txt says {cmake_ver}, {label} documents {v}")
        found = parse_doc_commits(text)
        if not found:
            problems.append(f"{label}: could not find the upstream commit it tracks")
        commits[label] = found
    cited = sorted({c for cs in commits.values() for c in cs})
    if len(cited) > 1 and not all(a.startswith(b) or b.startswith(a) for a in cited for b in cited):
        problems.append(f"the Strata8GB pages cite different upstream commits: {', '.join(cited)}")
    if cited and cmake_ver:
        commit = max(cited, key=len)
        up, why = upstream_cmake_version(root, commit)
        if up is None:
            msg = f"upstream {commit}: cannot read its engine/CMakeLists.txt ({why})"
            if require_upstream:
                problems.append(msg)
            else:
                notes.append(msg + "; not checked")
        elif up != cmake_ver:
            problems.append(f"version mismatch: the cited upstream {commit} is {up}, engine/CMakeLists.txt says {cmake_ver}")

        iso_probs, iso_note = check_upstream_docs_isolation(root, commit)
        problems.extend(iso_probs)
        if iso_note is not None:
            msg = f"upstream {commit}: cannot check docs/ isolation ({iso_note})"
            if require_upstream:
                problems.append(msg)
            else:
                notes.append(msg + "; not checked")

    # 3. the presets and the documented commands
    presets = json.loads(presets_path.read_text(encoding="utf-8"))
    cfg = {p["name"]: p for p in presets.get("configurePresets", [])}
    bld = {p["name"]: p for p in presets.get("buildPresets", [])}
    tst = {p["name"]: p for p in presets.get("testPresets", [])}
    if PRESET not in cfg:
        problems.append(f"engine/CMakePresets.json: missing configurePreset '{PRESET}'")
    else:
        cv = cfg[PRESET].get("cacheVariables", {})
        for key, want in (("STRATA_GEOMETRY", "q4_lite"), ("STRATA_CUDA_SPILL_GUARD", "ON"), ("STRATA_Q4_8GB_PARITY_TEST", "ON")):
            if cv.get(key) != want:
                problems.append(f"engine/CMakePresets.json: {PRESET} must set {key}={want}")
    if PRESET not in bld:
        problems.append(f"engine/CMakePresets.json: missing buildPreset '{PRESET}'")
    elif "q4_8gb_budget_parity_test" not in (bld[PRESET].get("targets") or []):
        problems.append(f"engine/CMakePresets.json: buildPreset {PRESET} must build q4_8gb_budget_parity_test")
    if PRESET not in tst:
        problems.append(f"engine/CMakePresets.json: missing testPreset '{PRESET}'")
    else:
        flt = str(((tst[PRESET].get("filter") or {}).get("include") or {}).get("name", ""))
        for name in ("cuda_spill_guard", "q4_8gb_budget_parity_test"):
            if name not in flt.split("|"):
                problems.append(f"engine/CMakePresets.json: testPreset {PRESET} must run {name}")
    if doc_path.exists():
        problems += documented_preset_commands_ok(doc_path.read_text(encoding="utf-8"))

    # 4. the spill baseline, documented spill counts, profile parity, and the hardware runner
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if "sm_89" not in baseline or not isinstance(baseline["sm_89"], dict) or not isinstance(baseline["sm_89"].get("instances"), list):
        problems.append("tools/cuda_spill_baseline.json: missing valid 'sm_89' baseline block")
    if not runner_path.exists():
        problems.append("tools/exp_runner.py: missing 8 GB hardware regression runner")
    if doc_path.exists():
        doc_text = doc_path.read_text(encoding="utf-8")
        problems += documented_sm89_spill_counts_ok(doc_text, baseline)
        problems += check_profile_parity(root, doc_text)
    else:
        doc_text = ""

    readme_text = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""
    nemochonk_doc_text = nemochonk_doc_path.read_text(encoding="utf-8") if nemochonk_doc_path.exists() else ""
    problems += check_nemochonk_docs(root)
    problems += check_fork_settings_docs(root, doc_text=doc_text, readme_text=readme_text, nemochonk_doc_text=nemochonk_doc_text)
    problems += check_fork_routing_links(root, readme_text=readme_text)

    check_repo.notes = notes  # type: ignore[attr-defined]
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--require-upstream", action="store_true",
                    help="fail when the cited upstream commit is not in the local git objects (default: report it)")
    a = ap.parse_args(argv)
    problems = check_repo(ROOT, require_upstream=a.require_upstream)
    for n in getattr(check_repo, "notes", []):
        print("note: " + n)
    for p in problems:
        print("FAIL " + p)
    if problems:
        print(f"8gb metadata: {len(problems)} problem(s)")
        return 1
    cmake_ver = parse_cmake_version((ROOT / "engine" / "CMakeLists.txt").read_text(encoding="utf-8"))
    print(f"8gb metadata: ok (source / Control {cmake_ver}, release Control packages, upstream commit, {PRESET}, sm_89 baseline, exp_runner.py)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
