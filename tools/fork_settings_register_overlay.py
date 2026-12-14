"""Strata8GB fork overlay for tools/settings_register.py (stdlib-only).

Adds support for terminal/data/settings-register-fork.json, --fork mode, fork register
freshness/doc_mentions checks, top-level key checks, docs/SETTINGS.md drift checks, and
reads[].file existence checks without patching upstream tools/settings_register.py inline.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def apply(ns):
    """Apply Strata8GB fork register overlay functions and CLI onto tools/settings_register.py."""
    root: Path = ns["ROOT"]
    launch_key: str = ns["LAUNCH_KEY"]
    fork_register = root / "terminal" / "data" / "settings-register-fork.json"
    register_keys = frozenset({"version", "scanned", "launch", "statuses", "settings", launch_key})
    fork_register_keys = frozenset({"version", "settings", launch_key})

    def _files(rel_paths, exts=None):
        for rel in rel_paths:
            base = ns["ROOT"] / rel
            if not base.exists():
                continue
            if base.is_file():
                yield base
                continue
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if d not in ("node_modules", "__pycache__", ".git"))
                for fn in sorted(filenames):
                    if exts and not fn.endswith(exts):
                        continue
                    yield Path(dirpath) / fn

    def load_register_entries(register_path: Path | None = None, fork_path: Path | None = None) -> list[dict]:
        """Load settings from the base register and merge any fork overlay entries by name."""
        reg_path = ns["REGISTER"] if register_path is None else register_path
        ov_path = ns["FORK_REGISTER"] if fork_path is None else fork_path
        merged = {}
        for path in (reg_path, ov_path):
            if not path.exists():
                continue
            for e in _load_json(path).get("settings", []):
                merged[e["name"]] = e
        return [merged[k] for k in sorted(merged)]

    def register_key_problems(register_path: Path | None = None, fork_path: Path | None = None) -> list[str]:
        """Reject unexpected top-level keys in the base register or fork overlay."""
        reg_path = ns["REGISTER"] if register_path is None else register_path
        ov_path = ns["FORK_REGISTER"] if fork_path is None else fork_path
        problems = []
        for path, allowed in ((reg_path, ns["REGISTER_KEYS"]), (ov_path, ns["FORK_REGISTER_KEYS"])):
            if not path.exists():
                continue
            doc = _load_json(path)
            label = ns["_rel"](path) if path.is_relative_to(ns["ROOT"]) else str(path)
            for key in sorted(set(doc) - allowed):
                problems.append(f"{label}: unexpected top-level key {key!r}")
        return problems

    def settings_page_problems(entries, page_path: Path | None = None) -> list[str]:
        """Verify that docs/SETTINGS.md matches render_page(entries)."""
        path = (ns["ROOT"] / ns["SETTINGS_PAGE"]) if page_path is None else page_path
        expected = ns["render_page"](entries)
        try:
            actual = path.read_text(encoding="utf-8")
        except OSError:
            return [f"{ns['SETTINGS_PAGE']} is missing (run: python tools/settings_register.py --docs)"]
        if actual != expected:
            return [f"{ns['SETTINGS_PAGE']} is out of date (run: python tools/settings_register.py --docs)"]
        return []

    def read_path_problems(entries=None, root: Path | None = None) -> list[str]:
        """Verify that every non-retired setting's reads[].file path exists on disk."""
        base = ns["ROOT"] if root is None else root
        problems = []
        seen = set()
        for e in (ns["load_register_entries"]() if entries is None else entries):
            if e.get("status") == "retired" and e.get("retired_in"):
                continue
            name = e.get("name", "?")
            for r in e.get("reads") or []:
                rel = r.get("file")
                if not rel:
                    continue
                key = (name, rel)
                if key in seen:
                    continue
                seen.add(key)
                if not (base / rel).exists():
                    problems.append(f"{name}: missing reads[].file {rel}")
        return problems

    def fork_register_problems(fork_path: Path | None = None, *, engine_reads=None, doc_mentions=None) -> list[str]:
        """Verify terminal/data/settings-register-fork.json reads and doc_mentions name the same files as a fresh --no-git scan,
        and fail if any non-retired fork setting has empty doc_mentions. Upstream settings-register.json is untouched."""
        ov_path = ns["FORK_REGISTER"] if fork_path is None else fork_path
        if not ov_path.exists():
            return []
        entries = _load_json(ov_path).get("settings", [])
        if not entries:
            return []
        label = ns["_rel"](ov_path) if ov_path.is_relative_to(ns["ROOT"]) else str(ov_path)
        reads_map = engine_reads if engine_reads is not None else ns["scan_engine"]()[0]
        names = {e["name"] for e in entries}
        docs_map = doc_mentions if doc_mentions is not None else ns["scan_docs"](names)
        problems = []
        for e in entries:
            name = e["name"]
            if e.get("status") == "retired":
                continue
            expected_reads = sorted({(s["file"], s["backend"], s["fn"]) for s in reads_map.get(name, [])})
            actual_reads = sorted({(s.get("file"), s.get("backend"), s.get("fn")) for s in (e.get("reads") or [])})
            if actual_reads != expected_reads:
                problems.append(f"{name}: stale reads in {label} (run: python tools/settings_register.py --fork --no-git)")
            expected_docs = sorted({m.rsplit(":", 1)[0] for m in docs_map.get(name, [])})
            actual_docs = sorted({m.rsplit(":", 1)[0] for m in (e.get("doc_mentions") or [])})
            if not actual_docs:
                problems.append(f"{name}: non-retired fork setting has empty doc_mentions in {label}")
            if actual_docs != expected_docs:
                problems.append(f"{name}: stale doc_mentions in {label} (run: python tools/settings_register.py --fork --no-git)")
        return problems

    def build(with_git=True):
        reads, esets = ns["scan_engine"]()
        names = set(reads)
        lsets, lreads, lnamed = ns["scan_launch"](names)
        edefs = ns["scan_engine_defaults"](names)
        docs = ns["scan_docs"](names)
        git = ns["scan_git"](names) if with_git else {}
        try:
            old = {e["name"]: e for e in ns["load_register_entries"]()}
        except (OSError, ValueError, KeyError):
            old = {}
        entries = []
        for nm in sorted(names):
            sites = reads[nm]
            kind, dstate, dflt = ns["_merge_parse"](sites)
            backends = sorted({s["backend"] for s in sites})
            e = {
                "name": nm,
                "backends": backends,
                "reads": [{"file": s["file"], "line": s["line"], "backend": s["backend"], "fn": s["fn"]} for s in sites],
                "parse": kind,
                "default_state": dstate,
                "code_default": dflt,
                "engine_sets": esets.get(nm, []),
                "engine_defaults": edefs.get(nm, []),
                "launch_files": sorted(lnamed.get(nm, [])),
                "launch_sets": lsets.get(nm, []),
                "launch_reads": lreads.get(nm, []),
                "doc_mentions": docs.get(nm, []),
            }
            if with_git:
                e.update(git.get(nm, {}))
            elif nm in old:
                for k in ("first_commit", "first_date", "since", "last_commit", "last_date"):
                    if k in old[nm]:
                        e[k] = old[nm][k]
            for k in ns["HAND_FIELDS"]:
                e[k] = old.get(nm, {}).get(k, "")
            entries.append(e)
        for nm, o in sorted(old.items()):
            if nm not in names and o.get("status") == "retired" and o.get("retired_in"):
                entries.append(o)
        entries.sort(key=lambda e: e["name"])
        doc = {
            "version": 1,
            "scanned": list(ns["ENGINE_DIRS"]),
            "launch": list(ns["LAUNCH_PATHS"]),
            "statuses": list(ns["STATUSES"]),
            "settings": entries,
        }
        kept = ns["launch_settings"]()
        if kept:
            doc[ns["LAUNCH_KEY"]] = kept
        return doc

    def launch_settings(doc=None) -> list[dict]:
        """The hand-kept `launch_settings` entries of the register (flags and Python-side variables of a model family)."""
        if doc is not None:
            return list(doc.get(ns["LAUNCH_KEY"]) or [])
        out = list(_load_json(ns["REGISTER"]).get(ns["LAUNCH_KEY"]) or [])
        if ns["FORK_REGISTER"].exists():
            out.extend(_load_json(ns["FORK_REGISTER"]).get(ns["LAUNCH_KEY"]) or [])
        return out

    def write(doc, path: Path | None = None):
        target = ns["REGISTER"] if path is None else path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")

    def build_fork_doc(full_doc: dict) -> dict:
        """Extract fork-only settings (entries not in REGISTER or already in FORK_REGISTER) into a fork overlay doc."""
        base_names = {e["name"] for e in _load_json(ns["REGISTER"]).get("settings", [])}
        fork_doc_old = _load_json(ns["FORK_REGISTER"])
        fork_names = {e["name"] for e in fork_doc_old.get("settings", [])}
        entries = [e for e in full_doc["settings"] if e["name"] in fork_names or e["name"] not in base_names]
        doc = {"version": 1, "settings": entries}
        fork_launch = list(fork_doc_old.get(ns["LAUNCH_KEY"]) or [])
        if fork_launch:
            doc[ns["LAUNCH_KEY"]] = fork_launch
        return doc

    def main(argv=None):
        ap = argparse.ArgumentParser()
        ap.add_argument("--check", action="store_true")
        ap.add_argument("--names", action="store_true")
        ap.add_argument("--no-git", action="store_true")
        ap.add_argument("--fork", action="store_true", help="regenerate only terminal/data/settings-register-fork.json for fork-only entries")
        ap.add_argument("--docs", action="store_true", help="write docs/SETTINGS.md from the register (opt-in and rollback entries)")
        a = ap.parse_args(argv)
        if a.names:
            print("\n".join(sorted(ns["engine_names"]())))
            return 0
        if a.check:
            have = ns["engine_names"]()
            entries = ns["load_register_entries"]()
            reg = {e["name"] for e in entries}
            retired = {e["name"] for e in entries if e.get("status") == "retired" and e.get("retired_in")}
            missing, extra = sorted(have - reg), sorted(reg - have - retired)
            for n in missing:
                print("not in the register:", n)
            for n in extra:
                print("in the register, not read by the engine:", n)
            bad = ns["launch_setting_problems"]()
            for line in bad:
                print("launch_settings:", line)
            bad_keys = ns["register_key_problems"]()
            for line in bad_keys:
                print("register:", line)
            bad_fork = ns["fork_register_problems"]()
            for line in bad_fork:
                print("fork register:", line)
            bad_page = ns["settings_page_problems"](entries)
            for line in bad_page:
                print("docs:", line)
            bad_reads = ns["read_path_problems"](entries)
            for line in bad_reads:
                print("reads:", line)
            return 1 if (missing or extra or bad or bad_keys or bad_fork or bad_page or bad_reads) else 0
        if a.docs:
            entries = ns["load_register_entries"]()
            (ns["ROOT"] / ns["SETTINGS_PAGE"]).write_text(ns["render_page"](entries), encoding="utf-8", newline="\n")
            print(f"wrote {ns['ROOT'] / ns['SETTINGS_PAGE']}")
            return 0
        if a.fork:
            doc = ns["build"](with_git=not a.no_git)
            fdoc = ns["build_fork_doc"](doc)
            ns["write"](fdoc, ns["FORK_REGISTER"])
            print(f"wrote {ns['FORK_REGISTER']} with {len(fdoc['settings'])} fork settings")
            return 0
        doc = ns["build"](with_git=not a.no_git)
        if ns["FORK_REGISTER"].exists():
            fdoc = ns["build_fork_doc"](doc)
            fork_names = {e["name"] for e in fdoc["settings"]}
            base_doc = dict(doc)
            base_doc["settings"] = [e for e in doc["settings"] if e["name"] not in fork_names]
            base_launch = list(_load_json(ns["REGISTER"]).get(ns["LAUNCH_KEY"]) or [])
            if base_launch:
                base_doc[ns["LAUNCH_KEY"]] = base_launch
            elif ns["LAUNCH_KEY"] in base_doc:
                del base_doc[ns["LAUNCH_KEY"]]
            ns["write"](base_doc, ns["REGISTER"])
            ns["write"](fdoc, ns["FORK_REGISTER"])
            print(f"wrote {ns['REGISTER']} with {len(base_doc['settings'])} settings and {ns['FORK_REGISTER']} with {len(fdoc['settings'])} fork settings")
            return 0
        ns["write"](doc)
        print(f"wrote {ns['REGISTER']} with {len(doc['settings'])} settings")
        return 0

    ns.update({
        "FORK_REGISTER": fork_register,
        "REGISTER_KEYS": register_keys,
        "FORK_REGISTER_KEYS": fork_register_keys,
        "_load_json": _load_json,
        "_files": _files,
        "load_register_entries": load_register_entries,
        "register_key_problems": register_key_problems,
        "settings_page_problems": settings_page_problems,
        "read_path_problems": read_path_problems,
        "fork_register_problems": fork_register_problems,
        "build": build,
        "launch_settings": launch_settings,
        "write": write,
        "build_fork_doc": build_fork_doc,
        "main": main,
    })
