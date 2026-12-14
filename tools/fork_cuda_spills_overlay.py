"""Strata8GB fork overlay for tools/check_cuda_spills.py (stdlib-only).

Adds toolkit-scoped known spill baselines (read from each ELF image's .note.nv.tkinfo via
cuobjdump -elf), merges tools/cuda_spill_baseline_fork.json into the default baseline, and
ensures an unreadable/stub library never masks a spill violation found in another library.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys


TOOLKIT_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")  # a ptxas release as its "Tool Version" line prints it: V13.1.115 -> 13.1.115
NO_PTXAS_NOTE = "an image with no ptxas toolkit note"  # never a MAJOR.MINOR.PATCH: no toolkit block can be keyed by it
IMAGE_COUNT_DIFFERS = "an image count the two cuobjdump dumps disagree on"


class Rows(list):
    """resource_usage's rows, and in `images` the number of SASS (ELF) images with entry functions it read per (object, sm):
    ptxas_versions checks the toolkit notes it reads against the same images."""

    def __init__(self, rows=(), images=None):
        super().__init__(rows)
        self.images = dict(images or {})


def _instances(path, where, entries):
    """{instance name: (stack, local, reason)} of one "instances" list; ValueError on an incomplete or repeated entry."""
    per = {}
    for e in entries:
        ok = (isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"]
              and all(isinstance(e.get(k), int) and not isinstance(e.get(k), bool) and e[k] >= 0 for k in ("stack", "local"))
              and isinstance(e.get("reason"), str) and e["reason"].strip())
        if not ok:
            raise ValueError("the baseline %s: %s has an entry without name, stack, local and reason: %r" % (path, where, e))
        if e["name"] in per:
            raise ValueError("the baseline %s: %s lists %s twice" % (path, where, e["name"]))
        per[e["name"]] = (e["stack"], e["local"], e["reason"])
    return per


def toolkit_entries(toolkits, sm, built_by):
    """(version, {instance: (stack, local, reason)}) of the toolkit-scoped entries for the SASS of one (object, sm), or (None, {}):
    only when all of its images were built by one and the same ptxas release (ptxas_versions: a single version, no image without
    a note, no count mismatch) and the baseline lists that release for its architecture."""
    if not built_by or len(built_by) != 1:
        return None, {}
    ver = next(iter(built_by))
    if not TOOLKIT_VERSION_RE.match(ver):
        return None, {}
    per = (toolkits or {}).get(sm, {}).get(ver)
    return (ver, per) if per else (None, {})


def apply(ns):
    """Apply Strata8GB fork extensions onto the tools/check_cuda_spills.py module namespace."""
    default_base_path = os.path.abspath(ns["BASELINE_FILE"])
    fork_baseline_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cuda_spill_baseline_fork.json")

    def resource_usage(cuobjdump, path):
        """[(object, sm, mangled, {REG: n, STACK: n, SHARED: n, LOCAL: n, ...})] for every entry function of every SASS
        image in an archive, an object, a shared library or an executable."""
        run = ns["subprocess"].run([cuobjdump, "--resource-usage", path], capture_output=True, text=True)
        if run.returncode != 0:
            print("check_cuda_spills: cuobjdump failed on %s:\n%s" % (path, (run.stderr or run.stdout).strip()[:2000]))
            return None
        rows, obj, sm, elf, func, counted = Rows(), os.path.basename(path), None, False, None, False
        for line in run.stdout.splitlines():
            s = line.strip()
            m = re.match(r"^member .*:([^:]+):$", s)
            if m:
                obj, sm, elf, func = m.group(1), None, False, None
                continue
            if s.startswith("Fatbin elf code:"):
                elf, sm, func, counted = True, None, None, False
                continue
            if s.startswith("Fatbin ptx code:"):
                elf, sm, func = False, None, None
                continue
            m = re.match(r"^arch = (\S+)$", s)
            if m:
                sm, counted = m.group(1), False
                continue
            m = re.match(r"^Function (\S+):$", s)
            if m and elf:
                func = m.group(1)
                if not counted:
                    rows.images[(obj, sm)] = rows.images.get((obj, sm), 0) + 1
                    counted = True
                continue
            if func is not None and s.startswith("REG:"):
                cols = {k: int(v) for k, v in re.findall(r"([A-Z]+(?:\[\d+\])?):(\d+)", s)}
                rows.append((obj, sm, func, cols))
                func = None
        return rows

    def load_toolkit_baselines(path):
        """{sm: {ptxas version: {instance name: (stack, local, reason)}}} from the "toolkits" blocks of the baseline file."""
        general = ns["load_baseline"](path)
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        out = {}
        for sm, block in raw.items():
            if sm.startswith("_") or block is None:
                continue
            tks = block.get("toolkits")
            if tks is None:
                continue
            if not isinstance(tks, dict) or not tks:
                raise ValueError("the baseline %s: %s \"toolkits\" must be an object of ptxas versions" % (path, sm))
            listed = dict.fromkeys(general.get(sm, {}), "instances")
            for ver, tb in tks.items():
                where = "%s toolkit %s" % (sm, ver)
                if not isinstance(ver, str) or not TOOLKIT_VERSION_RE.match(ver):
                    raise ValueError("the baseline %s: %s: a toolkit is keyed by its ptxas version (MAJOR.MINOR.PATCH)" % (path, where))
                entries = tb.get("instances") if isinstance(tb, dict) else None
                if not isinstance(entries, list) or not entries:
                    raise ValueError("the baseline %s: %s has no \"instances\" (an empty toolkit block allows nothing: leave it out)" % (
                        path, where))
                per = _instances(path, where, entries)
                for name in per:
                    if name in listed:
                        raise ValueError("the baseline %s: %s lists %s, already listed in %s" % (path, where, name, listed[name]))
                    listed[name] = "toolkit " + ver
                out.setdefault(sm, {})[ver] = per
        return out

    def default_baseline():
        """The baseline beside this script merged with the fork overlay baseline when present."""
        base_file = ns["BASELINE_FILE"]
        if not os.path.exists(base_file):
            return {}
        out = ns["load_baseline"](base_file)
        fork_file = ns["FORK_BASELINE_FILE"]
        if os.path.abspath(base_file) == default_base_path and os.path.exists(fork_file):
            for sm, per in ns["load_baseline"](fork_file).items():
                out.setdefault(sm, {}).update(per)
        return out

    def default_toolkit_baselines():
        """The toolkit-scoped baselines from BASELINE_FILE merged with FORK_BASELINE_FILE when present."""
        base_file = ns["BASELINE_FILE"]
        out = {}
        if os.path.exists(base_file):
            out = ns["load_toolkit_baselines"](base_file)
            fork_file = ns["FORK_BASELINE_FILE"]
            if os.path.abspath(base_file) == default_base_path and os.path.exists(fork_file):
                for sm, tks in ns["load_toolkit_baselines"](fork_file).items():
                    dst = out.setdefault(sm, {})
                    for ver, per in tks.items():
                        dst.setdefault(ver, {}).update(per)
        return out

    def ptxas_versions(cuobjdump, path, images=None):
        """{(object, sm): {ptxas version}} from the .note.nv.tkinfo of every SASS image in a library (cuobjdump -elf)."""
        try:
            run = ns["subprocess"].run([cuobjdump, "-elf", path], capture_output=True, text=True)
        except OSError as e:
            print("check_cuda_spills: cuobjdump -elf failed on %s: %s" % (path, e))
            return None
        if run.returncode != 0:
            print("check_cuda_spills: cuobjdump -elf failed on %s:\n%s" % (path, (run.stderr or run.stdout).strip()[:2000]))
            return None
        found = []  # [[object, sm, {ptxas versions}, has code]]
        obj, img, tool = os.path.basename(path), None, None
        for line in run.stdout.splitlines():
            s = line.strip()
            m = re.match(r"^member .*:([^:]+):$", s)
            if m:
                obj, img, tool = m.group(1), None, None
                continue
            if s.startswith("Fatbin elf code:"):
                img, tool = [obj, None, set(), False], None
                found.append(img)
                continue
            if s.startswith("Fatbin ptx code:"):
                img, tool = None, None
                continue
            if img is None:
                continue
            m = re.match(r"^arch = (\S+)$", s)
            if m:
                if img[1] is not None:
                    img[2].add(IMAGE_COUNT_DIFFERS)
                img[1] = m.group(1)
                continue
            if re.search(r"(^|\s)\.text\.\S+$", s):
                img[3] = True
            if s.startswith(".section") or s.startswith("Entry:"):
                tool = None
                continue
            if s.startswith("Tool Name:"):
                tool = s.split(":", 1)[1].strip()
                continue
            if s.startswith("Tool Version:") and tool == "ptxas":
                m = re.match(r"^Tool Version:.*\bV(\d+\.\d+\.\d+)\s*$", s)
                img[2].add(m.group(1) if m else NO_PTXAS_NOTE)
                tool = None
        out, count = {}, {}
        for o, sm, vers, code in found:
            if sm is None or not code:
                continue
            key = (o, sm)
            count[key] = count.get(key, 0) + 1
            out.setdefault(key, set()).update(vers or {NO_PTXAS_NOTE})
        if images is not None:
            for key in set(images) | set(count):
                if images.get(key, 0) != count.get(key, 0):
                    out.setdefault(key, set()).add(IMAGE_COUNT_DIFFERS)
        return out

    def check(path, rows, names, baseline=None, seen=None, verbose=False, toolkits=None, built_by=None, tk_seen=None):
        """Judge one library, honoring optional toolkit-scoped baseline entries for matching ptxas SASS."""
        if baseline is None:
            baseline = ns["default_baseline"]()
        archs = sorted({sm for _, sm, _, _ in rows})
        gated, held, viols = ns["find_violations"](rows, names)
        known, bad, no_base = [], [], {}
        for name, inst, sm, stack, local, why, obj in viols:
            base = baseline.get(sm)
            ver, tk = ns["toolkit_entries"](toolkits, sm, (built_by or {}).get((obj, sm)))
            if base is None:
                no_base[sm] = no_base.get(sm, 0) + 1
            elif inst in base or inst in tk:
                b_stack, b_local, _ = base[inst] if inst in base else tk[inst]
                if stack <= b_stack and local <= b_local:
                    known.append((name, sm, stack, local, obj))
                    if inst in base:
                        if seen is not None:
                            seen.setdefault(sm, set()).add(inst)
                    elif tk_seen is not None:
                        tk_seen.setdefault((sm, ver), set()).add(inst)
                    continue
                why = "known instance grew: over its %s STACK %d LOCAL %d" % (
                    "baseline" if inst in base else "ptxas %s baseline" % ver, b_stack, b_local)
            elif any(inst in per for per in (toolkits or {}).get(sm, {}).values()):
                built = sorted((built_by or {}).get((obj, sm), ()))
                why += "; its baseline entry is for another ptxas (this object: %s)" % (", ".join(built) or "no ptxas version read")
            bad.append((name, sm, stack, local, why, obj))
        print("check_cuda_spills: %s: %d kernels on %s (%d entries; %d vendored ggml entries skipped), %d use stack / "
              "local memory, %d of them known from the baseline, %d not allowed" % (
                  path, len({f for _, _, f, _ in gated}), ", ".join(archs), len(gated), len(rows) - len(gated), held, len(known),
                  len(bad)))
        for sm in sorted(no_base):
            print("check_cuda_spills: no baseline for %s: its %d violations cannot be told from new ones (baselines: %s)" % (
                sm, no_base[sm], ", ".join(sorted(baseline)) or "none"))
        if verbose:
            for name, sm, stack, local, obj in known:
                print("  known %s %s: STACK %d LOCAL %d [%s]" % (name[:160], sm, stack, local, obj))
        for name, sm, stack, local, why, obj in bad:
            print("  VIOLATION %s %s: STACK %d LOCAL %d (%s) [%s]" % (name[:160], sm, stack, local, why, obj))
        return 1 if bad else 0

    def main():
        ap = argparse.ArgumentParser()
        ap.add_argument("library", nargs="+", help="a static library, object, shared library or executable with SASS")
        ap.add_argument("--list", action="store_true", help="print every kernel on every sm_ as CSV, judge nothing")
        ap.add_argument("--cuobjdump", help="the toolkit's cuobjdump (default: on PATH)")
        ap.add_argument("--baseline", help="the known-violations file (default: cuda_spill_baseline.json beside this script)")
        ap.add_argument("--print-baseline", action="store_true",
                        help="print the baseline entries (JSON) for the violations found, judge nothing: how the baseline was made")
        ap.add_argument("-v", "--verbose", action="store_true", help="also print every known violation")
        a = ap.parse_args()
        cuobjdump, demangler = ns["find_tools"](a.cuobjdump)
        if cuobjdump is None:
            print("check_cuda_spills: cuobjdump not found (put the CUDA toolkit's terminal/bin/ on PATH, or pass --cuobjdump)")
            return 77
        if demangler is None:
            print("check_cuda_spills: no demangler found (cu++filt beside %s, or cu++filt / c++filt on PATH)" % cuobjdump)
            return 77
        for lib in a.library:
            if not os.path.exists(lib):
                print("check_cuda_spills: %s does not exist" % lib)
                return 77
        baseline, toolkits = {}, {}
        if not a.list and not a.print_baseline:
            try:
                if a.baseline:
                    baseline = ns["load_baseline"](a.baseline)
                    toolkits = ns["load_toolkit_baselines"](a.baseline)
                else:
                    baseline = ns["default_baseline"]()
                    toolkits = ns["default_toolkit_baselines"]()
            except ValueError as e:
                print("check_cuda_spills: %s" % e)
                return 2
        out = csv.writer(sys.stdout, lineterminator="\n") if a.list else None
        if out:
            out.writerow(["library", "object", "sm", "reg", "stack", "local", "shared", "kernel", "mangled", "gated"])
        rc = 0
        seen, archs_seen, found = {}, set(), {}
        tk_seen, built_seen = {}, {}
        not_run = []
        for lib in a.library:
            rows = ns["resource_usage"](cuobjdump, lib)
            if rows is None:
                not_run.append(lib)
                continue
            if not rows:
                print("check_cuda_spills: %s: no SASS entry function found (not a CUDA library, or cuobjdump's format "
                      "changed)" % lib)
                not_run.append(lib)
                continue
            names = ns["demangle"](demangler, sorted({f for _, _, f, _ in rows}))
            if names is None:
                not_run.append(lib)
                continue
            if out:
                for obj, sm, func, cols in rows:
                    out.writerow([os.path.basename(lib), obj, sm, cols.get("REG", 0), cols.get("STACK", 0),
                                  cols.get("LOCAL", 0), cols.get("SHARED", 0), names[func], func,
                                  0 if ns["vendored"](ns["kernel_key"](names[func])) else 1])
            elif a.print_baseline:
                for _, inst, sm, stack, local, _, _ in ns["find_violations"](rows, names)[2]:
                    old = found.setdefault(sm, {}).get(inst, (0, 0))
                    found[sm][inst] = (max(stack, old[0]), max(local, old[1]))
            else:
                archs_seen.update(sm for _, sm, _, _ in rows)
                built_by = None
                if any(sm in toolkits for _, sm, _, _ in rows):
                    built_by = ns["ptxas_versions"](cuobjdump, lib, getattr(rows, "images", None))
                    for (_, sm), vers in (built_by or {}).items():
                        built_seen.setdefault(sm, set()).update(vers)
                rc = max(rc, ns["check"](lib, rows, names, baseline, seen, a.verbose, toolkits, built_by, tk_seen))
        if not_run and (a.list or a.print_baseline):
            return 77
        if a.print_baseline:
            print(json.dumps({sm: {"measured_with": ns["toolkit_line"](cuobjdump),
                                   "instances": [{"name": n, "stack": s, "local": l, "reason": ns["KNOWN_REASON"]}
                                                 for n, (s, l) in sorted(per.items())]}
                              for sm, per in sorted(found.items())}, indent=2))
        elif not a.list:
            for sm in sorted(archs_seen & set(baseline)):
                print("check_cuda_spills: baseline %s: %d known violations seen, %d listed" % (sm, len(seen.get(sm, ())), len(baseline[sm])))
                for ver, per in sorted(toolkits.get(sm, {}).items()):
                    if ver in built_seen.get(sm, ()):
                        got = tk_seen.get((sm, ver), set())
                        print("check_cuda_spills: baseline %s ptxas %s: %d known violations seen, %d listed" % (sm, ver, len(got), len(per)))
                    else:
                        print("check_cuda_spills: baseline %s ptxas %s: not applied (this %s SASS was built by ptxas %s)" % (
                            sm, ver, sm, ", ".join(sorted(built_seen.get(sm, ()))) or "of no version read"))
        if not_run:
            print("check_cuda_spills: %d of %d libraries could not be checked: %s" % (len(not_run), len(a.library), ", ".join(not_run)))
            if rc:
                print("check_cuda_spills: FAIL (the violations above stand; the libraries not checked do not turn them into a skip)")
                return rc
            return 77
        return rc

    ns.update({
        "FORK_BASELINE_FILE": fork_baseline_file,
        "Rows": Rows,
        "_instances": _instances,
        "TOOLKIT_VERSION_RE": TOOLKIT_VERSION_RE,
        "NO_PTXAS_NOTE": NO_PTXAS_NOTE,
        "IMAGE_COUNT_DIFFERS": IMAGE_COUNT_DIFFERS,
        "toolkit_entries": toolkit_entries,
        "resource_usage": resource_usage,
        "load_toolkit_baselines": load_toolkit_baselines,
        "default_baseline": default_baseline,
        "default_toolkit_baselines": default_toolkit_baselines,
        "ptxas_versions": ptxas_versions,
        "check": check,
        "main": main,
    })
