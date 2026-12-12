#!/usr/bin/env python3
"""Manage and verify Strata8GB fork patches against upstream Niko1221/Strata.

Subcommands:
  python3 tools/fork_sync.py init-upstream   Configure the `upstream` remote and local merge drivers.
  python3 tools/fork_sync.py check           Verify FORK_PATCHES.md against `git diff` from the pinned upstream commit.
  python3 tools/fork_sync.py sync            Fetch upstream/main, replay fork commits onto the new base, and reapply deletions.

Standard library only. Exit 0 when clean, 1 on any problem.
"""
import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MANIFEST_NAME = "FORK_PATCHES.md"
DEFAULT_UPSTREAM_URL = "https://github.com/Niko1221/Strata.git"
DEFAULT_REMOTE = "upstream"
DEFAULT_BRANCH = "main"
BEGIN, END = "<!-- fork-patches:begin -->", "<!-- fork-patches:end -->"
VALID_POLICIES = {"patch", "delete"}
VALID_STATUSES = {"A", "M", "D"}


def run_git(root, args, check=False, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged_env,
    )
    if check and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError("git %s failed (exit %d): %s" % (" ".join(args), proc.returncode, msg))
    return proc


def parse_manifest(manifest_path):
    if not os.path.isfile(manifest_path):
        raise ValueError("%s is missing" % manifest_path)
    with open(manifest_path, encoding="utf-8") as f:
        text = f.read()
    if BEGIN not in text or END not in text:
        raise ValueError("%s: missing %s / %s block" % (MANIFEST_NAME, BEGIN, END))
    pin_m = re.search(r"^pin:\s*([0-9a-f]{40})\s*$", text, re.M)
    if not pin_m:
        raise ValueError("%s: missing 40-character `pin:` commit SHA" % MANIFEST_NAME)
    up_m = re.search(r"^upstream:\s*(\S+)\s*$", text, re.M)
    upstream_url = up_m.group(1) if up_m else DEFAULT_UPSTREAM_URL

    block = text.split(BEGIN, 1)[1].split(END, 1)[0]
    entries = []
    seen = set()
    for lineno, raw in enumerate(block.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("```") or line.startswith("#"):
            continue
        parts = line.split(None, 3)
        if len(parts) < 4:
            raise ValueError("%s: malformed manifest row %d: %r" % (MANIFEST_NAME, lineno, line))
        policy, status, patch_id, rel = parts[0], parts[1], parts[2], parts[3].strip()
        if policy not in VALID_POLICIES:
            raise ValueError("%s: unknown policy %r for %s" % (MANIFEST_NAME, policy, rel))
        if status not in VALID_STATUSES:
            raise ValueError("%s: unknown status %r for %s" % (MANIFEST_NAME, status, rel))
        if policy == "delete" and status != "D":
            raise ValueError("%s: `delete` policy requires status `D` for %s" % (MANIFEST_NAME, rel))
        if policy == "patch" and status == "D":
            raise ValueError("%s: `patch` policy cannot use status `D` for %s" % (MANIFEST_NAME, rel))
        if rel in seen:
            raise ValueError("%s: duplicate manifest path %s" % (MANIFEST_NAME, rel))
        seen.add(rel)
        entries.append((policy, status, patch_id, rel))
    return {"pin": pin_m.group(1), "upstream": upstream_url, "entries": entries}


def update_manifest_pin(manifest_path, old_pin, new_pin):
    with open(manifest_path, encoding="utf-8") as f:
        text = f.read()
    updated, count = re.subn(
        r"^pin:\s*%s\s*$" % re.escape(old_pin),
        "pin: %s" % new_pin,
        text,
        count=1,
        flags=re.M,
    )
    if count != 1:
        raise ValueError("could not update `pin: %s` in %s" % (old_pin, manifest_path))
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(updated)


def git_diff_from_pin(root, pin, committed_only=False):
    args = ["diff", "--name-status", "--no-renames", "%s..HEAD" % pin] if committed_only else ["diff", "--name-status", "--no-renames", pin]
    proc = run_git(root, args, check=True)
    diff = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        status_raw, rel = line.split("\t", 1)
        diff[rel] = status_raw[0]
    return diff


def verify_manifest(root, committed_only=False):
    manifest_path = os.path.join(root, MANIFEST_NAME)
    try:
        manifest = parse_manifest(manifest_path)
    except ValueError as exc:
        return [str(exc)], None

    pin = manifest["pin"]
    if run_git(root, ["cat-file", "-e", "%s^{commit}" % pin]).returncode != 0:
        return ["pinned upstream commit %s is not present in local git history" % pin], manifest

    try:
        actual = git_diff_from_pin(root, pin, committed_only=committed_only)
    except RuntimeError as exc:
        return [str(exc)], manifest

    problems = []
    manifest_map = {rel: (policy, status, patch_id) for policy, status, patch_id, rel in manifest["entries"]}

    for rel, g_status in sorted(actual.items()):
        if rel not in manifest_map:
            problems.append("unlisted diverged file: %s %s" % (g_status, rel))
            continue
        policy, m_status, _ = manifest_map[rel]
        if g_status != m_status:
            problems.append(
                "status mismatch for %s: manifest has %s (%s), git has %s"
                % (rel, m_status, policy, g_status)
            )

    for rel, (policy, m_status, _) in sorted(manifest_map.items()):
        if rel not in actual:
            problems.append("listed in %s but unchanged from pin: %s %s %s" % (MANIFEST_NAME, policy, m_status, rel))

    return problems, manifest


def cmd_init_upstream(args):
    root = os.path.abspath(args.root)
    manifest_path = os.path.join(root, MANIFEST_NAME)
    url = args.url
    if not url:
        if os.path.isfile(manifest_path):
            try:
                url = parse_manifest(manifest_path)["upstream"]
            except ValueError:
                url = DEFAULT_UPSTREAM_URL
        else:
            url = DEFAULT_UPSTREAM_URL

    existing = run_git(root, ["remote", "get-url", args.remote])
    if existing.returncode == 0:
        run_git(root, ["remote", "set-url", args.remote, url], check=True)
        remote_action = "updated"
    else:
        run_git(root, ["remote", "add", args.remote, url], check=True)
        remote_action = "added"

    drivers = (
        ("fork-ours", "Keep Strata8GB fork version during upstream sync", "true"),
        ("fork-delete", "Keep upstream file deleted in Strata8GB fork", "rm -f %A"),
    )
    for name, desc, driver_cmd in drivers:
        run_git(root, ["config", "--local", "merge.%s.name" % name, desc], check=True)
        run_git(root, ["config", "--local", "merge.%s.driver" % name, driver_cmd], check=True)

    print("fork_sync: %s remote `%s` -> %s" % (remote_action, args.remote, url))
    print("fork_sync: registered local merge drivers `fork-ours` and `fork-delete`")
    return 0


def cmd_check(args):
    root = os.path.abspath(args.root)
    problems, manifest = verify_manifest(root, committed_only=args.committed)
    for p in problems:
        print("fork_sync: " + p)
    if problems:
        print("fork_sync: %d problem(s)" % len(problems))
        return 1
    n_patch = sum(1 for policy, _, _, _ in manifest["entries"] if policy == "patch")
    n_delete = sum(1 for policy, _, _, _ in manifest["entries"] if policy == "delete")
    print(
        "fork_sync: ok - pin %s, %d paths (%d patch, %d delete)"
        % (manifest["pin"][:9], len(manifest["entries"]), n_patch, n_delete)
    )
    return 0


def unmerged_paths(root):
    proc = run_git(root, ["diff", "--name-only", "--diff-filter=U"], check=True)
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def rebase_in_progress(root):
    git_dir = run_git(root, ["rev-parse", "--git-dir"], check=True).stdout.strip()
    if not os.path.isabs(git_dir):
        git_dir = os.path.join(root, git_dir)
    return os.path.isdir(os.path.join(git_dir, "rebase-merge")) or os.path.isdir(os.path.join(git_dir, "rebase-apply"))


def cmd_sync(args):
    root = os.path.abspath(args.root)
    manifest_path = os.path.join(root, MANIFEST_NAME)

    if not args.dry_run:
        status = run_git(root, ["status", "--porcelain"], check=True).stdout.strip()
        if status:
            print("fork_sync: working tree is not clean; commit or stash changes before syncing")
            return 1

    problems, manifest = verify_manifest(root, committed_only=args.dry_run)
    if problems:
        for p in problems:
            print("fork_sync: " + p)
        print("fork_sync: fix FORK_PATCHES.md drift before running sync")
        return 1

    old_pin = manifest["pin"]
    delete_paths = sorted(rel for policy, _, _, rel in manifest["entries"] if policy == "delete")
    delete_set = set(delete_paths)

    if not args.no_fetch:
        if run_git(root, ["remote", "get-url", args.remote]).returncode != 0:
            print("fork_sync: remote `%s` is not configured; run `python3 tools/fork_sync.py init-upstream` first" % args.remote)
            return 1
        print("fork_sync: fetching %s/%s..." % (args.remote, args.branch))
        proc = run_git(root, ["fetch", args.remote, args.branch])
        if proc.returncode != 0:
            print("fork_sync: git fetch failed: %s" % (proc.stderr or proc.stdout).strip())
            return 1

    target_ref = args.target or ("%s/%s" % (args.remote, args.branch))
    rev = run_git(root, ["rev-parse", "--verify", "%s^{commit}" % target_ref])
    if rev.returncode != 0:
        print("fork_sync: could not resolve target ref %r" % target_ref)
        return 1
    new_pin = rev.stdout.strip()

    commits = [
        line.strip()
        for line in run_git(root, ["rev-list", "--reverse", "--no-merges", "%s..HEAD" % old_pin], check=True).stdout.splitlines()
        if line.strip()
    ]

    if new_pin == old_pin:
        print("fork_sync: already synced to upstream pin %s" % old_pin[:9])
        return 0

    if args.dry_run:
        print("fork_sync: dry-run %s -> %s (%s)" % (old_pin[:9], new_pin[:9], target_ref))
        print("fork_sync: %d fork commit(s) to replay, %d delete-policy path(s) to enforce" % (len(commits), len(delete_paths)))
        return 0

    print("fork_sync: rebasing %d commit(s) from %s onto %s (%s)..." % (len(commits), old_pin[:9], new_pin[:9], target_ref))
    rebase = run_git(root, ["rebase", "--onto", new_pin, old_pin], env={"GIT_EDITOR": "true"})
    auto_deleted = []
    while rebase.returncode != 0:
        if not rebase_in_progress(root):
            print("fork_sync: rebase failed: %s" % (rebase.stderr or rebase.stdout).strip())
            return 1
        conflicts = unmerged_paths(root)
        if conflicts and all(path in delete_set for path in conflicts):
            run_git(root, ["rm", "-f", "--", *conflicts], check=True)
            auto_deleted.extend(conflicts)
            rebase = run_git(root, ["rebase", "--continue"], env={"GIT_EDITOR": "true"})
            continue
        print("fork_sync: rebase paused on non-delete conflict(s):")
        for c in conflicts:
            print("  - " + c)
        print("fork_sync: resolve conflicts, run `git rebase --continue`, then update `pin:` in FORK_PATCHES.md to %s" % new_pin)
        return 1

    reapplied = []
    for rel in delete_paths:
        if os.path.exists(os.path.join(root, rel)):
            run_git(root, ["rm", "-f", "--ignore-unmatch", "--", rel], check=True)
            reapplied.append(rel)

    if reapplied:
        run_git(
            root,
            ["commit", "-m", "[Other] Reapply Strata8GB workflow deletions after upstream sync"],
            check=True,
        )

    update_manifest_pin(manifest_path, old_pin, new_pin)
    run_git(root, ["add", MANIFEST_NAME], check=True)
    run_git(
        root,
        ["commit", "-m", "[Other] Update FORK_PATCHES.md upstream pin to %s" % new_pin[:9]],
        check=True,
    )

    print("fork_sync: synced %s -> %s (%d fork commit(s) replayed)" % (old_pin[:9], new_pin[:9], len(commits)))
    if auto_deleted:
        print("fork_sync: auto-resolved %d delete-policy conflict(s)" % len(auto_deleted))
    if reapplied:
        print("fork_sync: reapplied %d delete-policy deletion(s)" % len(reapplied))

    post_problems, _ = verify_manifest(root)
    if post_problems:
        print("fork_sync: post-sync manifest check reported %d item(s) to review:" % len(post_problems))
        for p in post_problems:
            print("  - " + p)
        return 1

    print("fork_sync: post-sync manifest check passed")
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description="Strata8GB fork patch manifest and upstream sync tool")
    ap.add_argument("--root", default=ROOT, help="repository root directory (default: auto-detected)")
    sub = ap.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-upstream", help="configure upstream remote and local merge drivers")
    p_init.add_argument("--remote", default=DEFAULT_REMOTE, help="remote name (default: upstream)")
    p_init.add_argument("--url", help="upstream repository URL (default: from FORK_PATCHES.md)")
    p_init.set_defaults(func=cmd_init_upstream)

    p_check = sub.add_parser("check", help="verify FORK_PATCHES.md against git diff from the pinned upstream commit")
    p_check.add_argument("--committed", action="store_true", help="compare pin..HEAD instead of working tree")
    p_check.set_defaults(func=cmd_check)

    p_sync = sub.add_parser("sync", help="fetch upstream/main and replay fork commits onto the new base")
    p_sync.add_argument("--remote", default=DEFAULT_REMOTE, help="upstream remote name (default: upstream)")
    p_sync.add_argument("--branch", default=DEFAULT_BRANCH, help="upstream branch name (default: main)")
    p_sync.add_argument("--target", help="explicit target commit or ref to rebase onto (overrides <remote>/<branch>)")
    p_sync.add_argument("--no-fetch", action="store_true", help="skip `git fetch` before rebasing")
    p_sync.add_argument("--dry-run", action="store_true", help="report sync plan without modifying the repository")
    p_sync.set_defaults(func=cmd_sync)

    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
