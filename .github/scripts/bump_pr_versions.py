"""Prepare versioned PR branches using trusted code from main, never PR code."""

from pathlib import Path
import json
import os
import re
import subprocess
import tempfile


VERSION_FILES = ("pyproject.toml", "we3nn/__init__.py")


def run(*args, cwd=None, check=True):
    return subprocess.run(args, cwd=cwd, check=check, text=True, capture_output=True)


def git(repo, *args, check=True):
    return run("git", "-c", "core.hooksPath=/dev/null", *args, cwd=repo, check=check)


def version_match(text, path):
    if path == "pyproject.toml":
        section = re.search(r"(?ms)^\[project\]\s*\n(.*?)(?=^\[|\Z)", text)
        if section is None:
            raise ValueError("pyproject.toml is missing [project]")
        matches = list(re.finditer(r'''(?m)^version\s*=\s*["'](\d+\.\d+\.\d+)["']\s*(?:#.*)?$''', section[1]))
        offset = section.start(1)
    else:
        matches = list(re.finditer(r'''(?m)^__version__\s*=\s*["'](\d+\.\d+\.\d+)["']\s*(?:#.*)?$''', text))
        offset = 0
    if len(matches) != 1:
        raise ValueError(f"{path} must declare exactly one major.minor.patch version")
    match = matches[0]
    return tuple(map(int, match[1].split("."))), (offset + match.start(1), offset + match.end(1))


def replace_version(text, path, version):
    _, (start, end) = version_match(text, path)
    return text[:start] + version + text[end:]


def read_version(repo, ref):
    versions = []
    for path in VERSION_FILES:
        mode = git(repo, "ls-tree", ref, "--", path).stdout.split()
        if not mode or mode[0] not in {"100644", "100755"}:
            raise ValueError(f"{path} must be a regular tracked file at {ref}")
        versions.append(version_match(git(repo, "show", f"{ref}:{path}").stdout, path)[0])
    if versions[0] != versions[1]:
        raise ValueError(f"package versions disagree at {ref}: {versions}")
    return versions[0]


def prepare_branch(repo, main_ref):
    """Merge main and bump the checked-out branch; never push or force-update.

    Resolve only conflicts that disappear when version numbers are removed.
    Other conflicts and inconsistent package metadata require human review.
    An explicitly chosen minor/major version greater than main is preserved.
    """
    current = read_version(repo, "HEAD")
    major, minor, patch = read_version(repo, main_ref)
    version = ".".join(map(str, max(current, (major, minor, patch + 1))))
    merged = git(repo, "merge", "--no-ff", "--no-commit", main_ref, check=False)
    conflicts = git(repo, "diff", "--name-only", "--diff-filter=U").stdout.splitlines()
    if merged.returncode and not conflicts:
        raise RuntimeError(merged.stderr)
    if set(conflicts) - set(VERSION_FILES):
        raise ValueError(f"non-version merge conflicts require review: {conflicts}")
    for path in conflicts:
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for stage in (2, 1, 3):  # ours, merge base, theirs
                text = git(repo, "show", f":{stage}:{path}").stdout
                normalized = replace_version(text, path, "0.0.0")
                file = Path(temporary) / str(stage)
                file.write_text(normalized)
                paths.append(str(file))
            result = run("git", "merge-file", "-p", *paths, check=False)
            if result.returncode:
                raise ValueError(f"non-version merge conflict in {path} requires review")
            (repo / path).write_text(replace_version(result.stdout, path, version))
    for path in VERSION_FILES:
        file = repo / path
        file.write_text(replace_version(file.read_text(), path, version))
    git(repo, "add", "--", *VERSION_FILES)
    changed = git(repo, "diff", "--cached", "--quiet", check=False).returncode != 0
    merging = git(repo, "rev-parse", "--verify", "MERGE_HEAD", check=False).returncode == 0
    if not changed and not merging:
        return False
    git(repo, "commit", "-m", f"chore: prepare version {version} for main")
    return True


def request_tests(branch, head):
    # Bot pushes can create PR runs awaiting manual approval. Only an
    # explicit dispatch satisfies this automation's CI request.
    existing = json.loads(run(
        "gh", "run", "list", "--repo", os.environ["GH_REPO"], "--workflow", "tests.yml",
        "--event", "workflow_dispatch", "--commit", head, "--limit", "1", "--json", "databaseId",
    ).stdout)
    if not existing:
        run("gh", "workflow", "run", "tests.yml", "--repo", os.environ["GH_REPO"], "--ref", branch)


def main():
    repo = Path(__file__).resolve().parents[2]
    # The workflow checks out main. Do not execute/install anything from PRs.
    git(repo, "config", "user.name", "github-actions[bot]")
    git(repo, "config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    prs = json.loads(run(
        "gh", "pr", "list", "--repo", os.environ["GH_REPO"], "--base", "main",
        "--state", "open", "--limit", "1000", "--json", "number,headRefName,isCrossRepository",
    ).stdout)
    failures = []
    for pr in prs:
        number, branch = pr["number"], pr["headRefName"]
        if pr["isCrossRepository"]:
            print(f"PR #{number}: fork is read-only; author must update its version before merging")
            continue
        try:
            git(repo, "check-ref-format", f"refs/heads/{branch}")
            for attempt in range(3):
                git(repo, "fetch", "origin", "main")
                git(repo, "fetch", "origin", f"refs/heads/{branch}")
                head = git(repo, "rev-parse", "FETCH_HEAD").stdout.strip()
                with tempfile.TemporaryDirectory() as temporary:
                    worktree = Path(temporary) / "branch"
                    git(repo, "worktree", "add", "--detach", str(worktree), head)
                    try:
                        if not prepare_branch(worktree, "origin/main"):
                            request_tests(branch, head)
                            print(f"PR #{number}: version already prepared")
                            break
                        pushed = git(worktree, "push", "origin", f"HEAD:refs/heads/{branch}", check=False)
                        if pushed.returncode:
                            if attempt == 2:
                                raise RuntimeError(pushed.stderr)
                            continue  # Refetch and recompute if the author updated the branch.
                        # GITHUB_TOKEN pushes do not trigger ordinary push/PR CI.
                        # Explicitly run the read-only test workflow on the new head.
                        request_tests(branch, git(worktree, "rev-parse", "HEAD").stdout.strip())
                        print(f"PR #{number}: version prepared; full CI requested")
                        break
                    finally:
                        git(repo, "worktree", "remove", "--force", str(worktree))
        except (ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            failures.append(number)
            print(f"PR #{number}: {error}")
    if failures:
        raise SystemExit(f"Version preparation requires attention for PRs: {failures}")


if __name__ == "__main__":
    main()
