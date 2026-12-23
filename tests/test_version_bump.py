"""Exercise the release automation in real disposable Git repositories."""

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/bump_pr_versions.py"
spec = importlib.util.spec_from_file_location("bump_pr_versions", SCRIPT)
bump = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bump)


def commit(repo, message):
    bump.git(repo, "add", ".")
    bump.git(repo, "commit", "-m", message)


def set_version(repo, version):
    for path in bump.VERSION_FILES:
        file = repo / path
        file.write_text(bump.replace_version(file.read_text(), path, version))


@pytest.fixture
def repo(tmp_path):
    bump.git(tmp_path, "init", "-b", "main")
    bump.git(tmp_path, "config", "user.name", "Test")
    bump.git(tmp_path, "config", "user.email", "test@example.invalid")
    (tmp_path / "we3nn").mkdir()
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "we3nn"\nversion = "0.5.0"\ndescription = "base"\n\n[tool.example]\nversion = "99.0.0"\n')
    (tmp_path / "we3nn/__init__.py").write_text('__version__ = "0.5.0"\nVALUE = "base"\n')
    commit(tmp_path, "base")
    bump.git(tmp_path, "switch", "-c", "feature")
    (tmp_path / "feature.txt").write_text("feature\n")
    commit(tmp_path, "feature")
    return tmp_path


def test_patch_bump_is_synchronized_and_idempotent(repo):
    assert bump.prepare_branch(repo, "main")
    assert bump.read_version(repo, "HEAD") == (0, 5, 1)
    assert bump.read_version(repo, "main") == (0, 5, 0)
    assert 'version = "99.0.0"' in (repo / "pyproject.toml").read_text()
    head = bump.git(repo, "rev-parse", "HEAD").stdout
    assert not bump.prepare_branch(repo, "main")
    assert bump.git(repo, "rev-parse", "HEAD").stdout == head


def test_refresh_after_another_pr_merges_preserves_both_sides(repo):
    assert bump.prepare_branch(repo, "main")
    bump.git(repo, "switch", "main")
    set_version(repo, "0.5.1")
    (repo / "another.txt").write_text("another feature\n")
    commit(repo, "another PR merged")
    bump.git(repo, "switch", "feature")
    assert bump.prepare_branch(repo, "main")
    assert bump.read_version(repo, "HEAD") == (0, 5, 2)
    assert (repo / "another.txt").exists() and (repo / "feature.txt").exists()
    assert bump.git(repo, "merge-base", "--is-ancestor", "main", "HEAD").returncode == 0


def test_resolves_only_version_conflicts(repo):
    assert bump.prepare_branch(repo, "main")
    bump.git(repo, "switch", "main")
    set_version(repo, "0.5.3")
    (repo / "main.txt").write_text("main changes")
    commit(repo, "multiple PRs merged")
    bump.git(repo, "switch", "feature")
    assert bump.prepare_branch(repo, "main")
    assert bump.read_version(repo, "HEAD") == (0, 5, 4)
    assert (repo / "feature.txt").exists() and (repo / "main.txt").exists()
    assert not bump.git(repo, "status", "--porcelain").stdout


@pytest.mark.parametrize("path", ["we3nn/__init__.py", "pyproject.toml", "conflict.txt"])
def test_rejects_non_version_conflicts(repo, path):
    if path == "conflict.txt":
        (repo / path).write_text('"base"\n')
        commit(repo, "common file")
        bump.git(repo, "switch", "main")
        bump.git(repo, "merge", "--ff-only", "feature")
        bump.git(repo, "switch", "feature")
    (repo / path).write_text((repo / path).read_text().replace('"base"', '"feature edit"'))
    commit(repo, "feature edit")
    bump.git(repo, "switch", "main")
    (repo / path).write_text((repo / path).read_text().replace('"base"', '"main edit"'))
    commit(repo, "main edit")
    bump.git(repo, "switch", "feature")
    with pytest.raises(ValueError, match="non-version merge conflict"):
        bump.prepare_branch(repo, "main")


def test_preserves_explicit_minor_version(repo):
    set_version(repo, "0.6.0")
    commit(repo, "explicit minor release")
    assert not bump.prepare_branch(repo, "main")
    assert bump.read_version(repo, "HEAD") == (0, 6, 0)


def test_mismatched_metadata_fails_without_modifications(repo):
    file = repo / "we3nn/__init__.py"
    file.write_text(file.read_text().replace("0.5.0", "0.6.0"))
    commit(repo, "bad metadata")
    head = bump.git(repo, "rev-parse", "HEAD").stdout
    with pytest.raises(ValueError, match="versions disagree"):
        bump.prepare_branch(repo, "main")
    assert bump.git(repo, "rev-parse", "HEAD").stdout == head
    assert not bump.git(repo, "status", "--porcelain").stdout


@pytest.mark.parametrize("text,path", [
    ('[project]\nversion = "0.5.0rc1"\n', "pyproject.toml"),
    ('[other]\nversion = "0.5.0"\n', "pyproject.toml"),
    ('__version__ = "0.5.0"\n__version__ = "0.6.0"\n', "we3nn/__init__.py"),
])
def test_invalid_versions_are_rejected(text, path):
    with pytest.raises(ValueError):
        bump.version_match(text, path)


def test_rejects_symlinked_version_files(repo, tmp_path):
    external = tmp_path / "outside.py"
    external.write_text('__version__ = "0.5.0"\n')
    file = repo / "we3nn/__init__.py"
    file.unlink()
    file.symlink_to(external)
    commit(repo, "symlinked metadata")
    with pytest.raises(ValueError, match="regular tracked file"):
        bump.prepare_branch(repo, "main")
    assert external.read_text() == '__version__ = "0.5.0"\n'


@pytest.mark.parametrize("already_dispatched", [False, True])
def test_ci_dispatch_ignores_pr_runs_awaiting_approval(monkeypatch, already_dispatched):
    from types import SimpleNamespace
    calls = []

    def fake_run(*args, **kwargs):
        calls.append(args)
        if args[:3] == ("gh", "run", "list"):
            # Unfiltered lists contain the approval-required PR run, which
            # must not suppress a separate automatic workflow dispatch.
            filtered = "--event" in args and args[args.index("--event") + 1] == "workflow_dispatch"
            found = already_dispatched if filtered else True
            return SimpleNamespace(stdout='[{"databaseId": 123}]' if found else '[]')
        return SimpleNamespace(stdout="")

    monkeypatch.setenv("GH_REPO", "example/project")
    monkeypatch.setattr(bump, "run", fake_run)
    bump.request_tests("feature", "abc123")
    dispatched = [args for args in calls if args[:3] == ("gh", "workflow", "run")]
    assert len(dispatched) == (0 if already_dispatched else 1)
