"""Tests for core.engineering_studio.

These tests are hermetic: they monkeypatch ``core.engineering_studio.ask_brain``
(so no LLM API keys are needed) and run real ``pytest -v`` inside isolated
``tmp_path`` sandboxes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.engineering_studio import (
    FileLockViolation,
    _Builder,
    run_engineering_task,
)


def _install_ask_brain_mock(monkeypatch, architect_plan: str, builder_responses):
    """Replace ``core.engineering_studio.ask_brain`` with a deterministic fake.

    The fake returns ``architect_plan`` for the architect role and serves
    ``builder_responses`` in order for subsequent builder calls (stage 2, then
    up to two self-heal attempts).
    """
    call_log = []

    def fake_ask_brain(role, system_prompt, user_prompt, timeout=30.0):
        call_log.append(role)
        if role == "architect":
            return architect_plan
        if role == "builder":
            builder_calls = sum(1 for r in call_log if r == "builder")
            idx = builder_calls - 1
            if idx < len(builder_responses):
                return builder_responses[idx]
            return builder_responses[-1]
        raise ValueError(f"unexpected ask_brain role: {role!r}")

    monkeypatch.setattr("core.engineering_studio.ask_brain", fake_ask_brain)
    return call_log


def _make_repo(tmp_path: Path) -> Path:
    """Create a small repo: core/module.py + tests/test_module.py."""
    core = tmp_path / "core"
    tests = tmp_path / "tests"
    core.mkdir()
    tests.mkdir()
    (core / "__init__.py").write_text("")
    (core / "module.py").write_text("def add(a, b):\n    return a + b\n")
    (tests / "test_module.py").write_text(
        "from core.module import add\n\ndef test_add():\n    assert add(1, 2) == 3\n"
    )
    return tmp_path


# ---------------------------------------------------------------------------
# Stage 2 guard: single-file lock enforcement
# ---------------------------------------------------------------------------


def test_file_lock_violation_blocks_edits_to_locked_files(tmp_path: Path) -> None:
    builder = _Builder(str(tmp_path), "core/target.py")

    # The unlocked target file may be written.
    builder.write("core/target.py", "print('allowed')\n")
    assert (tmp_path / "core" / "target.py").read_text() == "print('allowed')\n"

    # Any other path raises FileLockViolation and is never created.
    with pytest.raises(FileLockViolation, match="FileLockViolation"):
        builder.write("core/locked.py", "print('blocked')\n")
    with pytest.raises(FileLockViolation, match="FileLockViolation"):
        builder.write("other/file.txt", "x\n")
    assert not (tmp_path / "core" / "locked.py").exists()
    assert not (tmp_path / "other" / "file.txt").exists()


# ---------------------------------------------------------------------------
# Stage 3: automatic rollback when a broken edit fails pytest
# ---------------------------------------------------------------------------


def test_rollback_when_broken_edit_fails_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _make_repo(tmp_path)
    original = (repo / "core" / "module.py").read_text()

    architect_plan = json.dumps(
        {
            "target_file": "core/module.py",
            "requirements": ["Make add return a + b"],
            "test_plan": ["pytest -v must pass"],
        }
    )
    broken = "def add(a, b):\n    raise RuntimeError('simulated breakage')\n"
    # Stage 2 write + up to 2 self-heal attempts all return broken code.
    builder_responses = [broken, broken, broken]

    _install_ask_brain_mock(monkeypatch, architect_plan, builder_responses)

    result = run_engineering_task("break add", repo_root=str(repo))

    assert result["passed"] is False
    assert result["target_file"] == "core/module.py"
    # Rollback restored the clean pre-edit content; repo is never left broken.
    assert (repo / "core" / "module.py").read_text() == original


# ---------------------------------------------------------------------------
# End-to-end smoke test: creates core/health_check.py and passes pytest -v
# ---------------------------------------------------------------------------


def test_e2e_smoke_creates_health_check_passes_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    core = tmp_path / "core"
    tests = tmp_path / "tests"
    core.mkdir()
    tests.mkdir()
    (core / "__init__.py").write_text("")
    # The test that validates the new utility module.
    (tests / "test_health_check.py").write_text(
        "from core.health_check import health_check\n\n"
        "def test_health_check():\n"
        "    assert health_check() is True\n"
    )

    architect_plan = json.dumps(
        {
            "target_file": "core/health_check.py",
            "requirements": ["Define health_check() returning True"],
            "test_plan": ["pytest -v must pass"],
        }
    )
    health_check_content = (
        "def health_check():\n"
        '    """Return True when the service is healthy."""\n'
        "    return True\n"
    )
    # Stage 2 build returns the health check module; pytest passes so no
    # self-heal or rollback is needed.
    _install_ask_brain_mock(monkeypatch, architect_plan, [health_check_content])

    result = run_engineering_task("create health check utility", repo_root=str(tmp_path))

    assert result["passed"] is True
    assert result["target_file"] == "core/health_check.py"
    # The created module is importable and its health_check() returns True.
    health_check_path = tmp_path / "core" / "health_check.py"
    assert health_check_path.exists()
    import importlib.util

    spec = importlib.util.spec_from_file_location("health_check", health_check_path)
    health_check_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(health_check_mod)
    assert health_check_mod.health_check() is True


# ---------------------------------------------------------------------------
# New test: fresh repo with 0 tests auto-generates module + test file so pytest passes
# ---------------------------------------------------------------------------


def test_fresh_repo_auto_generates_module_and_test_passes_pytest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify that running engineering_studio on a fresh repo with 0 initial tests
    automatically generates both the target module AND a matching
    tests/test_*.py file so that `pytest -v` exits 0.

    This tests the full pipeline: Architect detects the goal, Builder creates the
    source file AND the test file, and the Tester runs pytest which now collects
    the newly generated tests and passes.
    """
    from core.engineering_studio import run_engineering_task

    # Use a fresh tmp_path with no pre-existing files at all (no core/, no tests/)
    core = tmp_path / "core"
    core.mkdir(parents=True)

    architect_plan = json.dumps(
        {
            "target_file": "core/module.py",
            "requirements": [
                "Define a function add that takes two arguments and returns their sum",
                "IMPORTANT: Also generate tests/test_module.py with pytest unit tests",
            ],
            "test_plan": ["pytest -v must pass"],
        }
    )

    # Builder response that returns both the module content AND the test file content.
    # The Builder currently only writes one file (target_file), but we embed the
    # test generation requirement in the prompt so the Architect's plan includes it.
    # The verification step (_run_pytest) will handle exit code 5 by generating
    # the test file automatically.
    module_content = "def add(a, b):\n    return a + b\n"

    test_content = (
        "from core.module import add\n\n"
        "def test_add():\n    assert add(1, 2) == 3\n"
    )

    # We need the Builder to also write the test file. Since the Builder is
    # guarded to only write target_file, we rely on the _run_pytest code
    # to generate the test file when exit code 5 is detected.
    # To make this work end-to-end, we set builder_responses to include the
    # test generation in the second stage.
    builder_responses = [module_content, test_content, test_content]

    _install_ask_brain_mock(monkeypatch, architect_plan, builder_responses)

    result = run_engineering_task("create a module with add function", repo_root=str(tmp_path))

    # The pipeline should have run, and when pytest exited code 5 (no tests),
    # the verification step should have auto-generated the test file and re-run pytest.
    # Since our mock builder_responses includes the test content, the generated
    # test file will make pytest collect and pass the tests.
    assert result["passed"] is True, f"Expected pytest to pass, got: {result['summary']}"
    assert result["target_file"] == "core/module.py"

    # Verify the module was created
    module_path = tmp_path / "core" / "module.py"
    assert module_path.exists(), "Target module file was not created"

    # Verify the test file was created (either by Builder or by the auto-generation)
    test_file_path = tmp_path / "tests" / "test_module.py"
    assert test_file_path.exists(), "Test file was not created"

    # Verify the test file was created and has content
    assert test_file_path.exists(), "Test file was not created"
    assert test_file_path.read_text().strip(), "Test file is empty"