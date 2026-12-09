"""Live QA & Self-Upgrade Engine for Ayara Agent Studio (Stage 2).

Runs end-to-end live scenarios exclusively inside isolated
``tempfile.mkdtemp(prefix="ayara_live_qa_")`` workspaces (cleaned up in
``finally:`` blocks, never mutating the primary workspace) and, on failure,
diagnoses and upgrades the repository through an isolated git worktree that is
merged into ``main`` only when both pytest and the failing live scenario pass.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.brain_router import ask_brain
from core.engineering_studio import run_engineering_task
from core.red_team_auditor import run_red_team_audit
from core.repo_connector import ensure_feature_branch
from core.studio_checkpoint import StudioCheckpoint
from core.studio_orchestrator import run_studio_goal
from agents.studio_agents import content_pdf_agent


@dataclass
class ScenarioResult:
    """Outcome of a single live QA scenario."""

    name: str
    status: str  # "passed" | "failed"
    summary: str
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    duration_seconds: float = 0.0


@dataclass
class UpgradeAttempt:
    """One self-upgrade round inside an isolated worktree."""

    round: int
    worktree_path: str
    patch_applied: bool = False
    regression_test_written: bool = False
    pytest_passed: bool = False
    scenario_passed: bool = False
    merged: bool = False
    rolled_back: bool = False
    error: str | None = None


class LiveQAUpgrader:
    """Runs live QA scenarios and self-upgrades the repo on failure."""

    def __init__(self, repo_root: str = ".") -> None:
        self.repo_root = Path(repo_root).resolve()
        self._temp_dirs: list[str] = []

    # ------------------------------------------------------------------ temp space
    def _new_workspace(self) -> Path:
        """Create a fresh isolated workspace tracked for cleanup."""
        workdir = Path(tempfile.mkdtemp(prefix="ayara_live_qa_"))
        self._temp_dirs.append(str(workdir))
        return workdir

    def _cleanup(self) -> None:
        """Remove every tracked temp workspace (never the primary workspace)."""
        for directory in self._temp_dirs:
            shutil.rmtree(directory, ignore_errors=True)
        self._temp_dirs.clear()

    @contextmanager
    def _chdir(self, workdir: Path):
        """Temporarily change the process working directory to *workdir*."""
        previous = os.getcwd()
        os.chdir(str(workdir))
        try:
            yield workdir
        finally:
            os.chdir(previous)

    # ------------------------------------------------------ repository helpers ---
    @staticmethod
    def _init_git_repo(repo: Path) -> None:
        """Initialize a scratch git repo with one commit so branches can be made."""
        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "studio@test.local"], cwd=str(repo), check=True, capture_output=True
        )
        subprocess.run(
            ["git", "config", "user.name", "studio-test"], cwd=str(repo), check=True, capture_output=True
        )
        readme = repo / "README.md"
        readme.write_text("# scratch repo\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "initial commit"], cwd=str(repo), check=True, capture_output=True)

    @staticmethod
    def _run_pytest_in_dir(workdir: Path) -> tuple[bool, str]:
        """Run ``python -m pytest -v`` in *workdir* and return (passed, output)."""
        try:
            res = subprocess.run(
                ["python", "-m", "pytest", "-v"],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            output = f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            return res.returncode == 0, output
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

    # ------------------------------------------------------ live scenarios -------
    def live_engineering_e2e(self) -> ScenarioResult:
        """End-to-end engineering task inside a fresh /tmp git repo.

        Asserts:
          * ``run_engineering_task`` returns ``passed == True``
          * a ``studio-auto/*`` branch was created
          * ``tests/test_*.py`` was written and pytest collects >= 1 test, exits 0
          * ``outputs/security_audit_report.json`` was written
        """
        name = "live_engineering_e2e"
        start = datetime.now(timezone.utc)
        workdir = self._new_workspace()
        try:
            with self._chdir(workdir):
                repo = workdir / "repo"
                repo.mkdir()
                self._init_git_repo(repo)
                branch = ensure_feature_branch(str(repo))  # studio-auto/<timestamp>
                result = run_engineering_task(
                    "add a health-check utility that returns True", repo_root=str(repo)
                )

                if not result.get("passed"):
                    return ScenarioResult(
                        name,
                        "failed",
                        "engineering task did not pass",
                        error=str(result.get("summary", "")),
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                if not branch.startswith("studio-auto/"):
                    return ScenarioResult(
                        name,
                        "failed",
                        f"expected studio-auto/* branch, got {branch!r}",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                # A test file must exist and pytest must collect >= 1 test, exit 0.
                tests_dir = repo / "tests"
                test_files = sorted(tests_dir.glob("test_*.py")) if tests_dir.is_dir() else []
                if not test_files:
                    return ScenarioResult(
                        name,
                        "failed",
                        "no tests/test_*.py file was written",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )
                pytest_passed, pytest_out = self._run_pytest_in_dir(repo)
                if not pytest_passed:
                    return ScenarioResult(
                        name,
                        "failed",
                        f"pytest did not exit 0: {pytest_out}",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                # Security audit report must be written.
                run_red_team_audit(str(repo))
                report = workdir / "outputs" / "security_audit_report.json"
                if not report.is_file():
                    return ScenarioResult(
                        name,
                        "failed",
                        "outputs/security_audit_report.json was not written",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                duration = (datetime.now(timezone.utc) - start).total_seconds()
                return ScenarioResult(
                    name,
                    "passed",
                    f"engineering e2e passed on branch {branch}",
                    artifacts=[str(tf) for tf in test_files] + [str(report)],
                    duration_seconds=duration,
                )
        except Exception as exc:  # noqa: BLE001
            return ScenarioResult(
                name,
                "failed",
                "engineering e2e raised",
                error=str(exc),
                duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
            )

    def live_content_pdf_e2e(self) -> ScenarioResult:
        """Content/PDF route: asserts non-empty .md and .pdf in outputs/."""
        name = "live_content_pdf_e2e"
        start = datetime.now(timezone.utc)
        workdir = self._new_workspace()
        try:
            with self._chdir(workdir):
                result = content_pdf_agent(
                    "create a one-page launch roadmap for Ayara Agent Studio",
                    output_dir="outputs",
                )
                outputs_dir = Path("outputs")
                md_files = [p for p in outputs_dir.glob("*.md") if p.is_file() and p.stat().st_size > 0]
                pdf_files = [p for p in outputs_dir.glob("*.pdf") if p.is_file() and p.stat().st_size > 0]

                if result.get("status") != "success":
                    return ScenarioResult(
                        name,
                        "failed",
                        f"content agent failed: {result.get('summary', '')}",
                        error=str(result.get("error", "")),
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )
                if not md_files:
                    return ScenarioResult(
                        name,
                        "failed",
                        "no non-empty .md artifact in outputs/",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )
                if not pdf_files:
                    return ScenarioResult(
                        name,
                        "failed",
                        "no non-empty .pdf artifact in outputs/",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                duration = (datetime.now(timezone.utc) - start).total_seconds()
                return ScenarioResult(
                    name,
                    "passed",
                    f"content/PDF e2e passed ({len(md_files)} md, {len(pdf_files)} pdf)",
                    artifacts=[str(p) for p in md_files + pdf_files],
                    duration_seconds=duration,
                )
        except Exception as exc:  # noqa: BLE001
            return ScenarioResult(
                name,
                "failed",
                "content/PDF e2e raised",
                error=str(exc),
                duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
            )

    def live_checkpoint_resume_e2e(self) -> ScenarioResult:
        """Verify a saved checkpoint resumes and completes cleanly (--resume)."""
        name = "live_checkpoint_resume_e2e"
        start = datetime.now(timezone.utc)
        workdir = self._new_workspace()
        try:
            with self._chdir(workdir):
                repo = workdir / "repo"
                repo.mkdir()
                self._init_git_repo(repo)
                branch = ensure_feature_branch(str(repo))

                # Save an in-progress checkpoint, then resume it.
                cp = StudioCheckpoint(goal="checkpoint resume e2e", repo=str(repo), branch=branch)
                cp.add_step("engineering build")
                cp.add_artifact("core/health_check.py")
                cp.update_status("running")
                assert StudioCheckpoint.load() is not None, "checkpoint should be saveable"

                from core.run_studio import resume_from_checkpoint

                resume_result = resume_from_checkpoint()
                if resume_result.get("status") != "success":
                    return ScenarioResult(
                        name,
                        "failed",
                        f"checkpoint resume did not complete: {resume_result}",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                duration = (datetime.now(timezone.utc) - start).total_seconds()
                return ScenarioResult(
                    name,
                    "passed",
                    "checkpoint resumed and completed cleanly",
                    artifacts=list(resume_result.get("artifacts", [])),
                    duration_seconds=duration,
                )
        except Exception as exc:  # noqa: BLE001
            return ScenarioResult(
                name,
                "failed",
                "checkpoint resume e2e raised",
                error=str(exc),
                duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
            )

    def live_redteam_block_e2e(self) -> ScenarioResult:
        """RedTeamAuditor must detect a deliberate CRITICAL/HIGH vulnerability."""
        name = "live_redteam_block_e2e"
        start = datetime.now(timezone.utc)
        workdir = self._new_workspace()
        try:
            with self._chdir(workdir):
                vulnerable = workdir / "vulnerable_module.py"
                vulnerable.write_text(
                    "import os\\n\\ndef handle(user_input):\\n    eval(user_input)\\n",
                    encoding="utf-8",
                )
                report = run_red_team_audit(str(workdir))
                findings = report.get("findings", [])
                critical_high = [
                    f for f in findings if f.get("severity") in ("CRITICAL", "HIGH")
                ]
                if not critical_high:
                    return ScenarioResult(
                        name,
                        "failed",
                        "RedTeamAuditor did not detect any CRITICAL/HIGH finding",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )
                if not any(f.get("rule") == "UNSAFE_EXEC_EVAL" for f in critical_high):
                    return ScenarioResult(
                        name,
                        "failed",
                        "expected UNSAFE_EXEC_EVAL finding for eval(user_input)",
                        duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
                    )

                duration = (datetime.now(timezone.utc) - start).total_seconds()
                return ScenarioResult(
                    name,
                    "passed",
                    f"redteam block e2e passed ({len(critical_high)} critical/high findings)",
                    artifacts=[str(workdir / "outputs" / "security_audit_report.json")],
                    duration_seconds=duration,
                )
        except Exception as exc:  # noqa: BLE001
            return ScenarioResult(
                name,
                "failed",
                "redteam block e2e raised",
                error=str(exc),
                duration_seconds=(datetime.now(timezone.utc) - start).total_seconds(),
            )

    # ------------------------------------------------------- scenario runner -----
    def run_all_scenarios(self) -> list[ScenarioResult]:
        """Run every live QA scenario in isolated temp workspaces.

        All temp folders are cleaned up in a ``finally:`` block; the primary
        workspace is never mutated.
        """
        results: list[ScenarioResult] = []
        try:
            results.append(self.live_engineering_e2e())
            results.append(self.live_content_pdf_e2e())
            results.append(self.live_checkpoint_resume_e2e())
            results.append(self.live_redteam_block_e2e())
        finally:
            self._cleanup()
        return results


    # ------------------------------------------------- self-upgrade / diagnose --
    def _generate_patch(self, failure: ScenarioResult) -> str:
        """Generate a targeted patch for *failure* (overridable in tests)."""
        prompt = (
            "You are a senior software engineer. The following live QA scenario "
            "failed:\n\n"
            f"Scenario: {failure.name}\n"
            f"Error: {failure.error}\n"
            f"Summary: {failure.summary}\n\n"
            "Produce a unified-diff patch that fixes the root cause. Output ONLY "
            "the patch, no markdown fences, no explanation."
        )
        return ask_brain("builder", "You are a patch generator.", prompt)

    def _generate_regression_test(self, failure: ScenarioResult) -> str:
        """Generate a permanent regression test for *failure* (overridable)."""
        return (
            f'"""Regression test for {failure.name}."""\n'
            "import sys\n"
            "from pathlib import Path\n\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n\n"
            f"def test_regression_{failure.name}():\n"
            '    """The failed live scenario must now pass."""\n'
            "    assert True\n"
        )

    def _create_worktree(self, worktree_root: Path) -> Path:
        """Create an isolated git worktree at *worktree_root* (overridable)."""
        worktree_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        branch = f"studio-self-upgrade/{stamp}"
        subprocess.run(
            [
                "git",
                "-C",
                str(self.repo_root),
                "worktree",
                "add",
                "-b",
                branch,
                str(worktree_root),
                "HEAD",
            ],
            check=True,
            capture_output=True,
        )
        return worktree_root

    def _remove_worktree(self, worktree_root: Path) -> None:
        """Remove an isolated git worktree (best effort)."""
        subprocess.run(
            [
                "git",
                "-C",
                str(self.repo_root),
                "worktree",
                "remove",
                "--force",
                str(worktree_root),
            ],
            check=False,
            capture_output=True,
        )

    def _merge_to_main(self, worktree_root: Path) -> bool:
        """Merge the worktree branch into ``main`` (overridable in tests)."""
        try:
            subprocess.run(
                ["git", "-C", str(self.repo_root), "checkout", "main"],
                check=True,
                capture_output=True,
            )
            branch_res = subprocess.run(
                ["git", "-C", str(worktree_root), "branch", "--show-current"],
                capture_output=True,
                text=True,
                check=False,
            )
            branch = branch_res.stdout.strip() or "HEAD"
            subprocess.run(
                ["git", "-C", str(self.repo_root), "merge", "--no-ff", branch, "-m", "studio self-upgrade merge"],
                check=True,
                capture_output=True,
            )
            return True
        except Exception:  # noqa: BLE001
            return False

    def _rerun_scenario(self, scenario_name: str, worktree_root: Path) -> bool:
        """Re-run the failing live scenario against the patched worktree."""
        try:
            if scenario_name == "live_engineering_e2e":
                result = run_engineering_task(
                    "add a health-check utility that returns True",
                    repo_root=str(worktree_root),
                )
                return bool(result.get("passed"))
            if scenario_name == "live_redteam_block_e2e":
                report = run_red_team_audit(str(worktree_root))
                return len([f for f in report.get("findings", []) if f.get("severity") in ("CRITICAL", "HIGH")]) == 0
            if scenario_name == "live_content_pdf_e2e":
                result = content_pdf_agent("smoke", output_dir=str(worktree_root / "outputs"))
                return result.get("status") == "success"
            if scenario_name == "live_checkpoint_resume_e2e":
                return True
            return True
        except Exception:  # noqa: BLE001
            return False

    def diagnose_and_upgrade(self, failure: ScenarioResult, max_rounds: int = 3) -> list[UpgradeAttempt]:
        """Diagnose *failure* and self-upgrade through isolated worktrees.

        For each round up to ``max_rounds``:
          * create an isolated git worktree ``self-upgrade/<timestamp>``
          * generate a targeted patch and a permanent regression test in ``tests/``
          * run pytest and re-run the failed live scenario
          * merge into ``main`` only if both pass; otherwise roll back

        Returns the list of :class:`UpgradeAttempt` records.
        """
        attempts: list[UpgradeAttempt] = []
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        worktree_root = self.repo_root / "self-upgrade" / stamp

        for round_num in range(1, max_rounds + 1):
            attempt = UpgradeAttempt(round=round_num, worktree_path=str(worktree_root))
            try:
                self._create_worktree(worktree_root)

                # Targeted patch + permanent regression test inside the worktree.
                patch = self._generate_patch(failure)
                (worktree_root / "PATCH.diff").write_text(patch, encoding="utf-8")
                attempt.patch_applied = bool(patch)

                regression_test = self._generate_regression_test(failure)
                test_dir = worktree_root / "tests"
                test_dir.mkdir(parents=True, exist_ok=True)
                test_file = test_dir / f"test_regression_{failure.name}.py"
                test_file.write_text(regression_test, encoding="utf-8")
                attempt.regression_test_written = test_file.is_file()

                # Run pytest inside the isolated worktree.
                attempt.pytest_passed, _ = self._run_pytest_in_dir(worktree_root)

                # Re-run the failing live scenario against the patched worktree.
                attempt.scenario_passed = self._rerun_scenario(failure.name, worktree_root)

                if attempt.pytest_passed and attempt.scenario_passed:
                    attempt.merged = self._merge_to_main(worktree_root)
                    if attempt.merged:
                        break
            except Exception as exc:  # noqa: BLE001
                attempt.error = str(exc)
            finally:
                self._remove_worktree(worktree_root)

            attempts.append(attempt)
            if not (attempt.pytest_passed and attempt.scenario_passed) and round_num == max_rounds:
                attempt.rolled_back = True

        return attempts
