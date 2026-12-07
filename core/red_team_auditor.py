"""Red Team Auditor for Ayara Agent Studio (Milestone 5).

Defensive security scanner for local repositories using Python AST, regex,
and bandit to detect secrets, eval/exec/pickle, path traversal, and SQLi/XSS.
Emits ``outputs/security_audit_report.json``.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path


class SecurityVisitor(ast.NodeVisitor):
    def __init__(self, filepath: str) -> None:
        self.filepath = filepath
        self.findings: list[dict] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            self.findings.append({
                "rule": "UNSAFE_EXEC_EVAL",
                "severity": "HIGH",
                "file": self.filepath,
                "line": node.lineno,
                "message": f"Forbidden builtin {node.func.id}() detected.",
            })
        if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
            if isinstance(node.func.value, ast.Name) and node.func.value.id in ("pickle", "cPickle"):
                self.findings.append({
                    "rule": "UNSAFE_PICKLE",
                    "severity": "HIGH",
                    "file": self.filepath,
                    "line": node.lineno,
                    "message": "Unsafe pickle.load() detected.",
                })


SECRET_PATTERNS = [
    re.compile(r"""(?:api[_-]?key|secret|password|token)\s*=\s*['"][a-zA-Z0-9_\-\.]{8,64}['"]""", re.IGNORECASE),
    re.compile(r"\b(sk-[a-zA-Z0-9]{20,}|AKIA[0-9A-Z]{16}|ghp_[a-zA-Z0-9]{36})\b"),
]

SQLI_XSS_PATTERNS = [
    re.compile(r"execute\s*\(\s*['\"].*?%s.*?['\"]\s*%", re.IGNORECASE),
    re.compile(r"execute\s*\(\s*f['\"].*?\{.*?\}", re.IGNORECASE),
    re.compile(r"innerHTML\s*=", re.IGNORECASE),
]

PATH_TRAVERSAL_PATTERNS = [
    re.compile(r"open\s*\([^)]*?\+\s*[a-zA-Z_]", re.IGNORECASE),
]


def audit_file(filepath: Path) -> list[dict]:
    findings = []
    try:
        content = filepath.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return findings

    try:
        tree = ast.parse(content, filename=str(filepath))
        visitor = SecurityVisitor(str(filepath))
        visitor.visit(tree)
        findings.extend(visitor.findings)
    except SyntaxError:
        pass

    lines = content.splitlines()
    for idx, line in enumerate(lines, start=1):
        for pat in SECRET_PATTERNS:
            if pat.search(line):
                findings.append({"rule": "HARDCODED_SECRET", "severity": "CRITICAL", "file": str(filepath), "line": idx, "message": "Potential hardcoded secret."})
        for pat in SQLI_XSS_PATTERNS:
            if pat.search(line):
                findings.append({"rule": "SQLI_OR_XSS_SINK", "severity": "HIGH", "file": str(filepath), "line": idx, "message": "Potential SQLi or XSS sink."})
        for pat in PATH_TRAVERSAL_PATTERNS:
            if pat.search(line):
                findings.append({"rule": "PATH_TRAVERSAL", "severity": "MEDIUM", "file": str(filepath), "line": idx, "message": "Potential path traversal."})
    return findings


def run_red_team_audit(target_root: str | Path = ".") -> dict:
    root = Path(target_root).resolve()
    python_files = [
        f for f in root.glob("**/*.py")
        if not any(p in f.parts for p in (".venv", "env", "__pycache__", ".pytest_cache", ".git"))
    ]

    all_findings = []
    for fp in python_files:
        all_findings.extend(audit_file(fp))

    bandit_findings = []
    try:
        res = subprocess.run(["bandit", "-r", str(root), "-f", "json", "-q"], capture_output=True, text=True, check=False)
        if res.stdout:
            for b in json.loads(res.stdout).get("results", []):
                bandit_findings.append({
                    "rule": f"BANDIT_{b.get('test_id', 'UNKNOWN')}",
                    "severity": b.get("issue_severity", "MEDIUM"),
                    "file": b.get("filename", ""),
                    "line": b.get("line_number", 0),
                    "message": b.get("issue_text", ""),
                })
    except Exception:
        pass

    combined = all_findings + bandit_findings
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_root": str(root),
        "total_files_scanned": len(python_files),
        "total_vulnerabilities": len(combined),
        "findings": combined,
    }

    outputs_dir = Path("outputs")
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "security_audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
