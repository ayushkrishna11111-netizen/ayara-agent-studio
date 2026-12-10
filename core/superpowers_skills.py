"""Load local Superpowers skill instructions (safe fallback when absent on disk).

Reads ``SKILL.md`` for named skills from the local Superpowers skill libraries
(``~/.cline/superpowers/skills/`` and ``~/.mcp-servers/superpower-mcp/skills/``).
Skills missing from disk are silently skipped so the studio degrades
gracefully instead of failing when Superpowers is not installed.
"""

from __future__ import annotations

from pathlib import Path

# Skills to load into the studio's code-generation and QA prompts.
SKILL_NAMES = ("writing-plans", "test-driven-development", "verification-before-completion")

# Candidate skill-library locations (first existing match wins per skill).
SKILL_DIRS = (
    Path.home() / ".cline" / "superpowers" / "skills",
    Path.home() / ".mcp-servers" / "superpower-mcp" / "skills",
)

# Cache so disk is read at most once per process.
_cache: dict[str, str] | None = None


def load_skill_instructions(names: tuple[str, ...] = SKILL_NAMES) -> dict[str, str]:
    """Return ``{skill_name: SKILL.md text}`` for skills present on disk.

    Missing skills are omitted (safe fallback). Results are cached after the
    first call so repeated loads do not hit the disk again.
    """
    global _cache
    if _cache is not None:
        return {name: _cache[name] for name in names if name in _cache}

    loaded: dict[str, str] = {}
    for name in names:
        text: str | None = None
        for base in SKILL_DIRS:
            candidate = base / name / "SKILL.md"
            if candidate.is_file():
                try:
                    text = candidate.read_text(encoding="utf-8")
                except OSError:
                    text = None
                if text:
                    break
        if text:
            loaded[name] = text
    _cache = loaded
    return {name: loaded[name] for name in names if name in loaded}


def format_skills_prompt(names: tuple[str, ...] = SKILL_NAMES) -> str:
    """Return a single prompt block concatenating the loaded skill instructions.

    Returns an empty string when no skills are available on disk.
    """
    instructions = load_skill_instructions(names)
    if not instructions:
        return ""
    blocks: list[str] = []
    for name in names:
        text = instructions.get(name)
        if not text:
            continue
        blocks.append(
            f"\n===== Superpowers skill: {name} =====\n{text.strip()}\n"
        )
    return "\n".join(blocks)
