"""Specialized agents for the Ayara Agent Studio Master Orchestrator.

Each agent generates content via :func:`core.brain_router.ask_brain` and
persists its artifacts under ``output_dir`` (default ``outputs/``). Every
agent returns a dict with keys ``status``, ``summary`` and ``artifacts``
(a list of generated file paths).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

from fpdf import FPDF

from core.brain_router import ask_brain


# Common unicode -> ASCII/latin-1 fallbacks so the fpdf2 core fonts never
# choke on smart quotes, em dashes, bullets, etc.
_UNICODE_TO_LATIN1: Dict[str, str] = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2013": "-",
    "\u2014": "-",
    "\u2010": "-",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
}


def _slugify(task: str, max_len: int = 60) -> str:
    """Turn a task description into a safe output file name stem."""
    slug = re.sub(r"[^a-z0-9]+", "-", task.lower()).strip("-")
    return slug[:max_len].rstrip("-") or "studio-output"


def _ensure_output_dir(output_dir: str | Path) -> Path:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _to_latin1(text: str) -> str:
    """Best-effort conversion to Latin-1 for fpdf2 core fonts."""
    for uni, ascii_ in _UNICODE_TO_LATIN1.items():
        text = text.replace(uni, ascii_)
    return text.encode("latin-1", errors="ignore").decode("latin-1")


def _write_pdf(markdown_text: str, pdf_path: Path) -> None:
    """Write a formatted PDF from Markdown text using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    for raw_line in markdown_text.splitlines():
        line = _to_latin1(raw_line)
        if not line.strip():
            pdf.ln(4)
            continue
        if line.startswith("# "):
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 10, line[2:])
            pdf.ln(2)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.multi_cell(0, 8, line[3:])
            pdf.ln(2)
        elif line.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, line[4:])
            pdf.ln(2)
        elif line.startswith(("- ", "\u2022 ")):
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 7, "- " + line[2:])
        else:
            pdf.set_font("Helvetica", size=11)
            pdf.multi_cell(0, 7, line)
        pdf.set_x(pdf.l_margin)
    pdf.output(str(pdf_path))


def _split_sections(text: str) -> Dict[str, str]:
    """Split Markdown into {heading_lowercase: body} sections."""
    sections: Dict[str, str] = {}
    current = "body"
    buf: List[str] = []
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s+\S", line):
            if buf:
                sections[current] = "\n".join(buf).strip()
                buf = []
            current = re.sub(r"^#{1,6}\s+", "", line).strip().lower()
        else:
            buf.append(line)
    if buf:
        sections[current] = "\n".join(buf).strip()
    return {key: value for key, value in sections.items() if value}


def _pick_section(sections: Dict[str, str], candidates: List[str]) -> str:
    for key, value in sections.items():
        for candidate in candidates:
            if candidate in key:
                return value
    return ""


# ---------------------------------------------------------------------------
# Agent: content_pdf_agent
# ---------------------------------------------------------------------------

CONTENT_PDF_SYSTEM_PROMPT = (
    "You are an expert technical writer and editor. Produce a "
    "comprehensive, well-structured Markdown report or guide with a title, "
    "headings, paragraphs, and bullet points. Output ONLY the Markdown "
    "document -- no preamble, no fenced code blocks, no commentary."
)


def content_pdf_agent(task: str, output_dir: str = "outputs") -> Dict[str, Any]:
    """Generate a structured report/guide as ``.md`` and formatted ``.pdf``.

    Returns a dict with ``status``, ``summary`` and ``artifacts`` holding the
    generated file paths.
    """
    out_dir = _ensure_output_dir(output_dir)
    base = _slugify(task)
    md_path = out_dir / f"{base}.md"
    pdf_path = out_dir / f"{base}.pdf"

    user_prompt = (
        f"Task: {task}\n\n"
        "Write a comprehensive, well-structured Markdown report or guide on "
        "the task above, suitable for export to PDF. Use a title, headings, "
        "paragraphs, and bullet points. Output ONLY the Markdown document."
    )
    markdown = ask_brain("content", CONTENT_PDF_SYSTEM_PROMPT, user_prompt)

    md_path.write_text(markdown, encoding="utf-8")
    _write_pdf(markdown, pdf_path)

    return {
        "status": "success",
        "summary": f"Content report generated for: {task}",
        "artifacts": [str(md_path.resolve()), str(pdf_path.resolve())],
    }


# ---------------------------------------------------------------------------
# Agent: video_creator_agent
# ---------------------------------------------------------------------------

VIDEO_SYSTEM_PROMPT = (
    "You are an expert video producer, scriptwriter, and director. Produce a "
    "complete video production package in Markdown. Output ONLY the Markdown "
    "document -- no preamble, no fenced code blocks, no commentary."
)


def video_creator_agent(task: str, output_dir: str = "outputs") -> Dict[str, Any]:
    """Generate a scene-by-scene video script, visual prompts, and voiceover.

    Returns a dict with ``status``, ``summary`` and ``artifacts`` holding the
    generated file paths.
    """
    out_dir = _ensure_output_dir(output_dir)
    base = _slugify(task)

    user_prompt = (
        f"Task: {task}\n\n"
        "Produce a complete video production package in Markdown with exactly "
        "these sections:\n"
        "## Video Script -- scene-by-scene breakdown with setting, action, "
        "dialogue and duration per scene.\n"
        "## Visual Prompts -- image/video generation prompts per scene "
        "(style, camera, lighting, composition).\n"
        "## Voiceover Narration -- full narration script mapped to scenes, "
        "with tone and pacing notes.\n"
        "Output ONLY the Markdown document."
    )
    content = ask_brain("content", VIDEO_SYSTEM_PROMPT, user_prompt)
    sections = _split_sections(content)

    script = _pick_section(sections, ["video script"]) or content
    prompts = _pick_section(sections, ["visual prompts"]) or script
    voiceover = _pick_section(sections, ["voiceover narration"]) or script

    script_path = out_dir / f"{base}_video_script.md"
    prompts_path = out_dir / f"{base}_visual_prompts.md"
    voiceover_path = out_dir / f"{base}_voiceover.md"
    script_path.write_text(f"# Video Script\n\n{script}\n", encoding="utf-8")
    prompts_path.write_text(f"# Visual Prompts\n\n{prompts}\n", encoding="utf-8")
    voiceover_path.write_text(f"# Voiceover Narration\n\n{voiceover}\n", encoding="utf-8")

    return {
        "status": "success",
        "summary": f"Video production package generated for: {task}",
        "artifacts": [
            str(script_path.resolve()),
            str(prompts_path.resolve()),
            str(voiceover_path.resolve()),
        ],
    }



# ---------------------------------------------------------------------------
# Agent: operations_entrepreneur_agent
# ---------------------------------------------------------------------------

OPERATIONS_SYSTEM_PROMPT = (
    "You are an expert operations strategist, entrepreneur, and copywriter. "
    "Produce an actionable business/growth operations package in Markdown. "
    "Output ONLY the Markdown document -- no preamble, no fenced code blocks, "
    "no commentary."
)


def operations_entrepreneur_agent(task: str, output_dir: str = "outputs") -> Dict[str, Any]:
    """Produce a business/growth plan and ready-to-send outreach drafts.

    Returns a dict with ``status``, ``summary`` and ``artifacts`` holding the
    generated file paths.
    """
    out_dir = _ensure_output_dir(output_dir)
    base = _slugify(task)

    user_prompt = (
        f"Task: {task}\n\n"
        "Produce an actionable business/growth operations package in Markdown "
        "with exactly these sections:\n"
        "## Business/Growth Plan -- objectives, strategy, tactics, timeline, "
        "KPIs, resources, and risks.\n"
        "## Outreach Drafts -- ready-to-send email/outreach drafts with "
        "subject lines and body copy.\n"
        "Output ONLY the Markdown document."
    )
    content = ask_brain("content", OPERATIONS_SYSTEM_PROMPT, user_prompt)
    sections = _split_sections(content)

    plan = _pick_section(sections, ["business/growth plan", "growth plan"]) or content
    outreach = _pick_section(sections, ["outreach drafts", "outreach"]) or ""

    plan_path = out_dir / f"{base}_business_plan.md"
    outreach_path = out_dir / f"{base}_outreach_drafts.md"
    plan_path.write_text(f"# Business/Growth Plan\n\n{plan}\n", encoding="utf-8")
    outreach_path.write_text(f"# Outreach Drafts\n\n{outreach}\n", encoding="utf-8")

    return {
        "status": "success",
        "summary": f"Operations plan generated for: {task}",
        "artifacts": [str(plan_path.resolve()), str(outreach_path.resolve())],
    }
