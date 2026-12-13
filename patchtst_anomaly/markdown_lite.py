"""极简 Markdown -> HTML 渲染器（只覆盖本项目报告用到的语法）。

支持：标题、表格（含对齐）、有序/无序列表、引用、代码块、行内代码、粗体、链接、分隔线。
先做 HTML 转义再套标签，因此可以安全地把 ``report.md`` 直接注入网页。
"""
from __future__ import annotations

import html
import re
from typing import List, Tuple

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_UL = re.compile(r"^\s*[-*+]\s+(.*)$")
_OL = re.compile(r"^\s*(\d+)[.)]\s+(.*)$")
_HR = re.compile(r"^\s*(-{3,}|\*{3,}|_{3,})\s*$")
_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def _escape(text: str) -> str:
    return html.escape(text, quote=False)


def _inline(text: str) -> str:
    """行内格式：先占位保护 code，再处理粗体/链接。"""
    text = _escape(text)
    codes: List[str] = []

    def stash(match: re.Match[str]) -> str:
        codes.append(f"<code>{match.group(1)}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(
        r"\[([^\]]+)\]\(([^)\s]+)\)",
        lambda m: f'<a href="{m.group(2)}" target="_blank" rel="noreferrer">{m.group(1)}</a>',
        text,
    )
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<em>\1</em>", text)
    for i, code in enumerate(codes):
        text = text.replace(f"\x00{i}\x00", code)
    return text


def _cells(line: str) -> List[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [c.strip() for c in body.split("|")]


def _aligns(separator: str) -> List[str]:
    out: List[str] = []
    for cell in _cells(separator):
        cell = cell.strip()
        if cell.startswith(":") and cell.endswith(":"):
            out.append("center")
        elif cell.endswith(":"):
            out.append("right")
        else:
            out.append("left")
    return out


def _render_table(header: List[str], aligns: List[str], rows: List[List[str]]) -> str:
    def cell(tag: str, text: str, idx: int) -> str:
        align = aligns[idx] if idx < len(aligns) else "left"
        return f'<{tag} style="text-align:{align}">{_inline(text)}</{tag}>'

    ncol = len(header)
    head = "".join(cell("th", h, i) for i, h in enumerate(header))
    body_rows = []
    for row in rows:
        padded = row + [""] * (ncol - len(row))
        body_rows.append("<tr>" + "".join(cell("td", c, i) for i, c in enumerate(padded[:ncol])) + "</tr>")
    return (
        '<div class="md-table-wrap"><table class="md-table"><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body_rows)
        + "</tbody></table></div>"
    )


def render_markdown(text: str) -> str:
    """把 Markdown 转成 HTML 片段（不包 <html>）。"""
    lines = text.replace("\r\n", "\n").split("\n")
    out: List[str] = []
    i = 0
    n = len(lines)
    in_code = False
    code_lines: List[str] = []

    while i < n:
        line = lines[i]

        if line.strip().startswith("```"):
            if not in_code:
                in_code, code_lines = True, []
            else:
                out.append('<pre class="md-code"><code>' + _escape("\n".join(code_lines)) + "</code></pre>")
                in_code = False
            i += 1
            continue
        if in_code:
            code_lines.append(line)
            i += 1
            continue

        if not line.strip():
            i += 1
            continue

        if _HR.match(line):
            out.append("<hr>")
            i += 1
            continue

        match = _HEADING.match(line.strip())
        if match:
            level = len(match.group(1))
            out.append(f"<h{level}>{_inline(match.group(2).strip())}</h{level}>")
            i += 1
            continue

        # 表格：当前行含 | 且下一行是分隔行
        if line.strip().startswith("|") and i + 1 < n and _SEP.match(lines[i + 1]):
            header = _cells(line)
            aligns = _aligns(lines[i + 1])
            i += 2
            rows: List[List[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_cells(lines[i]))
                i += 1
            out.append(_render_table(header, aligns, rows))
            continue

        if line.lstrip().startswith(">"):
            quoted: List[str] = []
            while i < n and lines[i].lstrip().startswith(">"):
                quoted.append(lines[i].lstrip()[1:].lstrip())
                i += 1
            out.append("<blockquote>" + "<br>".join(_inline(q) for q in quoted) + "</blockquote>")
            continue

        if _UL.match(line):
            items: List[str] = []
            while i < n and _UL.match(lines[i]):
                items.append(_UL.match(lines[i]).group(1))  # type: ignore[union-attr]
                i += 1
            out.append("<ul>" + "".join(f"<li>{_inline(x)}</li>" for x in items) + "</ul>")
            continue

        if _OL.match(line):
            items = []
            while i < n and _OL.match(lines[i]):
                items.append(_OL.match(lines[i]).group(2))  # type: ignore[union-attr]
                i += 1
            out.append("<ol>" + "".join(f"<li>{_inline(x)}</li>" for x in items) + "</ol>")
            continue

        para: List[str] = []
        while i < n and lines[i].strip() and not (
            lines[i].strip().startswith(("```", "|", ">", "#"))
            or _UL.match(lines[i])
            or _OL.match(lines[i])
            or _HR.match(lines[i])
        ):
            para.append(lines[i].strip())
            i += 1
        out.append("<p>" + "<br>".join(_inline(x) for x in para) + "</p>")

    if in_code and code_lines:
        out.append('<pre class="md-code"><code>' + _escape("\n".join(code_lines)) + "</code></pre>")
    return "\n".join(out)


__all__ = ["render_markdown"]
