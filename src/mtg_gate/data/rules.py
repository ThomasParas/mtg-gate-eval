"""Parse the Comprehensive Rules TXT into rule-number chunks.

Each chunk is ``{rule_id, text, effective_date, ...}``. Rule ids look like
``702`` (section), ``702.19`` (rule) or ``702.19b`` (subrule). ``Example:``
lines are kept with the rule they follow. Glossary entries become chunks with
ids ``glossary:<term>``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

# 100. / 100.1. / 100.1a. The official text is inconsistent about the trailing
# period (e.g. "606.5 If ..." and "119.1d. In ..."), so it is optional; the id
# shape comes from the digits and optional letter alone.
RULE_RE = re.compile(r"^(\d{3}(?:\.\d+)?)([a-z])?\.?\s+(.*)$")
EFFECTIVE_RE = re.compile(r"effective as of (\w+ \d{1,2}, \d{4})")


@dataclass
class RuleChunk:
    rule_id: str
    text: str
    effective_date: str
    kind: str  # "section" | "rule" | "subrule" | "glossary"
    parent: str | None = None
    examples: list[str] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n".join([self.text, *self.examples])


def _read_text(path: Path) -> list[str]:
    text = path.read_bytes().decode("utf-8-sig", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def parse_effective_date(lines: list[str]) -> str:
    for line in lines[:20]:
        m = EFFECTIVE_RE.search(line)
        if m:
            return datetime.strptime(m.group(1), "%B %d, %Y").date().isoformat()
    raise ValueError("Effective date not found in Comprehensive Rules header")


def _last_index(lines: list[str], value: str) -> int:
    idx = [i for i, l in enumerate(lines) if l.strip() == value]
    if not idx:
        raise ValueError(f"Marker {value!r} not found")
    return idx[-1]


def parse_rules(path: Path) -> list[RuleChunk]:
    lines = _read_text(path)
    eff = parse_effective_date(lines)
    # The table of contents repeats these headings, so use the last occurrence.
    body_start = _last_index(lines, "1. Game Concepts")
    gloss_start = _last_index(lines, "Glossary")
    credits = _last_index(lines, "Credits")

    chunks: list[RuleChunk] = []
    current: RuleChunk | None = None
    seen_ids: set[str] = set()
    for raw in lines[body_start:gloss_start]:
        line = raw.strip()
        if not line:
            continue
        m = RULE_RE.match(line)
        if m:
            base, letter, text = m.groups()
            if letter:
                rid, kind, parent = base + letter, "subrule", base
            elif "." in base:
                rid, kind, parent = base, "rule", base.split(".")[0]
            else:
                rid, kind, parent = base, "section", None
            current = RuleChunk(rid, text, eff, kind, parent)
            chunks.append(current)
            if rid in seen_ids:
                raise ValueError(f"Duplicate rule id {rid!r}: parser mis-split the text")
            seen_ids.add(rid)
        elif current is not None and line.startswith("Example:"):
            current.examples.append(line)
        elif current is not None and not re.match(r"^\d\. ", line):
            # Continuation line (rare); top-level "1. Game Concepts" headers are skipped.
            current.text += " " + line

    chunks.extend(parse_glossary(lines[gloss_start + 1:credits], eff))
    return chunks


def parse_glossary(lines: list[str], eff: str) -> list[RuleChunk]:
    out: list[RuleChunk] = []
    block: list[str] = []
    for raw in [*lines, ""]:
        line = raw.strip()
        if line:
            block.append(line)
            continue
        if len(block) >= 2:
            term, definition = block[0], " ".join(block[1:])
            out.append(RuleChunk(f"glossary:{term}", definition, eff, "glossary"))
        block = []
    return out


def write_chunks(chunks: list[RuleChunk], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> dict[str, RuleChunk]:
    out: dict[str, RuleChunk] = {}
    with path.open() as f:
        for line in f:
            c = RuleChunk(**json.loads(line))
            out[c.rule_id] = c
    return out


RULE_REF_RE = re.compile(r"\b(\d{3}(?:\.\d+[a-z]?)?)\b")


def referenced_rule_ids(text: str, known: dict[str, RuleChunk] | set[str]) -> list[str]:
    """Rule ids mentioned in free text (e.g. "See rule 510") that exist in the corpus."""
    seen: list[str] = []
    for rid in RULE_REF_RE.findall(text):
        if rid in known and rid not in seen:
            seen.append(rid)
    return seen
