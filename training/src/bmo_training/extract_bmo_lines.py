from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "bmo_show_lines.txt"

SPEAKER_RE = re.compile(
    r"^(?:BMO|Beemo)(?:\s*(?:\[[^\]]*\]|\([^)]*\)))?\s*:\s*(.+)$",
    re.IGNORECASE,
)
BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)")
GLITCH_STUTTER_RE = re.compile(r"(?:\b\w+-\s*){3,}")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?])")
MULTI_SPACE_RE = re.compile(r"\s+")


def clean_bmo_utterance(raw: str) -> str | None:
    text = BRACKET_RE.sub(" ", raw)
    text = text.replace("\u266a", "").replace("\u266b", "").replace('""', '"')
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    text = SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = text.lstrip(":-\u2013\u2014 ").strip()

    if len(text) < 22 or len(text) > 260:
        return None
    if len(text.split()) < 4:
        return None
    # Skip stutter transcript lines like "do noth- do noth- do nothing".
    if GLITCH_STUTTER_RE.search(text):
        return None
    if any(ch in text for ch in ("[", "]", "{", "}", "|", "<", ">")):
        return None
    letters = [c for c in text if c.isalpha()]
    if not letters or sum(1 for c in letters if c.isupper()) / len(letters) > 0.75:
        return None
    return text


def extract_lines(transcript_dir: Path) -> list[str]:
    seen: set[str] = set()
    lines: list[str] = []

    txt_files = sorted(transcript_dir.glob("*.txt"))
    if not txt_files:
        raise SystemExit(f"No .txt transcript files found in {transcript_dir}")

    for path in txt_files:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            match = SPEAKER_RE.match(raw_line.strip())
            if not match:
                continue
            cleaned = clean_bmo_utterance(match.group(1))
            if cleaned is None:
                continue
            key = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
            if key in seen:
                continue
            seen.add(key)
            lines.append(cleaned)

    return lines


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract real verbatim BMO lines from Adventure Time transcripts."
    )
    _ = parser.add_argument(
        "transcript_dir",
        type=Path,
        help="Directory containing Adventure Time .txt episode transcripts.",
    )
    _ = parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Destination anchors file (default: {DEFAULT_OUTPUT}).",
    )
    ns = parser.parse_args()
    transcript_dir = cast(Path, ns.transcript_dir)
    output_path = cast(Path, ns.output)

    lines = extract_lines(transcript_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Real verbatim BMO dialogue lines extracted from Adventure Time transcripts.\n"
        + f"# Count: {len(lines)} unique lines (stage directions & filler removed).\n"
        + "# Used strictly as local dynamic style anchors for personal BMO training.\n\n"
    )
    _ = output_path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"Extracted {len(lines)} real BMO lines -> {output_path}")


if __name__ == "__main__":
    main()
