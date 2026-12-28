"""Reversible, font-aware Private Use Area (PUA) normalizer for TIA Milestone 2.

Maps only confidently identified symbol-font glyphs (e.g., Wingdings-Regular,
SymbolMT) while preserving raw text and flagging any unmapped PUA codepoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Symbol font name prefixes verified in the TDL Reference Manual audit.
SYMBOL_FONT_HINTS = (
    "wingdings",
    "symbol",
    "zapfdingbats",
    "webdings",
)

# Confidently identified PUA mappings from the Milestone 1 quality audit.
KNOWN_SYMBOL_PUA_MAP: dict[str, str] = {
    "\uf070": "•",   # Wingdings-Regular bullet/triangle marker
    "\uf06e": "•",   # Wingdings-Regular filled square bullet
    "\uf020": " ",   # Wingdings-Regular / SymbolMT space separator
    "\uf0e0": "→",   # Wingdings-Regular right-arrow
}


def is_pua_char(ch: str) -> bool:
    """Return True if character falls in the Unicode BMP Private Use Area."""
    code = ord(ch)
    return 0xE000 <= code <= 0xF8FF


def is_symbol_font(font_name: str) -> bool:
    """Return True if the span font is a known symbol/dingbat font."""
    lower = font_name.lower()
    return any(hint in lower for hint in SYMBOL_FONT_HINTS)


@dataclass
class NormalizationResult:
    """Container holding raw text, normalized text, and reversible audit metadata."""

    raw_text: str
    normalized_text: str
    replacements: dict[str, int] = field(default_factory=dict)
    unmapped_pua: dict[str, int] = field(default_factory=dict)
    source_fonts: list[str] = field(default_factory=list)

    @property
    def applied(self) -> bool:
        return bool(self.replacements)

    @property
    def has_unmapped_pua(self) -> bool:
        return bool(self.unmapped_pua)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "replacements": dict(self.replacements),
            "unmapped_pua": dict(self.unmapped_pua),
            "source_fonts": list(self.source_fonts),
            "reversible_map": {
                f"U+{ord(k):04X}": KNOWN_SYMBOL_PUA_MAP[k]
                for k in KNOWN_SYMBOL_PUA_MAP
                if f"U+{ord(k):04X}" in self.replacements
            },
        }


def normalize_span_text(
    text: str,
    font_name: str,
    replacements: dict[str, int],
    unmapped_pua: dict[str, int],
    fonts_used: set[str],
) -> str:
    """Normalize PUA characters in a single span using its font metadata."""
    if not any(is_pua_char(ch) for ch in text):
        return text

    symbol_font = is_symbol_font(font_name)
    out_chars: list[str] = []
    for ch in text:
        if not is_pua_char(ch):
            out_chars.append(ch)
            continue

        code_key = f"U+{ord(ch):04X}"
        if symbol_font and ch in KNOWN_SYMBOL_PUA_MAP:
            out_chars.append(KNOWN_SYMBOL_PUA_MAP[ch])
            replacements[code_key] = replacements.get(code_key, 0) + 1
            if font_name:
                fonts_used.add(font_name)
        else:
            # Never silently remove or guess unknown/non-symbol-font PUA chars.
            out_chars.append(ch)
            unmapped_pua[code_key] = unmapped_pua.get(code_key, 0) + 1

    return "".join(out_chars)


def normalize_blocks_text(
    blocks: list[dict[str, Any]],
    raw_text_override: str | None = None,
) -> NormalizationResult:
    """Produce normalized text from Milestone 1 text blocks using span font metadata.

    Preserves indentation and line structure while mapping only verified symbol-font
    PUA glyphs. If `raw_text_override` is not given, `raw_text` is joined from blocks.
    """
    replacements: dict[str, int] = {}
    unmapped_pua: dict[str, int] = {}
    fonts_used: set[str] = set()

    raw_block_texts: list[str] = []
    norm_block_texts: list[str] = []

    for blk in blocks:
        raw_lines: list[str] = []
        norm_lines: list[str] = []
        for ln in blk.get("lines", []):
            raw_line = str(ln.get("text", ""))
            raw_lines.append(raw_line)

            if not any(is_pua_char(ch) for ch in raw_line):
                norm_lines.append(raw_line)
                continue

            # Reconstruct leading indentation from raw_line, then normalize spans.
            leading_len = len(raw_line) - len(raw_line.lstrip(" "))
            leading_pad = raw_line[:leading_len]
            spans = ln.get("spans", [])
            if not spans:
                norm_lines.append(raw_line)
                continue

            norm_span_parts: list[str] = []
            prev_x1: float | None = None
            prev_ends_ws = True
            space_width = float(ln.get("space_width", 4.0)) or 4.0
            for sp in sorted(spans, key=lambda s: (float(s["bbox"][0]), float(s["bbox"][1]))):
                sp_text = str(sp.get("text", ""))
                if sp_text == "":
                    continue
                sp_norm = normalize_span_text(
                    sp_text,
                    str(sp.get("font", "")),
                    replacements,
                    unmapped_pua,
                    fonts_used,
                )
                sp_x0 = float(sp["bbox"][0])
                sp_x1 = float(sp["bbox"][2])
                curr_starts_ws = sp_norm[:1].isspace()
                if prev_x1 is not None and not prev_ends_ws and not curr_starts_ws:
                    gap = sp_x0 - prev_x1
                    if gap > space_width * 0.70:
                        gap_spaces = max(1, min(16, round(gap / space_width)))
                        norm_span_parts.append(" " * gap_spaces)
                norm_span_parts.append(sp_norm)
                prev_x1 = max(prev_x1, sp_x1) if prev_x1 is not None else sp_x1
                prev_ends_ws = sp_norm[-1:].isspace()

            assembled = leading_pad + "".join(norm_span_parts).lstrip(" ") if leading_pad else "".join(norm_span_parts)
            norm_lines.append(assembled)

        raw_block_texts.append("\n".join(raw_lines))
        norm_block_texts.append("\n".join(norm_lines))

    raw_text = raw_text_override if raw_text_override is not None else "\n\n".join(raw_block_texts)
    normalized_text = "\n\n".join(norm_block_texts)

    return NormalizationResult(
        raw_text=raw_text,
        normalized_text=normalized_text,
        replacements=replacements,
        unmapped_pua=unmapped_pua,
        source_fonts=sorted(fonts_used),
    )


def normalize_text_with_font_hint(
    text: str,
    *,
    allow_known_symbol_pua: bool = False,
) -> NormalizationResult:
    """Fallback normalization for plain strings when span metadata is unavailable."""
    replacements: dict[str, int] = {}
    unmapped_pua: dict[str, int] = {}
    out_chars: list[str] = []

    for ch in text:
        if not is_pua_char(ch):
            out_chars.append(ch)
            continue
        code_key = f"U+{ord(ch):04X}"
        if allow_known_symbol_pua and ch in KNOWN_SYMBOL_PUA_MAP:
            out_chars.append(KNOWN_SYMBOL_PUA_MAP[ch])
            replacements[code_key] = replacements.get(code_key, 0) + 1
        else:
            out_chars.append(ch)
            unmapped_pua[code_key] = unmapped_pua.get(code_key, 0) + 1

    return NormalizationResult(
        raw_text=text,
        normalized_text="".join(out_chars),
        replacements=replacements,
        unmapped_pua=unmapped_pua,
        source_fonts=[],
    )
