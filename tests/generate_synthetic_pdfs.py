"""Generate reproducible synthetic PDF fixtures for testing TIA Milestone 1."""

from __future__ import annotations

import zlib
import struct
from pathlib import Path

import pymupdf

DEFAULT_FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _make_solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Create a valid minimal RGB PNG image in memory using only stdlib modules."""
    r, g, b = rgb
    raw_row = b"\x00" + bytes([r, g, b]) * width
    raw_data = raw_row * height
    compressed = zlib.compress(raw_data, level=9)

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _find_unicode_font_path() -> Path | None:
    """Locate a local TTF font supporting extended Unicode glyphs for test fixtures."""
    candidates = [
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def generate_sample_tdl_manual(output_path: Path) -> Path:
    """Create a 5-page synthetic TDL Reference Manual covering core test cases.

    Pages:
      1: Cover page (no printed page number, document metadata set)
      2: Front matter (printed page 'i', Unicode symbols & prose)
      3: Technical TDL page (printed page '1', mixed fonts & indented TDL syntax)
      4: Completely empty page (must be flagged no_extractable_text)
      5: Image-heavy page (printed page '3', large raster image + minimal caption)
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.set_metadata(
        {
            "title": "TDL Reference Manual (Synthetic Test Fixture)",
            "author": "Tally Solutions Pvt. Ltd. (Synthetic Sample)",
            "subject": "Tally.ERP 9 — TDL Reference Manual, April 2017",
            "creator": "TIA Synthetic Fixture Generator",
        }
    )

    # Page 1: Cover page (no printed page number)
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((110, 260), "TDL Reference Manual", fontsize=28, fontname="hebo")
    p1.insert_text((160, 310), "Tally.ERP 9 — April 2017", fontsize=16, fontname="helv")
    p1.insert_text(
        (135, 360),
        "Synthetic Test Fixture for Local Extraction Validation",
        fontsize=11,
        fontname="heit",
    )
    p1.insert_text(
        (150, 740),
        "Local Private Test Document — Do Not Distribute",
        fontsize=10,
        fontname="helv",
    )

    # Page 2: Front matter with printed page 'i' and Unicode prose
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 95), "Preface", fontsize=18, fontname="hebo")
    unicode_font_path = _find_unicode_font_path()
    unicode_fontname = "helv"
    unicode_fontfile: str | None = None
    if unicode_font_path is not None:
        unicode_fontname = "unicode_test"
        unicode_fontfile = str(unicode_font_path)
    preface_lines = [
        "This synthetic manual mirrors the Tally.ERP 9 TDL Reference Manual layout.",
        "It preserves punctuation and Unicode: em-dash — en-dash – bullets • arrows →.",
        "Accented and technical glyphs: café, résumé, Ω (Ohm), © Copyright 2017.",
        "Symbols remain intact in prose too: @local, @@global, #field, ##var, $obj, $$func.",
        "Currency note: € Euro, £ Pound, ¥ Yen, ° degree, ± tolerance, × multiply.",
    ]
    y = 140
    for line in preface_lines:
        p2.insert_text(
            (72, y),
            line,
            fontsize=11,
            fontname=unicode_fontname,
            fontfile=unicode_fontfile,
        )
        y += 22
    p2.insert_text((295, 795), "i", fontsize=10, fontname="helv")

    # Page 3: Technical TDL syntax page with printed page '1' (PDF page 3 != printed 1)
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((72, 52), "TDL Reference Manual  |  1", fontsize=9, fontname="helv")
    p3.insert_text((72, 105), "Sample Report Definition", fontsize=16, fontname="hebo")
    p3.insert_text(
        (72, 132),
        "The following Tally.ERP 9 TDL code demonstrates definitions, indentation, and prefixes:",
        fontsize=10.5,
        fontname="helv",
    )

    # Insert TDL code lines with true geometric x0 indentation (no leading spaces!)
    # so tests verify that geometric indentation reconstruction actually works.
    code_lines = [
        (0, "[Report : My Report]"),
        (24, "Form : My Form"),
        (24, 'Title : "Sales Summary"'),
        (0, "[Form : My Form]"),
        (24, "Parts : My Part"),
        (0, "[Part : My Part]"),
        (24, "Lines : My Line"),
        (0, "[Line : My Line]"),
        (24, "Fields : My Field"),
        (0, "[Field : My Field]"),
        (24, "Use : Name Field"),
        (24, 'Set As : $$LocaleString:$Name + " " + @@MyFormula'),
        (24, "Local : Field : Default : Info : @LocalVal"),
        (24, 'Option : OptField : ##ShowOpt AND #MyOtherField != ""'),
        (24, "; Comment preserving ! and * and _ symbols"),
        (24, "Add : Key : My_Key!"),
        (0, "*Default_Rule"),
    ]
    cy = 168
    for indent_pt, text in code_lines:
        p3.insert_text((72 + indent_pt, cy), text, fontsize=10, fontname="cour")
        cy += 16

    p3.insert_text(
        (72, cy + 20),
        "Note: Indentation and special characters must never be normalized.",
        fontsize=10,
        fontname="heit",
    )
    p3.insert_text((295, 795), "1", fontsize=10, fontname="helv")

    # Page 4: Completely empty page
    doc.new_page(width=595, height=842)

    # Page 5: Image-heavy page with printed page '3' and minimal caption text
    p5 = doc.new_page(width=595, height=842)
    large_png = _make_solid_png(400, 300, (45, 95, 165))
    p5.insert_image(pymupdf.Rect(72, 100, 522, 550), stream=large_png)
    p5.insert_text((72, 580), "Figure 1: Architecture diagram.", fontsize=11, fontname="heit")
    p5.insert_text((280, 795), "Page 3", fontsize=10, fontname="helv")

    doc.save(str(output_path))
    doc.close()
    return output_path


def generate_out_of_order_pdf(output_path: Path) -> Path:
    """Create a 1-page PDF whose content-stream order differs from visual order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Intentionally write bottom section BEFORE top section in content stream order.
    page.insert_text((72, 520), "Section B: Bottom block written first.", fontsize=12, fontname="helv")
    page.insert_text((72, 540), "Footer note for Section B details.", fontsize=11, fontname="helv")
    page.insert_text((72, 320), "Section M: Middle block written second.", fontsize=12, fontname="helv")
    page.insert_text((72, 340), "Middle description line for testing.", fontsize=11, fontname="helv")
    page.insert_text((72, 100), "Section A: Top heading written last.", fontsize=14, fontname="hebo")
    page.insert_text((72, 125), "Opening paragraph appears visually first.", fontsize=11, fontname="helv")

    doc.save(str(output_path))
    doc.close()
    return output_path


def generate_tiny_logo_pdf(output_path: Path) -> Path:
    """Create a text-rich page with a tiny header logo (must NOT flag image-heavy)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    tiny_png = _make_solid_png(24, 24, (200, 50, 50))
    page.insert_image(pymupdf.Rect(500, 30, 530, 60), stream=tiny_png)
    page.insert_text((72, 110), "Normal Documentation Page", fontsize=16, fontname="hebo")
    y = 145
    for i in range(6):
        page.insert_text(
            (72, y),
            f"Paragraph {i + 1}: This page contains plenty of normal extractable TDL documentation text.",
            fontsize=11,
            fontname="helv",
        )
        y += 22
    page.insert_text((295, 795), "12", fontsize=10, fontname="helv")

    doc.save(str(output_path))
    doc.close()
    return output_path


def generate_encrypted_pdf(output_path: Path, password: str = "tia-secret") -> Path:
    """Create a password-protected PDF for testing graceful encryption handling."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (72, 120),
        "Protected synthetic document for encryption handling tests in TIA Milestone 1.",
        fontsize=12,
        fontname="helv",
    )
    doc.save(
        str(output_path),
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw=f"{password}-owner",
    )
    doc.close()
    return output_path


def generate_corrupted_pdf(output_path: Path) -> Path:
    """Create an invalid file masquerading as a PDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(b"%PDF-1.4\nThis is intentionally corrupted binary garbage\x00\xff")
    return output_path


def generate_all_fixtures(fixtures_dir: Path = DEFAULT_FIXTURES_DIR) -> dict[str, Path]:
    """Generate all synthetic PDF fixtures and return a name-to-path mapping."""
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    return {
        "sample_tdl_manual": generate_sample_tdl_manual(
            fixtures_dir / "sample_tdl_manual.pdf"
        ),
        "sample_out_of_order": generate_out_of_order_pdf(
            fixtures_dir / "sample_out_of_order.pdf"
        ),
        "sample_tiny_logo": generate_tiny_logo_pdf(
            fixtures_dir / "sample_tiny_logo.pdf"
        ),
        "sample_encrypted": generate_encrypted_pdf(
            fixtures_dir / "sample_encrypted.pdf"
        ),
        "sample_corrupted": generate_corrupted_pdf(
            fixtures_dir / "sample_corrupted.pdf"
        ),
    }


if __name__ == "__main__":
    paths = generate_all_fixtures()
    for name, path in paths.items():
        print(f"Generated {name}: {path}")
