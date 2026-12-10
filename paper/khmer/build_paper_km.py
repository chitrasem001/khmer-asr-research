"""Build the Khmer paper draft from the English one.

    python paper/build_paper.py            ->  paper/khmer_asr_paper_draft.docx      (English)
    python paper/khmer/build_paper_km.py   ->  paper/khmer/khmer_asr_paper_draft_km.docx

The English draft is copied and each paragraph and table cell is replaced by its Khmer text from
translation_km.json, a list of {"en": ..., "km": ...} pairs matched on the exact English text. In
"km", "||" separates a bold lead-in from the rest of the paragraph. Figures, tables, numbering and
references stay as in the English draft (references are not translated).

When the English draft changes (new results), changed paragraphs no longer match: they are kept in
English, highlighted yellow, and listed, so the Khmer version is never silently out of date.
"""
import json
import sys
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
EN = HERE.parent / "khmer_asr_paper_draft.docx"
OUT = HERE / "khmer_asr_paper_draft_km.docx"
# Word draws Khmer letters through the Latin font slots, so every slot gets a Khmer font that also
# has Latin glyphs; with Times New Roman there, Word substitutes DaunPenh, which renders very small.
KHMER_FONT = "Kantumruy Pro"  # Khmer + Latin glyphs in one font
DRAFT_PREFIX = "DRAFT FOR ADVISOR REVIEW"
KEEP_ENGLISH = ("Sem Chitra",)  # author line; reference list entries start with "["


def complex_script(rpr, size_half_points=None, bold=False) -> None:
    """Khmer is a complex script: Word sizes and bolds it with szCs / bCs, not sz / b."""
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attr), None)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), KHMER_FONT)
    if size_half_points:
        for el in rpr.findall(qn("w:szCs")):
            rpr.remove(el)
        sz = OxmlElement("w:szCs")
        sz.set(qn("w:val"), str(size_half_points))
        rpr.append(sz)
    if bold and rpr.find(qn("w:bCs")) is None:
        rpr.append(OxmlElement("w:bCs"))


def fix_run(run) -> None:
    rpr = run._r.get_or_add_rPr()
    size = run.font.size
    complex_script(rpr, int(size.pt * 2) if size else None, bool(run.bold))


def replace(paragraph, km: str) -> None:
    lead, _, rest = km.partition("||") if "||" in km else ("", "", km)
    for r in paragraph.runs:  # table headers start with an empty run before the bold text
        if not r.text and len(paragraph.runs) > 1:
            r._r.getparent().remove(r._r)
    runs = paragraph.runs
    if lead and len(runs) >= 2:
        runs[0].text, runs[1].text = lead, rest
        keep = 2
    else:
        runs[0].text = lead + rest
        keep = 1
    for r in runs[keep:]:
        r._r.getparent().remove(r._r)
    for r in paragraph.runs:
        fix_run(r)


def main() -> int:
    pairs = json.loads((HERE / "translation_km.json").read_text(encoding="utf-8"))
    km_of = {p["en"]: p["km"] for p in pairs}
    doc = Document(EN)
    for style in doc.styles:
        if style.type == 1:  # paragraph styles
            rpr = style.element.get_or_add_rPr()
            size = style.font.size
            complex_script(rpr, int(size.pt * 2) if size else None, bool(style.font.bold))

    missing, used = [], set()
    paragraphs = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for p in paragraphs:
        text = p.text
        if not text.strip() or not p.runs:
            continue
        if text.startswith(DRAFT_PREFIX):
            replace(p, f"សេចក្តីព្រាងសម្រាប់ការពិនិត្យដោយសាស្ត្រាចារ្យណែនាំ — {date.today():%d-%m-%Y}")
        elif text in km_of:
            replace(p, km_of[text])
            used.add(text)
        else:  # references, author line, numbers, model names: kept as they are
            if len(text.split()) >= 4 and not text.startswith(("[",) + KEEP_ENGLISH):
                missing.append(text)
                for r in p.runs:
                    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
            for r in p.runs:
                fix_run(r)

    # Justified Khmer stretches the few spaces between phrases into wide gaps (no word spaces).
    for p in doc.paragraphs:
        if p.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.core_properties.language = "km-KH"
    doc.save(OUT)
    print(f"{OUT}  ({len(used)} translated segments)")
    stale = [p["en"] for p in pairs if p["en"] not in used]
    if missing:
        print(f"\n{len(missing)} English paragraph(s) without a Khmer translation (highlighted yellow):")
        for t in missing:
            print("  -", t[:110])
    if stale:
        print(f"\n{len(stale)} translation(s) no longer match the English draft (text changed):")
        for t in stale:
            print("  -", t[:110])
    return 0


if __name__ == "__main__":
    sys.exit(main())
