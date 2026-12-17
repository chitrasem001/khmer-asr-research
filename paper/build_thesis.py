"""Compile the thesis (docs/thesis/*.md) into one Word file in the RUPP format.

    python paper/build_thesis.py      -> docs/thesis/khmer_asr_thesis_draft.docx

The layout follows the sample thesis the advisor asked us to follow (docs/sample/): A4, 2.54 cm
margins, Times New Roman 12 pt, 1.5 line spacing, justified paragraphs with a 1.27 cm first-line
indent, Khmer text in Khmer OS Siemreap (Khmer OS Muol Light on the title page), APA references with a
hanging indent, and the sample's front matter: Khmer and English title pages, Khmer and English
abstracts, supervisor's and candidate's statements, acknowledgments, contents, list of tables and list
of figures. Front matter is numbered i, ii, ...; Chapter 1 starts at page 1.

The chapters are written in a small Markdown subset: headings, paragraphs, bullet and numbered lists,
pipe tables, italic captions ("*Table 3.1. ...*"), images ("![caption](path)"), block quotes,
**bold**, *italic*, `code` and [links](url). Each file's draft preamble (between the title and the
first '---') is left out. Open the file in Word and update all fields, or run render_thesis.ps1.
"""
import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
THESIS = ROOT / "docs" / "thesis"
OUT = THESIS / "khmer_asr_thesis_draft.docx"

TITLE = "An Experimental Study of Fine-Tuning Strategies for Pretrained Models in Khmer ASR"
# Draft translation of the title; the author must check it.
TITLE_KM = ("ការសិក្សាពិសោធន៍លើយុទ្ធសាស្ត្រនៃការបណ្តុះបណ្តាលបន្ថែម (Fine-Tuning) "
            "ម៉ូដែលដែលបានបណ្តុះបណ្តាលជាមុន សម្រាប់ការសម្គាល់សំឡេងនិយាយភាសាខ្មែរ (ASR)")
AUTHOR = "Sem Chitra"
AUTHOR_KM = "[ឈ្មោះជាអក្សរខ្មែរ]"  # placeholder: the author writes their name in Khmer
PROGRAM = "Master of Data Science & Engineering"  # to confirm with the author
SUPERVISOR = "Dr. Chhim Bunchhun"
LOGO = ROOT / "paper" / "assets" / "rupp_seal.jpeg"  # from the advisor's template; git-ignored
SUBMISSION = "February 2027"

CHAPTERS = [  # (file, chapter title in capitals)
    ("ch1_introduction.md", "INTRODUCTION"),
    ("ch2_literature_review.md", "LITERATURE REVIEW"),
    ("ch3_research_methodology.md", "METHODOLOGY"),
    ("ch4_results.md", "DATA ANALYSIS AND RESULTS"),
    ("ch5_discussion.md", "DISCUSSION"),
    ("ch6_conclusion.md", "CONCLUSION"),
]
LATIN_FONT = "Times New Roman"
KHMER_FONT = "Khmer OS Siemreap"
KHMER_TITLE_FONT = "Khmer OS Muol Light"
TABLE_CAPTION, FIGURE_CAPTION = "Table Caption", "Figure Caption"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[[^\]]+\]\([^)]+\))")
KHMER = re.compile(r"([\u1780-\u17FF\u19E0-\u19FF]+(?:[ \u200b]*[\u1780-\u17FF\u19E0-\u19FF]+)*)")


# --------------------------------------------------------------------------- runs and fonts
def font_run(run, font: str) -> None:
    """Put one font in every font slot, so Word cannot substitute another for any script."""
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for slot in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(slot), font)


def set_cs_size(rpr, size: float) -> None:
    """Complex-script (Khmer) font size, placed right after w:sz as the schema requires."""
    old = rpr.find(qn("w:szCs"))
    if old is not None:
        rpr.remove(old)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), str(int(size * 2)))
    rpr.get_or_add_sz().addnext(szcs)


def add_text(par, text: str, *, bold=None, italic=None, size: float | None = None,
             code: bool = False, khmer_font: str = KHMER_FONT) -> None:
    """Add text, giving Khmer-script stretches the Khmer font and the rest Times New Roman."""
    for i, part in enumerate(KHMER.split(text)):
        if not part:
            continue
        run = par.add_run(part)
        run.bold, run.italic = bold, italic
        is_khmer = i % 2 == 1
        if code and not is_khmer:
            font_run(run, "Consolas")
        else:
            font_run(run, khmer_font if is_khmer else LATIN_FONT)
        if size:
            run.font.size = Pt(size)
            set_cs_size(run._r.get_or_add_rPr(), size)


def add_inline(par, text: str, size: float | None = None, italic: bool = False,
               bold: bool = False) -> None:
    """Add text with **bold**, *italic*, `code` and [link](url) (link text only) to a paragraph."""
    for part in INLINE.split(text):
        if not part:
            continue
        b = i = code = False
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("`") and part.endswith("`"):
            part, code = part[1:-1], True
        elif part.startswith("[") and "](" in part:
            part = part[1:].split("](", 1)[0]  # keep the link text; the URL is in the source
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, i = part[1:-1], True
        add_text(par, part, bold=(b or bold) or None, italic=(i or italic) or None, size=size,
                 code=code)


def add_field(par, instr: str, placeholder: str = "") -> None:
    """A Word field (PAGE, TOC, ...) that Word fills in when fields are updated."""
    run = par.add_run()
    for tag in ("begin", "instr", "separate", "text", "end"):
        if tag == "instr":
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = instr
        elif tag == "text":
            el = OxmlElement("w:t")
            el.text = placeholder
        else:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
        run._r.append(el)


# --------------------------------------------------------------------------- styles
def setup(doc) -> None:
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(3.17)  # binding margin, as in the advisor's template
    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name, normal.font.size = LATIN_FONT, Pt(12)
    rfonts = normal.element.get_or_add_rPr().get_or_add_rFonts()
    for slot in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(slot), LATIN_FONT)
    rfonts.set(qn("w:cs"), KHMER_FONT)
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        rfonts.attrib.pop(qn(attr), None)
    pf = normal.paragraph_format
    pf.line_spacing, pf.space_before, pf.space_after = 1.5, Pt(0), Pt(6)

    for name, size, align in (("Heading 1", 14, WD_ALIGN_PARAGRAPH.CENTER),
                              ("Heading 2", 12, None), ("Heading 3", 12, None)):
        st = styles[name]
        st.font.name, st.font.size, st.font.bold = LATIN_FONT, Pt(size), True
        st.font.italic = name == "Heading 3" or None
        st.font.color.rgb = RGBColor(0, 0, 0)
        r = st.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            r.attrib.pop(qn(attr), None)
        for slot in ("w:ascii", "w:hAnsi", "w:eastAsia"):
            r.set(qn(slot), LATIN_FONT)
        r.set(qn("w:cs"), KHMER_FONT)
        f = st.paragraph_format
        f.line_spacing = 1.5
        f.space_before, f.space_after = Pt(12), Pt(6)
        f.first_line_indent = Cm(0)
        f.keep_with_next = True
        if align is not None:
            f.alignment = align
    for name, size in (("Normal", 12), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)):
        set_cs_size(styles[name].element.get_or_add_rPr(), size)
    styles["Heading 1"].paragraph_format.page_break_before = True
    styles["Heading 1"].paragraph_format.space_after = Pt(18)

    for name, align in ((TABLE_CAPTION, WD_ALIGN_PARAGRAPH.LEFT),
                        (FIGURE_CAPTION, WD_ALIGN_PARAGRAPH.CENTER)):
        st = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = normal
        st.font.bold, st.font.size = True, Pt(11)
        f = st.paragraph_format
        f.alignment, f.first_line_indent, f.line_spacing = align, Cm(0), 1.15
        f.space_before, f.space_after = Pt(6), Pt(6)
        f.keep_with_next = name == TABLE_CAPTION
    for name in ("Heading 2", "Heading 3"):  # template: sections 6 pt before, chapters 12 pt
        styles[name].paragraph_format.space_before = Pt(6)
    for name in ("List Bullet", "List Number", "List Bullet 2", "List Number 2"):
        f = styles[name].paragraph_format
        f.line_spacing, f.space_after = 1.5, Pt(3)
        f.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def body_paragraph(doc, text: str = "", *, indent: bool = True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.first_line_indent = Cm(1.27) if indent else Cm(0)
    if text:
        add_inline(p, text)
    return p


def centered(doc, text: str, size: float, bold: bool = False, space_after: float = 0,
             khmer_font: str = KHMER_FONT):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    add_text(p, text, bold=bold or None, size=size, khmer_font=khmer_font)
    return p


def heading(doc, text: str, level: int = 1):
    h = doc.add_heading(level=level)
    add_text(h, text)
    return h


# --------------------------------------------------------------------------- markdown
def add_table(doc, lines: list[str]) -> None:
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    header, body = rows[0], rows[2:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, text in enumerate(header):
        cell = table.rows[0].cells[i]
        add_inline(cell.paragraphs[0], text, size=10, bold=True)
        shade = OxmlElement("w:shd")
        shade.set(qn("w:val"), "clear")
        shade.set(qn("w:fill"), "E7E6E6")
        cell._tc.get_or_add_tcPr().append(shade)
    for row in body:
        cells = table.add_row().cells
        for i in range(len(header)):
            add_inline(cells[i].paragraphs[0], row[i] if i < len(row) else "", size=10)
    last = len(table.rows) - 1
    for n, row in enumerate(table.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if n == 0:
            hdr = OxmlElement("w:tblHeader")
            row._tr.get_or_add_trPr().append(hdr)
        for cell in row.cells:
            for p in cell.paragraphs:
                fmt = p.paragraph_format
                fmt.space_after, fmt.line_spacing = Pt(0), 1.0
                fmt.first_line_indent = Cm(0)
                fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
                fmt.keep_with_next = n < last
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def new_list_numbering(doc) -> int:
    """A new numbering instance of the 'List Number' list that restarts at 1; returns its numId."""
    numbering = doc.part.numbering_part.element
    style_num = doc.styles["List Number"].element.pPr.numPr.numId.val
    abstract = numbering.num_having_numId(style_num).abstractNumId.val
    num = numbering.add_num(abstract)
    num.add_lvlOverride(ilvl=0).add_startOverride(1)
    return num.numId


def set_numbering(par, num_id: int) -> None:
    numpr = par._p.get_or_add_pPr().get_or_add_numPr()
    numpr.get_or_add_ilvl().val = 0
    numpr.get_or_add_numId().val = num_id


def caption_text(text: str) -> str:
    """'Table 3.1. Text' -> 'Table 3.1 Text' (the sample's style)."""
    return re.sub(r"^((?:Table|Figure) [A-Z0-9.]*\d)\. ", r"\1 ", text.strip())


def add_caption(doc, text: str, style: str) -> None:
    p = doc.add_paragraph(style=style)
    add_inline(p, caption_text(text))


def add_markdown(doc, md: str, chapter: tuple[int, str] | None = None) -> None:
    """Render one Markdown file. `chapter` = (number, TITLE) replaces its '# ' title."""
    lines = md.splitlines()
    if lines and lines[0].startswith("# ") and "---" in lines:
        lines = [lines[0], *lines[lines.index("---") + 1:]]  # drop the draft preamble
    i = 0
    prev, list_num = None, None  # previous list paragraph; numbering of the current numbered list
    while i < len(lines):
        ln = lines[i]
        stripped = ln.strip()
        if stripped and not re.match(r"^(\s*)(- |\d+\. )", ln) and not ln.startswith("  "):
            prev = None
        m = re.match(r"^(#{1,4}) (.*)", ln)
        if m:
            level, text = len(m.group(1)), m.group(2).strip()
            if level == 1:
                h = doc.add_heading(level=1)
                if chapter:
                    add_text(h, f"CHAPTER {chapter[0]}")
                    h.add_run().add_break(WD_BREAK.LINE)
                    add_text(h, chapter[1])
                else:
                    add_text(h, text.upper())
            else:
                heading(doc, text, level=min(level, 3))
            i += 1
            continue
        if not stripped or stripped == "---" or stripped.startswith("<!--"):
            i += 1
            continue
        if stripped.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        img = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if img:
            path = (THESIS / img.group(2)).resolve()
            doc.add_picture(str(path), width=Cm(15))
            pic = doc.paragraphs[-1]
            pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pic.paragraph_format.first_line_indent = Cm(0)
            pic.paragraph_format.keep_with_next = True
            add_caption(doc, img.group(1), FIGURE_CAPTION)
            i += 1
            continue
        if re.match(r"^\*(Table|Figure) [A-Z0-9.]+\.", stripped):
            text = stripped
            i += 1
            while not text.endswith("*") and i < len(lines) and lines[i].strip():
                text += " " + lines[i].strip()
                i += 1
            kind = TABLE_CAPTION if text.startswith("*Table") else FIGURE_CAPTION
            add_caption(doc, text.strip("*"), kind)
            continue
        item = re.match(r"^(\s*)(- \[ \] |- |\d+\. )(.*)", ln)
        if item:
            indent = len(item.group(1))
            text = item.group(3)
            i += 1
            while i < len(lines) and lines[i].startswith(" " * (indent + 2)) and lines[i].strip() \
                    and not re.match(r"^\s*(- |\d+\. )", lines[i]):
                text += " " + lines[i].strip()
                i += 1
            style = "List Number" if item.group(2)[0].isdigit() else "List Bullet"
            if indent >= 2:
                style += " 2"
            p = doc.add_paragraph(style=style)
            if style == "List Number":
                if not (prev is not None and prev.style.name == "List Number"):
                    list_num = new_list_numbering(doc)
                set_numbering(p, list_num)
            add_inline(p, text)
            prev = p
            continue
        if stripped.startswith("*Note.*"):
            p = body_paragraph(doc, indent=False)
            add_inline(p, stripped, size=10)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(12)
            i += 1
            continue
        quote = stripped.startswith(">")
        text = stripped.lstrip("> ")
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^(#{1,4} |\||!\[|\s*- |\s*\d+\. |---)", lines[i]):
            text += " " + lines[i].strip().lstrip("> ")
            i += 1
        p = body_paragraph(doc)
        add_inline(p, text, italic=quote)


# --------------------------------------------------------------------------- front matter
def title_page(doc, committee: bool) -> None:
    if not committee and LOGO.exists():  # the template shows the seal on the first cover only
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0)
        p.add_run().add_picture(str(LOGO), width=Inches(1.17), height=Inches(1.16))
    centered(doc, "សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ", 16, khmer_font=KHMER_TITLE_FONT)
    centered(doc, "ROYAL UNIVERSITY OF PHNOM PENH", 12, bold=True, space_after=48)
    centered(doc, TITLE_KM, 14, space_after=12, khmer_font=KHMER_TITLE_FONT)
    centered(doc, TITLE, 14, bold=True, space_after=48)
    for line in ("A Research Report", "In Partial Fulfilment of the Requirement for the Degree of",
                 PROGRAM):
        centered(doc, line, 13, space_after=2)
    doc.paragraphs[-1].paragraph_format.space_after = Pt(48)
    centered(doc, AUTHOR_KM, 14, khmer_font=KHMER_TITLE_FONT)
    centered(doc, AUTHOR, 14, bold=True, space_after=36 if committee else 96)
    if committee:
        rows = [("Examination committee:", "[Chairperson — to be confirmed]"),
                ("", f"{SUPERVISOR} (Supervisor)"),
                ("", "[Committee member — to be confirmed]")]
        for left, right in rows:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(2.5)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(8.0))
            p.paragraph_format.space_after = Pt(0)
            add_text(p, left, bold=True)
            p.add_run("\t")
            add_text(p, right)
        doc.paragraphs[-1].paragraph_format.space_after = Pt(48)
    centered(doc, SUBMISSION, 20, bold=True)


def abstracts(doc) -> None:
    md = (THESIS / "abstract.md").read_text(encoding="utf-8")
    english, khmer = md.split("\n---\n", 1)
    # Khmer abstract first, as in the sample; its heading and review note are replaced.
    km_lines = [ln for ln in khmer.splitlines() if not ln.startswith(("# ", ">"))]
    heading(doc, "មូលន័យសង្ខេប")
    add_markdown(doc, "\n".join(km_lines))
    heading(doc, "ABSTRACT IN ENGLISH")
    add_markdown(doc, "\n".join(ln for ln in english.splitlines() if not ln.startswith("# ")))


def statements(doc) -> None:
    heading(doc, "SUPERVISOR’S RESEARCH SUPERVISION STATEMENT")
    body_paragraph(doc, "**TO WHOM IT MAY CONCERN**", indent=False)
    for label, value in (("Name of program", PROGRAM), ("Name of candidate", AUTHOR),
                         ("Title of research report", TITLE + ".")):
        body_paragraph(doc, f"**{label}:** {value}", indent=False)
    body_paragraph(doc, "This is to certify that the above-named candidate completed the research "
                   "carried out for the above-titled master’s research report under my direct "
                   "supervision. This research material has not been used for any other degree. I "
                   "played the following part in the preparation of this research report:",
                   indent=False)
    for _ in range(2):  # space for the supervisor to write by hand
        body_paragraph(doc, "…" * 70,
                       indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
    for line in (f"Supervisor’s name: {SUPERVISOR}", "Supervisor’s signature: ……………………………",
                 "Date: ……………………………………"):
        p = body_paragraph(doc, line, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.space_before = Pt(18)

    heading(doc, "CANDIDATE’S STATEMENT")
    body_paragraph(doc, "**TO WHOM IT MAY CONCERN**", indent=False)
    body_paragraph(doc, f"This is to certify that the research report that I, {AUTHOR}, hereby present "
                   f"entitled “{TITLE}” for the degree of {PROGRAM} at the Royal University of "
                   "Phnom Penh is entirely my own work and that it has not been used to fulfill the "
                   "requirements of any other qualification in whole or in part, at this or any "
                   "other University or equivalent institution.", indent=False)
    body_paragraph(doc, "No reference to, or quotation from, this document may be made without the "
                   "written approval of the author.", indent=False)
    for line in (f"Signed by the candidate ({AUTHOR}): ……………………………", "Date: ……………………………………",
                 f"Signed by Supervisor ({SUPERVISOR}): ……………………………",
                 "Supervisor’s signature: ……………………………", "Date: ……………………………………",
                 "Signed by Supervisor: ……………………………",
                 "Supervisor’s signature: ……………………………", "Date: ……………………………………"):
        p = body_paragraph(doc, line, indent=False, align=WD_ALIGN_PARAGRAPH.LEFT)
        p.paragraph_format.space_before = Pt(18)


def contents(doc) -> None:
    for title, instr in (("TABLE OF CONTENTS", 'TOC \\o "1-3" \\h \\z \\u'),
                         ("LIST OF TABLES", f'TOC \\h \\z \\t "{TABLE_CAPTION},1"'),
                         ("LIST OF FIGURES", f'TOC \\h \\z \\t "{FIGURE_CAPTION},1"')):
        heading(doc, title)
        p = doc.add_paragraph()
        add_field(p, instr, "Right-click and choose Update Field.")


# --------------------------------------------------------------------------- references
def references(doc) -> None:
    entries = []
    for ln in (THESIS / "references.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^- R\w+ \| [^|]+ \| (.*)$", ln)
        if m:
            entries.append(m.group(1).replace(" †", ""))
    entries.sort(key=lambda e: re.sub(r"[^a-z0-9 ]", "", e.lower().lstrip("*")))
    heading(doc, "REFERENCES")
    for ref in entries:
        p = doc.add_paragraph()
        add_inline(p, ref)
        f = p.paragraph_format
        f.left_indent, f.first_line_indent = Cm(1.27), Cm(-1.27)
        f.line_spacing, f.space_after = 1.5, Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def page_numbers(section, fmt: str | None) -> None:
    """Centred page number in the footer restarting at 1 (fmt decimal/lowerRoman), or none."""
    section.footer.is_linked_to_previous = False
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if fmt is None:
        return
    add_field(p, "PAGE")
    pg = OxmlElement("w:pgNumType")
    pg.set(qn("w:fmt"), fmt)
    pg.set(qn("w:start"), "1")
    cols = section._sectPr.find(qn("w:cols"))  # schema order: pgNumType comes before cols
    if cols is not None:
        cols.addprevious(pg)
    else:
        section._sectPr.append(pg)


def build() -> Path:
    doc = Document()
    setup(doc)
    doc.core_properties.title = TITLE
    doc.core_properties.author = AUTHOR

    title_page(doc, committee=False)
    doc.add_section(WD_SECTION.NEW_PAGE)
    title_page(doc, committee=True)

    doc.add_section(WD_SECTION.NEW_PAGE)  # front matter, roman numbers
    abstracts(doc)
    statements(doc)
    add_markdown(doc, (THESIS / "acknowledgments.md").read_text(encoding="utf-8"))
    contents(doc)

    doc.add_section(WD_SECTION.NEW_PAGE)  # chapters, arabic numbers from 1
    for n, (name, title) in enumerate(CHAPTERS, start=1):
        add_markdown(doc, (THESIS / name).read_text(encoding="utf-8"), chapter=(n, title))
    references(doc)
    add_markdown(doc, (THESIS / "appendix.md").read_text(encoding="utf-8"))

    # A section break already starts a new page: no page break before the first heading of a section.
    for p in doc.paragraphs:
        if p.style.name == "Heading 1":
            first_h1_front = p
            break
    first_h1_front.paragraph_format.page_break_before = False
    ch1 = next(p for p in doc.paragraphs if p.text.startswith("CHAPTER 1"))
    ch1.paragraph_format.page_break_before = False

    title1, title2, front, body = doc.sections
    page_numbers(title1, None)
    page_numbers(title2, None)
    page_numbers(front, "lowerRoman")
    page_numbers(body, "decimal")
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    print(build(), date.today())
