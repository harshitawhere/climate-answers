from fpdf import FPDF

from ingest.extract_pdf import extract_pdf, table_to_lines
from ingest.types import SourceEntry

ENTRY = SourceEntry(id="unep", kind="pdf", title="EGR", url="https://example.org/egr", licence="UNEP")


def make_pdf(path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    # page 1: heading + body
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Chapter 3 The emissions gap", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "Global emissions reached 58.4 GtCO2e in 2025, similar to 2024.")
    # page 2: body only (heading carries over) + a table
    pdf.add_page()
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "The gap is large in every scenario considered here.")
    pdf.ln(4)
    with pdf.table(col_widths=(60, 60)) as table:
        for row in (("Country", "2030 gap (GtCO2e)"), ("World", "22")):
            r = table.row()
            for cell in row:
                r.cell(cell)
    # page 3: new heading
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Chapter 4 Pathways", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, "Cuts of 45 per cent by 2035 are needed.")
    pdf.output(str(path))
    return path


def test_table_to_lines_repeats_headers():
    assert table_to_lines([["Country", "2030 gap (GtCO2e)"], ["World", "22"]]) == ["Country: World | 2030 gap (GtCO2e): 22"]


def test_table_to_lines_skips_empty_rows_and_none_cells():
    t = [["A", "B"], [None, None], ["x", None], ["", "y"]]
    assert table_to_lines(t) == ["A: x", "B: y"]


def test_extract_pdf_keeps_page_numbers(tmp_path):
    secs = extract_pdf(ENTRY, make_pdf(tmp_path / "f.pdf"))
    assert [s.page for s in secs] == [1, 2, 3]
    assert all(s.kind == "pdf" and s.source_id == "unep" for s in secs)


def test_extract_pdf_table_text_is_searchable(tmp_path):
    secs = extract_pdf(ENTRY, make_pdf(tmp_path / "f.pdf"))
    assert "Country: World | 2030 gap (GtCO2e): 22" in secs[1].text
    # table numbers are not duplicated in the flowing text
    assert secs[1].text.count("22") == 1


def test_heading_carries_to_next_page(tmp_path):
    secs = extract_pdf(ENTRY, make_pdf(tmp_path / "f.pdf"))
    assert secs[0].heading == "Chapter 3 The emissions gap"
    assert secs[1].heading == "Chapter 3 The emissions gap"
    assert secs[2].heading == "Chapter 4 Pathways"


def test_year_detected(tmp_path):
    secs = extract_pdf(ENTRY, make_pdf(tmp_path / "f.pdf"))
    assert secs[0].year == 2025
