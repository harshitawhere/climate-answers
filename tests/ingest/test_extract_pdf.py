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


def _page(pdf, heading=None, size=20):
    pdf.add_page()
    if heading:
        pdf.set_font("Helvetica", "B", size)
        pdf.cell(0, 12, heading, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)


def _body(pdf, text="Plain body text that fills the page so body size is ten points. " * 3):
    pdf.multi_cell(0, 6, text)


def test_two_columns_read_left_column_first(tmp_path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    _page(pdf)
    left = ["Left one starts here.", "Left two continues.", "Left three ends."]
    right = ["Right one starts here.", "Right two continues.", "Right three ends."]
    for i, (a, b) in enumerate(zip(left, right)):
        pdf.text(15, 30 + i * 6, a)
        pdf.text(115, 30 + i * 6, b)
    pdf.output(str(tmp_path / "c.pdf"))
    text = extract_pdf(ENTRY, tmp_path / "c.pdf")[0].text
    assert "Left one starts here.\nLeft two continues.\nLeft three ends." in text
    assert text.index("Left three ends.") < text.index("Right one starts here.")


def test_number_only_heading_is_ignored(tmp_path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    _page(pdf, "Chapter 2 Trends")
    _body(pdf)
    _page(pdf, "4.")
    _body(pdf)
    _page(pdf, "0% 10% 61%")
    _body(pdf)
    pdf.output(str(tmp_path / "n.pdf"))
    assert [s.heading for s in extract_pdf(ENTRY, tmp_path / "n.pdf")] == ["Chapter 2 Trends"] * 3


def test_repeated_footer_lines_dropped(tmp_path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    for n, word in enumerate(["methane", "coal", "solar", "wind"], start=1):
        _page(pdf)
        _body(pdf, f"This page is about {word} and nothing else.")
        pdf.text(15, 285, f"{n} | UNEP | Emissions Gap Report 2026")
    pdf.output(str(tmp_path / "f.pdf"))
    secs = extract_pdf(ENTRY, tmp_path / "f.pdf")
    assert len(secs) == 4
    assert all("UNEP | Emissions Gap" not in s.text for s in secs)


def test_pages_from_references_on_are_dropped(tmp_path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    _page(pdf, "Chapter 6 Policies")
    _body(pdf)
    _page(pdf, "References")
    _body(pdf, "Smith, J. (2024). A paper. Journal 1, 2-3.")
    _page(pdf)
    _body(pdf, "Jones, K. (2023). Another paper.")
    pdf.output(str(tmp_path / "r.pdf"))
    assert [s.page for s in extract_pdf(ENTRY, tmp_path / "r.pdf")] == [1]


def test_two_headings_on_one_page(tmp_path):
    pdf = FPDF()
    pdf.set_auto_page_break(False)
    _page(pdf, "2.2 Global emissions")
    _body(pdf)
    pdf.ln(10)
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "2.3 Emissions trends", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    _body(pdf)
    _page(pdf)
    _body(pdf)
    pdf.output(str(tmp_path / "h.pdf"))
    secs = extract_pdf(ENTRY, tmp_path / "h.pdf")
    assert secs[0].heading == "2.2 Global emissions · 2.3 Emissions trends"
    assert secs[1].heading == "2.3 Emissions trends"


def test_table_group_rows_prefix_following_rows():
    t = [["Scenario", "Gap"], [None, "Median and range"], ["2030", None], ["Current policies", "9 (4–13)"],
         ["2035", None, ], ["Current policies", "22 (18–28)"]]
    assert table_to_lines(t) == ["Scenario: 2030 · Current policies | Gap (Median and range): 9 (4–13)",
                                 "Scenario: 2035 · Current policies | Gap (Median and range): 22 (18–28)"]


def test_subscript_two_restored_in_co2e():
    from ingest.extract_pdf import fix_subscripts
    assert fix_subscripts("Projected GHG emissions (GtCO e) 2") == "Projected GHG emissions (GtCO2e)"
    assert fix_subscripts("a decline of 0.1 GtCO e from 2024") == "a decline of 0.1 GtCO2e from 2024"
    assert fix_subscripts("of CO equivalent (GtCO e)") == "of CO2 equivalent (GtCO2e)"
    assert fix_subscripts("CO emissions from fossil") == "CO2 emissions from fossil"
    assert fix_subscripts("COP30 and CO2e stay") == "COP30 and CO2e stay"


def test_spanning_header_fills_right_under_sub_header():
    t = [["Scenario", "Projected (GtCO2e)", None], [None, "2030", "2035"], ["Current policies", "57", "55"]]
    assert table_to_lines(t) == ["Scenario: Current policies | Projected (GtCO2e) (2030): 57 | Projected (GtCO2e) (2035): 55"]


def test_pdf_year_is_report_year_from_title(tmp_path):
    entry = SourceEntry(id="unep", kind="pdf", title="Emissions Gap Report 2026", url="u", licence="UNEP")
    secs = extract_pdf(entry, make_pdf(tmp_path / "f.pdf"))
    assert {s.year for s in secs} == {2026}
