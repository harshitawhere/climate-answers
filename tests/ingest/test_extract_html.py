from pathlib import Path

from ingest.extract_html import extract_article
from ingest.types import SourceEntry

HTML = (Path(__file__).parent.parent / "fixtures" / "owid_article.html").read_text()
ENTRY = SourceEntry(id="owid-co2", kind="article", title="CO₂ emissions", url="https://ourworldindata.org/co2-emissions", licence="CC BY 4.0")


def sections():
    return extract_article(ENTRY, HTML)


def test_sections_follow_headings():
    assert [s.heading for s in sections()] == [
        "CO₂ emissions",
        "How have global emissions of carbon dioxide changed over time?",
        "Per capita emissions › Rich countries",
    ]


def test_anchor_from_heading_id():
    s = sections()
    assert s[0].anchor is None
    assert s[1].anchor == "how-have-global-emissions-changed"
    assert s[2].anchor == "rich-countries"


def test_list_items_kept():
    assert "China is the largest emitter today." in sections()[1].text


def test_drops_nav_footer_and_chart_embeds():
    text = " ".join(s.text for s in sections())
    for junk in ("NAVTEXT", "FOOTERTEXT", "CHARTCAPTION", "PROMINENTLINK", "HEADERTEXT", "ENDNOTETEXT", "CITETEXT"):
        assert junk not in text


def test_year_from_text():
    s = sections()
    assert s[1].year == 2023
    assert s[0].year is None


def test_section_metadata():
    s = sections()[1]
    assert (s.source_id, s.kind, s.url, s.page) == ("owid-co2", "article", ENTRY.url, None)


def test_subscripts_and_links_keep_natural_spacing():
    html = '<article><h2 id="x">Global CO<sub>2</sub> emissions</h2><p>Emissions of CO<sub>2</sub> rose, says <a href="#">this study</a>.</p></article>'
    s = extract_article(ENTRY, html)
    assert s[0].heading == "Global CO2 emissions"
    assert s[0].text == "Emissions of CO2 rose, says this study."


def test_footnote_markers_and_chart_sources_dropped():
    html = ('<article><h2 id="x">X</h2><p>Over 1.5 trillion tonnes of CO<sub>2</sub>.<a class="ref" href="#note-1"><sup>1</sup></a> More.</p>'
            '<ul class="all-charts-block-results__list"><li><span class="all-charts-block-row__source"><strong>Source:</strong> Met Office</span></li></ul></article>')
    s = extract_article(ENTRY, html)
    assert s[0].text == "Over 1.5 trillion tonnes of CO2. More."
