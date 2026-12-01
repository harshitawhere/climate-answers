from ingest.owid_charts import chart_sections, humanize
from ingest.types import ChartSpec, SourceEntry

ENTRY = SourceEntry(
    id="chart-annual-co2", kind="chart", title="Annual CO₂ emissions",
    url="https://ourworldindata.org/grapher/annual-co2-emissions-per-country", licence="CC BY 4.0",
    chart=ChartSpec(slug="annual-co2-emissions-per-country", entities=["India", "World"], min_year=2000),
)
CSV = """Entity,Code,Year,Annual CO₂ emissions
India,IND,1999,1000000000
India,IND,2000,1030000000
India,IND,2023,3100000000
World,OWID_WRL,2023,37800000000
China,CHN,2023,11900000000
"""
META = {
    "chart": {"title": "Annual CO₂ emissions", "citation": "Global Carbon Budget (2026)",
              "originalChartUrl": "https://ourworldindata.org/grapher/annual-co2-emissions-per-country"},
    "columns": {"Annual CO₂ emissions": {"unit": "tonnes", "shortUnit": "t"}},
}


def test_humanize_tonnes():
    assert humanize(3_100_000_000, "tonnes") == "3.1 billion tonnes"
    assert humanize(14_656, "tonnes") == "14.7 thousand tonnes"


def test_humanize_percent():
    assert humanize(21.456, "%") == "21.5%"


def test_humanize_other_units():
    assert humanize(1.2345, "degrees Celsius") == "1.23 °C"
    assert humanize(1.987, "tonnes per person") == "1.99 tonnes per person"


def test_chart_sections_filters_entities_and_years():
    secs = chart_sections(ENTRY, CSV, META)
    assert [s.heading for s in secs] == ["Annual CO₂ emissions · India", "Annual CO₂ emissions · World"]
    assert "1999" not in secs[0].text
    assert "China" not in " ".join(s.text for s in secs)


def test_chart_line_format():
    secs = chart_sections(ENTRY, CSV, META)
    assert secs[0].text.splitlines()[-1] == (
        "India · Annual CO₂ emissions · 2023 · 3.1 billion tonnes · source: Global Carbon Budget (2026) via Our World in Data"
    )


def test_chart_section_metadata():
    s = chart_sections(ENTRY, CSV, META)[0]
    assert s.kind == "chart" and s.year == 2023 and s.page is None
    assert s.url == "https://ourworldindata.org/grapher/annual-co2-emissions-per-country?country=IND"


def test_chart_summary_has_start_milestones_and_latest():
    from ingest.owid_charts import chart_summaries

    csv_text = CSV + "India,IND,2003,1100000000\nIndia,IND,2005,1200000000\n"
    [india, world] = chart_summaries(ENTRY, csv_text, META)
    assert india.heading == "Annual CO₂ emissions · India · summary"
    assert india.text == ("India · Annual CO₂ emissions · trend 2000–2023 · 2000: 1.0 billion tonnes · "
                          "2005: 1.2 billion tonnes · 2023: 3.1 billion tonnes (latest) · "
                          "source: Global Carbon Budget (2026) via Our World in Data")
    assert india.kind == "chart" and india.year == 2023 and india.url.endswith("?country=IND")
    assert world.text.startswith("World · Annual CO₂ emissions · trend 2023–2023")


def test_chart_summary_says_what_the_measure_is():
    from ingest.owid_charts import chart_summaries

    meta = {**META, "chart": {**META["chart"], "subtitle": "Difference from the 1861-1890 average, in degrees Celsius."}}
    india = chart_summaries(ENTRY, CSV, meta)[0]
    assert " · about this measure: Difference from the 1861-1890 average, in degrees Celsius. · source: " in india.text


def test_chart_summary_includes_chart_title_when_it_differs():
    from ingest.owid_charts import chart_summaries

    meta = {**META, "chart": {**META["chart"], "title": "Temperature change relative to the pre-industrial period",
                              "subtitle": "Difference from the 1861-1890 average."}}
    india = chart_summaries(ENTRY, CSV, meta)[0]
    assert " · about this measure: Temperature change relative to the pre-industrial period. Difference from the 1861-1890 average. · " in india.text
