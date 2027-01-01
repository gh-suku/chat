"""Unit tests for Phase 6 Day 29 HTML extraction and content cleaning."""

from __future__ import annotations

from pixir.search.cleaner import CleanPageConfig, clean_extracted_text
from pixir.search.extractor import extract_html

SAMPLE_HTML = """<!DOCTYPE html>
<html>
<head>
  <title>Solar Energy Basics - Demo Site</title>
  <style>.hidden { display: none; }</style>
  <script>console.log("tracking secret script");</script>
</head>
<body>
  <nav><a href="/home">Home</a><a href="/login">Login</a></nav>
  <main>
    <article>
      <h1>How Solar Panels Work</h1>
      <p>Solar panels convert sunlight directly into electricity using photovoltaic cells made of silicon.</p>
      <div class="ad-slot">BUY CHEAP GADGETS NOW!</div>
      <p>When photons strike the silicon layer, electrons are knocked loose and create an electric current.</p>
      <p>When photons strike the silicon layer, electrons are knocked loose and create an electric current.</p>
      <p>Accept all cookies to continue browsing our site.</p>
    </article>
  </main>
  <aside>Related links you should ignore.</aside>
  <footer>Copyright © 2027 Demo Site. All rights reserved.</footer>
</body>
</html>
"""


def test_extractor_strips_scripts_nav_ads_and_footer_keeping_article() -> None:
    page = extract_html(SAMPLE_HTML, url="https://example.com/solar")
    assert page.title == "Solar Energy Basics - Demo Site"
    assert page.used_main_region is True
    assert "How Solar Panels Work" in page.headings
    assert "photovoltaic cells" in page.text
    assert "tracking secret script" not in page.text
    assert "display: none" not in page.text
    assert "BUY CHEAP GADGETS" not in page.text
    assert "Login" not in page.text
    assert "Related links" not in page.text
    assert "All rights reserved" not in page.text


def test_cleaner_drops_boilerplate_duplicates_and_low_quality_pages() -> None:
    page = extract_html(SAMPLE_HTML, url="https://example.com/solar")
    cleaned = clean_extracted_text(page.text, CleanPageConfig(min_words=10))
    assert cleaned.passed_quality is True
    assert cleaned.dropped_boilerplate_lines >= 1
    assert cleaned.dropped_duplicate_lines >= 1
    assert "Accept all cookies" not in cleaned.text
    # Repeated paragraph kept only once.
    assert cleaned.text.count("electrons are knocked loose") == 1

    # Garbage / too short pages rejected cleanly.
    assert clean_extracted_text("hi there", CleanPageConfig(min_words=10)).passed_quality is False
    assert clean_extracted_text("12345 67890 !!! ### $$$ %%% ^^^ &&& *** ((( )))", CleanPageConfig(min_words=5)).passed_quality is False
