"""Unit and integration tests for `pdf2epub-hl` extractor, policy, emitter, and auditor."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from hl.harness import measure_policy, run_dev_eval
from pdf2epub.audit import audit_epub
from pdf2epub.emitter import _join_lines_dehyphen, _normalize_url
from pdf2epub.extract import base_font, decode_span_text, has_pua_or_control
from task.adapter import VALID_ACTIONS, load_dev_samples, load_golden_samples

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_glyph_decoding_and_ligatures() -> None:
    assert base_font("ABCDEF+CMR10") == "CMR10"
    assert base_font("Georgia") == "Georgia"
    assert decode_span_text("ABCDEF+Pxmia", "1", {}) == "g"
    assert decode_span_text("zplx-regular", "\x03", {}) == "="
    assert decode_span_text("stmary10", "#JK", {}) == "⨟⟦⟧"
    assert decode_span_text("CMSY10", "7→", {}) == "↦"
    assert decode_span_text("CMR10", "ef\ufb01cient \u0338=", {}) == "efficient ≠"
    assert has_pua_or_control("\ue001") is True
    assert has_pua_or_control("clean ascii + ⨟") is False


def test_dehyphenation_and_url_normalization() -> None:
    assert _join_lines_dehyphen(["trans\u2010", "former"]) == "transformer"
    assert _join_lines_dehyphen(["self-", "attention"]) == "self-attention"
    assert _join_lines_dehyphen(["algorith-", "mic"]) == "algorithmic"
    assert _normalize_url("arXiv:1803.05316") == "https://arxiv.org/abs/1803.05316"
    assert _normalize_url("https://example.org") == "https://example.org"


def test_dev_and_golden_datasets_are_copyright_free() -> None:
    dev = load_dev_samples()
    golden = load_golden_samples(REPO_ROOT / "task" / "golden.json")
    assert len(dev) >= 250
    assert len(golden) >= 15

    # Ensure zero string/text fields leak into numeric/boolean `obs`
    extra: list = []
    manning_path = REPO_ROOT / "referee" / "heldout_manning.json"
    if manning_path.exists():
        extra = load_golden_samples(manning_path)
    for sample in dev + golden + extra:
        assert sample.target in VALID_ACTIONS
        for k, v in sample.obs.items():
            assert isinstance(v, (int, float)), f"Non-numeric feature {k!r}={v!r} in {sample.sample_id}"

    # Ensure both train and unseen-producer val splits are present
    splits = {s.metadata.get("split") for s in dev}
    assert splits == {"train", "val"}


def test_policy_passes_all_golden_regressions(tmp_path: Path) -> None:
    report = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Pytest golden & latency check",
        structure_tag="pytest",
        ledger_dir=tmp_path / "ledger",
        dry_run=True,
    )
    assert report.record.golden_passed == report.record.golden_total
    assert report.record.p95_latency_ms <= 2.0
    metrics = measure_policy(REPO_ROOT / "policy" / "current.py")
    assert metrics.bytes > 0


def test_epub_auditor_catches_valid_and_broken_epubs(tmp_path: Path) -> None:
    good = tmp_path / "good.epub"
    with zipfile.ZipFile(good, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "OEBPS/content.opf",
            '<package xmlns="http://www.idpf.org/2007/opf"><manifest>'
            '<item id="c1" href="ch01.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest></package>",
        )
        zf.writestr(
            "OEBPS/ch01.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<h1 id="p-1">Title</h1><p><a href="#p-1">back</a></p></body></html>',
        )
    res_good = audit_epub(good)
    assert res_good.passed is True
    assert res_good.total_internal_links == 1

    bad = tmp_path / "bad.epub"
    with zipfile.ZipFile(bad, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "OEBPS/ch01.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
            '<p id="dup">A</p><p id="dup"><a href="#missing">7→</a></p></body></html>',
        )
    res_bad = audit_epub(bad)
    assert res_bad.passed is False
    assert len(res_bad.dup_ids) == 1
    assert len(res_bad.broken_links) == 1
    assert res_bad.garble_hits["cmsy_mapsto_garble"] == 1
    assert json.dumps(res_bad.garble_hits)


def test_monotonic_toc_filters_corrupt_bookmarks() -> None:
    from pdf2epub.emitter import _monotonic_toc_starts

    corrupt_toc = [
        [1, "Preface", 4],
        [1, "Ch 1", 11],
        [1, "Ch 2 corrupt backjump", 3],
        [1, "Ch 3 corrupt spike", 231],
        [1, "Ch 4", 61],
        [1, "Ch 5", 71],
        [1, "Ch 6", 123],
        [1, "Ch 11", 231],
        [1, "Ch 12", 259],
    ]
    starts = _monotonic_toc_starts(corrupt_toc, n_pages=300)
    pages = [p for p, _ in starts]
    assert pages == sorted(set(pages))
    assert pages == [0, 3, 10, 60, 70, 122, 230, 258]


def test_qa_scorecard_flags_duplicate_pages(tmp_path: Path) -> None:
    from pdf2epub.qa import score_epub_quality

    dup_ep = tmp_path / "dup_pages.epub"
    with zipfile.ZipFile(dup_ep, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "OEBPS/content.opf",
            '<package xmlns="http://www.idpf.org/opf"><manifest>'
            '<item id="c1" href="ch01.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="ch02.xhtml" media-type="application/xhtml+xml"/>'
            "</manifest></package>",
        )
        zf.writestr(
            "OEBPS/ch01.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><span id="p-10"/><p>Hello world</p></body></html>',
        )
        zf.writestr(
            "OEBPS/ch02.xhtml",
            '<html xmlns="http://www.w3.org/1999/xhtml"><body><span id="p-10"/><p>Hello world</p></body></html>',
        )
    rep = score_epub_quality(dup_ep)
    assert rep.dup_page_anchors == 1
    assert "DUP_PAGES" in rep.flags
    assert rep.ok is False

