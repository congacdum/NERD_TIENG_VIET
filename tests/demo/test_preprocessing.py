"""Unit tests for Vietnamese preprocessing, exact offsets, date rules, and HTML escaping."""

from __future__ import annotations

import unicodedata

import pytest

from ner.demo.inference import EntityRecord
from ner.demo.preprocessing import PreprocessingError, preprocess_text
from ner.demo.rendering import render_bio_cards, render_highlighted_text, render_token_chips


def test_empty_and_oversized_inputs_rejected():
    with pytest.raises(PreprocessingError):
        preprocess_text("   \n\t  ", input_mode="natural", tokenization_level="word")

    with pytest.raises(PreprocessingError):
        preprocess_text("a " * 1200, input_mode="natural", tokenization_level="word")


def test_natural_word_segmentation_preserves_diacritics_punctuation_and_offsets():
    text = "Nguyễn Văn An   năm nay 25 tuổi, đang điều trị tại Bệnh viện Bạch Mai ở Hà Nội."
    res = preprocess_text(text, input_mode="natural", tokenization_level="word")

    assert res.offset_mapping_ok is True
    assert res.tokenization_level == "word"
    assert len(res.tokens) >= 8
    # Every aligned token must recover its exact slice (modulo "_" <-> whitespace) in original text.
    for tok in res.tokens:
        raw_slice = text[tok.char_start : tok.char_end]
        assert raw_slice
        assert raw_slice.replace("_", " ").split() == tok.text.replace("_", " ").split()


def test_nfd_unicode_normalization_maps_back_to_original_offsets():
    raw_nfd = unicodedata.normalize("NFD", "Bệnh nhân tại Hà Nội ngày 02/03/2021.")
    res = preprocess_text(raw_nfd, input_mode="natural", tokenization_level="word")

    assert res.offset_mapping_ok is True
    assert "02/03/2021" in res.token_texts
    date_tok = next(t for t in res.tokens if t.text == "02/03/2021")
    assert raw_nfd[date_tok.char_start : date_tok.char_end] == "02/03/2021"

    loc_tok = next(t for t in res.tokens if "Hà" in t.text)
    sliced = raw_nfd[loc_tok.char_start : loc_tok.char_end]
    assert unicodedata.normalize("NFC", sliced).replace(" ", "_") == loc_tok.text


def test_contiguous_slash_dates_rejoined_but_spaced_dates_kept_separate():
    contiguous = "Bệnh nhân nhập viện ngày 15/03/2020 và xuất viện 2/3."
    res_c = preprocess_text(contiguous, input_mode="natural", tokenization_level="word")
    assert "15/03/2020" in res_c.token_texts
    assert "2/3" in res_c.token_texts
    d1 = next(t for t in res_c.tokens if t.text == "15/03/2020")
    assert contiguous[d1.char_start : d1.char_end] == "15/03/2020"

    spaced = "Bệnh nhân nhập viện ngày 15 / 03 / 2020."
    res_s = preprocess_text(spaced, input_mode="natural", tokenization_level="word")
    assert "15/03/2020" not in res_s.token_texts
    assert ["15", "/", "03", "/", "2020"] == res_s.token_texts[-6:-1]


def test_repeated_tokens_keep_distinct_character_offsets():
    text = "Hà Nội có ca mới tại Hà Nội hôm nay."
    res = preprocess_text(text, input_mode="natural", tokenization_level="word")
    hn_tokens = [t for t in res.tokens if t.text == "Hà_Nội"]
    assert len(hn_tokens) == 2
    assert hn_tokens[0].char_end < hn_tokens[1].char_start
    assert text[hn_tokens[0].char_start : hn_tokens[0].char_end] == "Hà Nội"
    assert text[hn_tokens[1].char_start : hn_tokens[1].char_end] == "Hà Nội"

    # Highlighting only the second occurrence must NOT color the first occurrence.
    only_second = [
        EntityRecord(
            text="Hà Nội",
            entity_type="LOCATION",
            token_start=4,
            token_end=5,
            char_start=hn_tokens[1].char_start,
            char_end=hn_tokens[1].char_end,
            raw_token_text="Hà_Nội",
        )
    ]
    rendered = render_highlighted_text(text, only_second, offset_mapping_ok=True)
    assert rendered.count("<mark ") == 1


def test_syllable_and_presegmented_modes():
    natural = "Nguyễn Văn An ngày 15/03/2020 đạt 37.5 độ."
    syl = preprocess_text(natural, input_mode="natural", tokenization_level="syllable")
    assert syl.token_texts == ["Nguyễn", "Văn", "An", "ngày", "15/03/2020", "đạt", "37.5", "độ", "."]

    pre = "Nguyễn_Văn_An tại Hà_Nội ."
    word_pre = preprocess_text(pre, input_mode="presegmented", tokenization_level="word")
    assert word_pre.token_texts == ["Nguyễn_Văn_An", "tại", "Hà_Nội", "."]

    syl_pre = preprocess_text(pre, input_mode="presegmented", tokenization_level="syllable")
    assert syl_pre.token_texts == ["Nguyễn", "Văn", "An", "tại", "Hà", "Nội", "."]
    assert any("âm tiết" in w for w in syl_pre.warnings)


def test_html_escaping_prevents_script_injection_and_disables_unmapped_highlight():
    payload = '<script>alert("xss")</script> ở Hà Nội'
    tokens = ["<script>", "alert", "ở", "Hà_Nội"]
    labels = ["O", "O", "O", "B-LOCATION"]

    chips_html = render_token_chips(tokens)
    bio_html = render_bio_cards(tokens, labels)
    assert "<script>" not in chips_html
    assert "&lt;script&gt;" in chips_html
    assert "<script>" not in bio_html
    assert "&lt;script&gt;" in bio_html
    # Token "O" must also be rendered
    assert bio_html.count('class="ner-bio-card"') == 4

    hl_unmapped = render_highlighted_text(payload, [], offset_mapping_ok=False)
    assert "<script>" not in hl_unmapped
    assert "<mark" not in hl_unmapped
