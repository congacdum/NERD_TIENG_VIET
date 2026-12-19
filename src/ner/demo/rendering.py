"""Safe, HTML-escaped visualization renderers for tokens, BIO cards, and highlighted text."""

from __future__ import annotations

import html
from typing import Iterable, Sequence

from .constants import ENTITY_ORDER, ENTITY_STYLES
from .inference import EntityRecord


def get_custom_css() -> str:
    """Clean, high-contrast academic light styling suited for laptops and projectors."""
    return """
<style>
.ner-subtitle {
    color: #57606a;
    font-size: 0.96rem;
    margin-top: -0.4rem;
    margin-bottom: 1rem;
}
.ner-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0.4rem 0 0.85rem 0;
}
.ner-legend-item {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 6px;
    border: 1px solid;
    font-size: 0.85rem;
    font-weight: 500;
    line-height: 1.3;
}
.ner-legend-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.8rem;
    font-weight: 700;
}
.ner-token-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0.5rem 0 0.75rem 0;
}
.ner-token-chip {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 5px 10px;
    border-radius: 6px;
    background-color: #f6f8fa;
    border: 1px solid #d0d7de;
    color: #1f2328;
    font-size: 0.96rem;
    line-height: 1.35;
}
.ner-token-idx {
    color: #6e7781;
    font-size: 0.75rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.ner-bio-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 0.5rem 0 0.75rem 0;
}
.ner-bio-card {
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    min-width: 58px;
    padding: 6px 10px;
    border-radius: 7px;
    border: 1.5px solid #d0d7de;
    background-color: #f6f8fa;
    color: #1f2328;
}
.ner-bio-card.is-invalid {
    border: 2px dashed #dc2626 !important;
}
.ner-bio-tok {
    font-size: 0.98rem;
    font-weight: 600;
    line-height: 1.35;
    word-break: keep-all;
}
.ner-bio-tag {
    margin-top: 4px;
    padding: 1px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.78rem;
    font-weight: 700;
    line-height: 1.25;
}
.ner-input-display {
    padding: 12px 16px;
    border-radius: 8px;
    border: 1px solid #d0d7de;
    background-color: #f8fafc;
    color: #1f2328;
    font-size: 1.02rem;
    line-height: 1.6;
    margin-bottom: 0.75rem;
    word-wrap: break-word;
    overflow-wrap: break-word;
}
.ner-highlight-box {
    padding: 16px 18px;
    border-radius: 8px;
    border: 1px solid #d0d7de;
    background-color: #ffffff;
    color: #1f2328;
    font-size: 1.08rem;
    line-height: 2.25;
    word-wrap: break-word;
    overflow-wrap: break-word;
}
.ner-ent {
    display: inline;
    padding: 2px 7px;
    margin: 0 2px;
    border-radius: 5px;
    border: 1.5px solid;
    font-weight: 600;
    -webkit-box-decoration-break: clone;
    box-decoration-break: clone;
}
.ner-ent-badge {
    display: inline-block;
    margin-left: 5px;
    padding: 1px 6px;
    border-radius: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    vertical-align: middle;
}
</style>
""".strip()


def _entity_type_from_bio(tag: str) -> str | None:
    if not isinstance(tag, str) or tag == "O" or "-" not in tag:
        return None
    prefix, _, etype = tag.partition("-")
    if prefix in {"B", "I"} and etype in ENTITY_STYLES:
        return etype
    return None


def render_entity_legend() -> str:
    """Render the consistent 10-entity palette with both color and text names."""
    parts = ['<div class="ner-legend" role="list" aria-label="Bảng màu loại thực thể">']
    for etype in ENTITY_ORDER:
        st_cfg = ENTITY_STYLES[etype]
        parts.append(
            f'<span class="ner-legend-item" role="listitem" '
            f'style="background:{st_cfg["bg"]}; border-color:{st_cfg["border"]}; color:{st_cfg["text"]};">'
            f'<span class="ner-legend-code">{html.escape(etype)}</span>'
            f'<span>— {html.escape(st_cfg["vi_name"])}</span>'
            f"</span>"
        )
    parts.append("</div>")
    return "".join(parts)


def render_token_chips(tokens: Sequence[str]) -> str:
    """Render Step 1 token boxes with 0-based index badges (escaped)."""
    chips = ['<div class="ner-token-grid">']
    for idx, tok in enumerate(tokens):
        safe_tok = html.escape(tok, quote=True)
        chips.append(
            f'<span class="ner-token-chip" title="Token #{idx}">'
            f'<span class="ner-token-idx">{idx}</span>'
            f"<span>{safe_tok}</span>"
            f"</span>"
        )
    chips.append("</div>")
    return "".join(chips)


def render_bio_cards(
    tokens: Sequence[str],
    bio_labels: Sequence[str],
    *,
    invalid_token_indices: Iterable[int] = (),
) -> str:
    """Render Step 2 cards with token above and BIO label below, including all O tokens."""
    invalid_set = set(invalid_token_indices)
    cards = ['<div class="ner-bio-grid">']
    for idx, (tok, tag) in enumerate(zip(tokens, bio_labels)):
        etype = _entity_type_from_bio(tag)
        is_invalid = idx in invalid_set
        invalid_cls = " is-invalid" if is_invalid else ""
        title_text = (
            f"Token #{idx}: nhãn BIO '{tag}' vi phạm quy tắc IOB2"
            if is_invalid
            else f"Token #{idx}: {tag}"
        )
        safe_tok = html.escape(tok, quote=True)
        safe_tag = html.escape(f"{tag} (!)" if is_invalid else tag, quote=True)

        if etype is not None:
            st_cfg = ENTITY_STYLES[etype]
            card_style = (
                f'background-color:{st_cfg["bg"]}; border-color:{st_cfg["border"]}; '
                f'color:{st_cfg["text"]};'
            )
            tag_style = f'background-color:{st_cfg["badge_bg"]}; color:{st_cfg["badge_text"]};'
        else:
            card_style = "background-color:#f6f8fa; border-color:#d0d7de; color:#1f2328;"
            tag_style = "background-color:#eaeef2; color:#57606a;"

        cards.append(
            f'<div class="ner-bio-card{invalid_cls}" style="{card_style}" title="{html.escape(title_text, quote=True)}">'
            f'<span class="ner-bio-tok">{safe_tok}</span>'
            f'<span class="ner-bio-tag" style="{tag_style}">{safe_tag}</span>'
            f"</div>"
        )
    cards.append("</div>")
    return "".join(cards)


def render_readonly_input(text: str) -> str:
    """Render escaped read-only original input text for the comparison page."""
    return f'<div class="ner-input-display">{html.escape(text, quote=True)}</div>'


def render_highlighted_text(
    original_text: str,
    entities: Sequence[EntityRecord],
    *,
    offset_mapping_ok: bool = True,
) -> str:
    """Render Step 3 highlighted original text using strict verified character offsets."""
    if not offset_mapping_ok:
        return (
            '<div class="ner-highlight-box">'
            f"{html.escape(original_text, quote=True)}"
            "</div>"
        )

    ordered = sorted(entities, key=lambda e: (e.char_start, e.char_end))
    parts = ['<div class="ner-highlight-box">']
    cursor = 0
    text_len = len(original_text)

    for ent in ordered:
        start, end = ent.char_start, ent.char_end
        if start < cursor or start < 0 or end <= start or end > text_len:
            # Skip any out-of-order/invalid span safely instead of corrupting text.
            continue
        if start > cursor:
            parts.append(html.escape(original_text[cursor:start], quote=True))

        st_cfg = ENTITY_STYLES.get(
            ent.entity_type,
            {
                "vi_name": ent.entity_type,
                "bg": "#eaeef2",
                "border": "#57606a",
                "text": "#1f2328",
                "badge_bg": "#57606a",
                "badge_text": "#ffffff",
            },
        )
        safe_surface = html.escape(original_text[start:end], quote=True)
        safe_label = html.escape(ent.entity_type, quote=True)
        safe_title = html.escape(f"{ent.entity_type} ({st_cfg['vi_name']})", quote=True)
        parts.append(
            f'<mark class="ner-ent" title="{safe_title}" '
            f'style="background-color:{st_cfg["bg"]}; border-color:{st_cfg["border"]}; color:{st_cfg["text"]};">'
            f"{safe_surface}"
            f'<span class="ner-ent-badge" style="background-color:{st_cfg["badge_bg"]}; color:{st_cfg["badge_text"]};">'
            f"{safe_label}</span></mark>"
        )
        cursor = end

    if cursor < text_len:
        parts.append(html.escape(original_text[cursor:], quote=True))
    parts.append("</div>")
    return "".join(parts)
