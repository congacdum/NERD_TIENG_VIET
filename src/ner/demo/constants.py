"""Constants, accessible entity color palette, model registry, and synthetic examples."""

from __future__ import annotations

from dataclasses import dataclass

from ner.evaluation.schema import PHONER_ENTITY_TYPES

MAX_INPUT_CHARS = 2000
MAX_INPUT_TOKENS = 250

ENTITY_ORDER: tuple[str, ...] = tuple(PHONER_ENTITY_TYPES)

# High-contrast pastel palette for both laptop screens and classroom projectors.
# Every entity type uses distinct background, border, dark text, and badge styling.
ENTITY_STYLES: dict[str, dict[str, str]] = {
    "NAME": {
        "vi_name": "Tên người",
        "color_name": "Xanh dương",
        "bg": "#dbeafe",
        "border": "#2563eb",
        "text": "#1e3a8a",
        "badge_bg": "#1d4ed8",
        "badge_text": "#ffffff",
    },
    "AGE": {
        "vi_name": "Tuổi",
        "color_name": "Vàng",
        "bg": "#fef3c7",
        "border": "#d97706",
        "text": "#78350f",
        "badge_bg": "#b45309",
        "badge_text": "#ffffff",
    },
    "GENDER": {
        "vi_name": "Giới tính",
        "color_name": "Hồng",
        "bg": "#fce7f3",
        "border": "#db2777",
        "text": "#831843",
        "badge_bg": "#be185d",
        "badge_text": "#ffffff",
    },
    "JOB": {
        "vi_name": "Nghề nghiệp",
        "color_name": "Cam",
        "bg": "#ffedd5",
        "border": "#ea580c",
        "text": "#7c2d12",
        "badge_bg": "#c2410c",
        "badge_text": "#ffffff",
    },
    "LOCATION": {
        "vi_name": "Địa điểm",
        "color_name": "Xanh lá",
        "bg": "#dcfce7",
        "border": "#16a34a",
        "text": "#14532d",
        "badge_bg": "#15803d",
        "badge_text": "#ffffff",
    },
    "ORGANIZATION": {
        "vi_name": "Tổ chức",
        "color_name": "Tím",
        "bg": "#f3e8ff",
        "border": "#9333ea",
        "text": "#581c87",
        "badge_bg": "#7e22ce",
        "badge_text": "#ffffff",
    },
    "DATE": {
        "vi_name": "Ngày tháng",
        "color_name": "Xanh ngọc",
        "bg": "#ccfbf1",
        "border": "#0d9488",
        "text": "#134e4a",
        "badge_bg": "#0f766e",
        "badge_text": "#ffffff",
    },
    "PATIENT_ID": {
        "vi_name": "Mã bệnh nhân",
        "color_name": "Xanh đậm",
        "bg": "#e0e7ff",
        "border": "#4338ca",
        "text": "#312e81",
        "badge_bg": "#3730a3",
        "badge_text": "#ffffff",
    },
    "SYMPTOM_AND_DISEASE": {
        "vi_name": "Triệu chứng và bệnh",
        "color_name": "Đỏ",
        "bg": "#fee2e2",
        "border": "#dc2626",
        "text": "#7f1d1d",
        "badge_bg": "#b91c1c",
        "badge_text": "#ffffff",
    },
    "TRANSPORTATION": {
        "vi_name": "Phương tiện di chuyển",
        "color_name": "Nâu",
        "bg": "#efe3d6",
        "border": "#92400e",
        "text": "#451a03",
        "badge_bg": "#78350f",
        "badge_text": "#ffffff",
    },
}


@dataclass(frozen=True)
class ModelSpec:
    """Static metadata describing one integrated NER model."""

    key: str
    display_name: str
    short_name: str
    family: str  # "bilstm_crf" | "phobert" | "llm"
    tokenization_level: str  # "word" | "syllable"
    artifact_relpath: str
    default_selected: bool
    compare_default: bool
    execution_order: int
    description: str


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="bilstm_crf_full",
        display_name="BiLSTM-CRF + Character CNN",
        short_name="BiLSTM-CRF Full",
        family="bilstm_crf",
        tokenization_level="word",
        artifact_relpath="checkpoints/bilstm_crf/full/best.pt",
        default_selected=False,
        compare_default=True,
        execution_order=1,
        description="Huấn luyện từ đầu ở mức từ (Word Embedding + Character CNN + BiLSTM + CRF tự cài đặt).",
    ),
    ModelSpec(
        key="bilstm_crf_no_char",
        display_name="BiLSTM-CRF không Character CNN",
        short_name="BiLSTM-CRF No Char",
        family="bilstm_crf",
        tokenization_level="word",
        artifact_relpath="checkpoints/bilstm_crf/no_char/best.pt",
        default_selected=False,
        compare_default=True,
        execution_order=2,
        description="Biến thể ablation ở mức từ chỉ dùng Word Embedding + BiLSTM + CRF.",
    ),
    ModelSpec(
        key="bilstm_crf_syllable",
        display_name="BiLSTM-CRF mức âm tiết",
        short_name="BiLSTM-CRF Syllable Full",
        family="bilstm_crf",
        tokenization_level="syllable",
        artifact_relpath="checkpoints/bilstm_crf/syllable_full_seed42/best.pt",
        default_selected=False,
        compare_default=False,
        execution_order=3,
        description="BiLSTM-CRF + Character CNN huấn luyện ở mức âm tiết (không dùng dấu gạch dưới nối từ).",
    ),
    ModelSpec(
        key="phobert_base_v1",
        display_name="PhoBERT-base Fine-tuned",
        short_name="PhoBERT-base v1",
        family="phobert",
        tokenization_level="word",
        artifact_relpath="checkpoints/phobert/base_v1_seed42_r01/best.pt",
        default_selected=True,
        compare_default=True,
        execution_order=4,
        description="vinai/phobert-base tinh chỉnh với first-subword alignment và linear classifier.",
    ),
    ModelSpec(
        key="qwen25_7b_ollama",
        display_name="Qwen2.5-7B Few-shot",
        short_name="Qwen2.5-7B (Ollama)",
        family="llm",
        tokenization_level="word",
        artifact_relpath="configs/llm/qwen25_7b_ollama.yaml",
        default_selected=False,
        compare_default=False,
        execution_order=5,
        description="Mô hình ngôn ngữ lớn cục bộ qua Ollama (Q4_K_M), 5-shot JSON schema từ tập train.",
    ),
    ModelSpec(
        key="qwen25_1p5b_fp16",
        display_name="Qwen2.5-1.5B Few-shot",
        short_name="Qwen2.5-1.5B (HF FP16)",
        family="llm",
        tokenization_level="word",
        artifact_relpath="configs/llm/qwen25_1p5b_fp16.yaml",
        default_selected=False,
        compare_default=False,
        execution_order=6,
        description="Mô hình thử nghiệm nhỏ chạy qua Hugging Face Transformers cục bộ (FP16).",
    ),
)

MODEL_SPEC_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}
MODEL_SPEC_BY_NAME: dict[str, ModelSpec] = {spec.display_name: spec for spec in MODEL_SPECS}

# Purely synthetic Vietnamese sample sentences (not copied from PhoNER_COVID19).
SYNTHETIC_EXAMPLES: tuple[dict[str, str], ...] = (
    {
        "title": "Bệnh nhân & bệnh viện",
        "natural": "Nguyễn Văn An năm nay 25 tuổi, đang điều trị tại Bệnh viện Bạch Mai ở Hà Nội.",
        "presegmented": "Nguyễn_Văn_An năm_nay 25 tuổi , đang điều_trị tại Bệnh_viện Bạch_Mai ở Hà_Nội .",
    },
    {
        "title": "Mã BN, nghề nghiệp & triệu chứng",
        "natural": "Bệnh nhân BN999 (nữ, 32 tuổi, giáo viên) bay chuyến VN123 ngày 15/03/2020 có triệu chứng sốt và ho khan.",
        "presegmented": "Bệnh_nhân BN999 ( nữ , 32 tuổi , giáo_viên ) bay chuyến VN123 ngày 15/03/2020 có triệu_chứng sốt và ho khan .",
    },
    {
        "title": "Thực thể lặp lại nhiều vị trí",
        "natural": "Hà Nội ghi nhận thêm một ca tại Hà Nội sau khi người này rời Đà Nẵng đến Hà Nội ngày 05/04/2021.",
        "presegmented": "Hà_Nội ghi_nhận thêm một ca tại Hà_Nội sau khi người này rời Đà_Nẵng đến Hà_Nội ngày 05/04/2021 .",
    },
    {
        "title": "Tổ chức & địa điểm",
        "natural": "Bộ Y tế phối hợp với Bệnh viện Chợ Rẫy tại TP. Hồ Chí Minh tổ chức tập huấn phòng dịch.",
        "presegmented": "Bộ Y_tế phối_hợp với Bệnh_viện Chợ_Rẫy tại TP. Hồ_Chí_Minh tổ_chức tập_huấn phòng dịch .",
    },
    {
        "title": "Câu không có thực thể",
        "natural": "Hôm nay thời tiết mát mẻ và mọi người đều đi làm đúng giờ.",
        "presegmented": "Hôm_nay thời_tiết mát_mẻ và mọi người đều đi làm đúng giờ .",
    },
)
