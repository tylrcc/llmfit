"""Model-footprint estimation and a small catalog of popular local models.

Estimates are intentionally approximate and clearly labelled as such in the UI;
they exist to steer a download decision, not to predict memory to the megabyte.
Use ``llmfit bench`` for real measured numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

# Effective bits-per-weight for common GGUF quantizations, including the small
# overhead from metadata and unquantized tensors. Ordered best-quality first.
QUANT_BPW: dict[str, float] = {
    "F16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.6,
    "Q5_K_M": 5.7,
    "Q4_K_M": 4.8,
    "Q4_0": 4.5,
    "Q3_K_M": 3.9,
    "Q2_K": 3.1,
}

# Quality-ordered list (best -> smallest) used when searching for a quant.
QUANT_ORDER = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"]
DEFAULT_QUANT = "Q4_K_M"


@dataclass(frozen=True)
class CatalogModel:
    family: str
    params_b: float
    note: str = ""
    title: str = ""

    @property
    def label(self) -> str:
        if self.title:
            return self.title
        size = f"{self.params_b:g}B"
        return f"{self.family} {size}"


# A curated, deliberately small set of widely-used open models, by size class.
# ``params_b`` is the stored-weight count used for memory estimates. When that
# differs from the marketed size (n-gram tables, embedding-heavy edge models),
# ``title`` keeps the public name. Skip cloud-only tags.
CATALOG: list[CatalogModel] = [
    CatalogModel("Qwen3.5", 0.8, "tiny, runs anywhere"),
    CatalogModel("Qwen3.5", 2.0, "edge / CPU friendly"),
    CatalogModel("Qwen3.5", 4.0, "small assistant"),
    CatalogModel("Gemma 4", 5.1, "edge multimodal", title="Gemma 4 E2B"),
    CatalogModel("LFM2.5", 8.0, "fast tools on 8GB"),
    CatalogModel("Granite 4.2", 8.0, "enterprise / RAG"),
    CatalogModel("Gemma 4", 8.0, "small multimodal", title="Gemma 4 E4B"),
    CatalogModel("MiMo-V2.6", 9.0, "coding and agents"),
    CatalogModel("Qwen3.5", 9.0, "great all-rounder"),
    CatalogModel("Ornith-1.5", 9.0, "strong for its size"),
    CatalogModel("Gemma 4", 12.0, "quality mid-size"),
    CatalogModel("Phi-4", 14.0, "reasoning-tuned"),
    CatalogModel("GPT-OSS", 20.0, "OpenAI open-weight"),
    CatalogModel("Gemma 4", 26.0, "MoE workstation"),
    CatalogModel("Inkling 2 Mini", 26.0, "top single-GPU pick"),
    CatalogModel("Qwen3.8", 27.0, "best local all-rounder"),
    CatalogModel("Muse Glimmer", 30.0, "agent-tuned"),
    CatalogModel("Gemma 4", 31.0, "near-frontier dense"),
    CatalogModel("Qwen4", 57.0, "frontier MoE", title="Qwen4 35B-A3B"),
    CatalogModel("Llama 4 Scout", 109.0, "frontier-class, heavy"),
    CatalogModel("Qwen3.5", 122.0, "frontier MoE, heavy"),
]


def weights_gb(params_b: float, quant: str = DEFAULT_QUANT) -> float:
    """Approximate on-disk / weight memory for a model at a quantization."""
    bpw = QUANT_BPW.get(quant, QUANT_BPW[DEFAULT_QUANT])
    return params_b * bpw / 8.0


def kv_cache_gb(params_b: float, ctx: int = 4096) -> float:
    """Rough KV-cache size; scales with model size and context length."""
    return 0.5 * (params_b / 7.0) * (ctx / 4096.0)


def runtime_gb(params_b: float, quant: str = DEFAULT_QUANT, ctx: int = 4096) -> float:
    """Estimated total memory to *run* a model: weights + KV cache + overhead."""
    return weights_gb(params_b, quant) * 1.05 + kv_cache_gb(params_b, ctx)


# Fit classification ---------------------------------------------------------- #
COMFORTABLE = "comfortable"
TIGHT = "tight"
MAXED = "max"
WONT_FIT = "wont_fit"


def classify(footprint_gb: float, budget_gb: float) -> str:
    if budget_gb <= 0:
        return WONT_FIT
    ratio = footprint_gb / budget_gb
    if ratio <= 0.60:
        return COMFORTABLE
    if ratio <= 0.85:
        return TIGHT
    if ratio <= 1.0:
        return MAXED
    return WONT_FIT


def best_quant_for(params_b: float, budget_gb: float, ctx: int = 4096) -> str | None:
    """Highest-quality quant whose runtime footprint fits the budget, if any."""
    for quant in QUANT_ORDER:
        if runtime_gb(params_b, quant, ctx) <= budget_gb:
            return quant
    return None
