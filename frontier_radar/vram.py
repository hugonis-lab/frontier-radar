"""Model weight VRAM footprint estimation and hardware tier classification."""

from __future__ import annotations

import re
from typing import Any

from .models import HardwareTier

_BYTES_PER_DTYPE: dict[str, float] = {
    "F64": 8.0,
    "I64": 8.0,
    "U64": 8.0,
    "F32": 4.0,
    "I32": 4.0,
    "U32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "I16": 2.0,
    "U16": 2.0,
    "F8_E4M3": 1.0,
    "F8_E5M2": 1.0,
    "I8": 1.0,
    "U8": 1.0,
    "F4": 0.5,
    "U4": 0.5,
    "I4": 0.5,
}

_FOUR_BIT_MARKERS = re.compile(
    r"(?:nvfp4|mxfp4|fp4|w4a16|w4a8|int4|gptq|awq|q4_k|iq4|exl2|exl3|4bit|bnb-4bit)",
    re.IGNORECASE,
)
_EIGHT_BIT_MARKERS = re.compile(
    r"(?:mxfp8|fp8|w8a8|int8|q8_0|q8_k|8bit)",
    re.IGNORECASE,
)
_RE_QUANT_BYTES: tuple[tuple[re.Pattern[str], float], ...] = (
    (re.compile(r"(?:iq2|q2_k|2bit|2bpw)", re.IGNORECASE), 0.35),
    (re.compile(r"(?:iq3|q3_k|3bit|3bpw)", re.IGNORECASE), 0.46),
    (re.compile(r"(?:nvfp4|mxfp4|fp4|w4a16|int4|gptq|awq|q4_k|iq4|4bit|4bpw)", re.IGNORECASE), 0.58),
    (re.compile(r"(?:q5_k|5bit|5bpw)", re.IGNORECASE), 0.70),
    (re.compile(r"(?:q6_k|6bit|6bpw)", re.IGNORECASE), 0.82),
    (re.compile(r"(?:mxfp8|fp8|w8a8|int8|q8_0|8bit)", re.IGNORECASE), 1.06),
    (re.compile(r"(?:bf16|fp16|f16)", re.IGNORECASE), 2.05),
)
# Matches e.g. "7B", "14B", "27B", "32B", "8x7B", "26.4B"
_RE_MOE_PARAMS = re.compile(r"\b(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB]\b")
_RE_DENSE_PARAMS = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_RE_GGUF_HINT = re.compile(r"\bgguf\b", re.IGNORECASE)
_GIB = 1024.0 ** 3


def _quant_bytes_per_param(text: str) -> tuple[float, bool]:
    for pat, bpp in _RE_QUANT_BYTES:
        if pat.search(text):
            return bpp, True
    if _RE_GGUF_HINT.search(text):
        # Standard GGUF repo usually ships Q4_K_M as its primary local quant target.
        return 0.58, True
    return 2.0, False


def estimate_model_vram_gb(
    model_id: str,
    *,
    tags: list[str] | None = None,
    safetensors: dict[str, Any] | None = None,
    gguf: dict[str, Any] | None = None,
) -> tuple[float | None, str]:
    """Estimate model weight footprint in GiB and return (vram_gb, source_label).

    Prefers exact HuggingFace `safetensors.parameters` / `gguf` metadata when present,
    falling back to parameter-count + quant-tag heuristics from the model ID and tags.
    """
    tag_str = " ".join(str(t) for t in (tags or []))
    hint_text = f"{model_id} {tag_str}"
    is_four_bit = bool(_FOUR_BIT_MARKERS.search(hint_text))

    # 1. Exact HuggingFace safetensors parameter breakdown
    if isinstance(safetensors, dict):
        params = safetensors.get("parameters")
        if isinstance(params, dict) and params:
            total_bytes = 0.0
            for dtype_raw, count_raw in params.items():
                try:
                    count = float(count_raw)
                except (TypeError, ValueError):
                    continue
                if count <= 0:
                    continue
                dtype = str(dtype_raw).upper()
                # Many FP4/W4A16 repos pack 2x 4-bit weights into U8/I32 tensors.
                if dtype in ("U8", "I8") and is_four_bit:
                    bpp = 0.55
                elif dtype == "I32" and is_four_bit:
                    # GPTQ/AWQ int4 weights are often packed 8 per I32 (4 bytes / 8 = 0.5 B/param,
                    # reported as I32 element count -> 4 bytes per packed I32 element).
                    bpp = 4.0
                else:
                    bpp = _BYTES_PER_DTYPE.get(dtype, 2.0)
                total_bytes += count * bpp
            if total_bytes > 0:
                return round(total_bytes / _GIB, 2), "safetensors"
        total_raw = safetensors.get("total")
        try:
            total_params = float(total_raw) if total_raw is not None else 0.0
        except (TypeError, ValueError):
            total_params = 0.0
        if total_params > 1e6:
            bpp, _ = _quant_bytes_per_param(hint_text)
            return round((total_params * bpp) / _GIB, 2), "safetensors_total"

    # 2. HuggingFace GGUF metadata
    if isinstance(gguf, dict):
        total_raw = gguf.get("total")
        try:
            total_params = float(total_raw) if total_raw is not None else 0.0
        except (TypeError, ValueError):
            total_params = 0.0
        if total_params > 1e6:
            bpp, _ = _quant_bytes_per_param(hint_text)
            return round((total_params * bpp) / _GIB, 2), "gguf"

    # 3. Name + tag parameter heuristic (e.g. "Qwen3-14B-AWQ", "8x7B-GGUF")
    params_b: float | None = None
    m_moe = _RE_MOE_PARAMS.search(model_id)
    if m_moe:
        try:
            params_b = float(m_moe.group(1)) * float(m_moe.group(2))
        except ValueError:
            params_b = None
    if params_b is None:
        m_dense = _RE_DENSE_PARAMS.search(model_id)
        if m_dense:
            try:
                val = float(m_dense.group(1))
                if 0.3 <= val <= 1000.0:
                    params_b = val
            except ValueError:
                params_b = None

    if params_b is not None:
        bpp, has_quant = _quant_bytes_per_param(hint_text)
        # If no explicit quant is present in the name, still estimate standard weight size.
        est_gb = (params_b * 1e9 * bpp) / _GIB
        src = "name_quant_heuristic" if has_quant else "name_bf16_heuristic"
        return round(est_gb, 2), src

    return None, ""


def classify_hardware_tiers(
    vram_gb: float | None,
    tiers: list[HardwareTier],
) -> list[str]:
    """Return matching tier descriptors for an estimated model weight footprint."""
    if vram_gb is None or vram_gb <= 0:
        return []
    matched: list[str] = []
    for tier in tiers:
        if vram_gb <= tier.max_vram_gb:
            matched.append(tier.id)
        elif tier.dual_max_vram_gb is not None and vram_gb <= tier.dual_max_vram_gb:
            matched.append(f"{tier.id}:dual")
    return matched


def max_supported_vram_gb(tiers: list[HardwareTier]) -> float:
    """Return the largest VRAM ceiling across configured hardware tiers."""
    if not tiers:
        return 48.0
    caps: list[float] = []
    for t in tiers:
        caps.append(float(t.max_vram_gb))
        if t.dual_max_vram_gb is not None:
            caps.append(float(t.dual_max_vram_gb))
    return max(caps) if caps else 48.0
