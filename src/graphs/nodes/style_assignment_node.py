"""节点：固定风格分配

把可用素材分配到宠物买手店固定 Shopify 风格，避免所有图片都被修成白底图。
"""
import logging
from collections import Counter
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import StyleAssignmentInput, StyleAssignmentOutput

logger = logging.getLogger(__name__)

STYLE_BY_ROLE = {
    "main": "studio_clean",
    "collection": "studio_clean",
    "banner": "banner_whitespace",
    "home": "banner_whitespace",
    "lifestyle": "pet_lifestyle",
    "mood": "pet_lifestyle",
    "scene": "pet_lifestyle",
    "detail": "detail_editorial",
    "selling_point": "detail_editorial",
    "gallery": "detail_editorial",
}


def _score(item: Dict[str, Any], key: str) -> float:
    try:
        return float(item.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _roles(item: Dict[str, Any]) -> List[str]:
    roles = item.get("usable_roles")
    if isinstance(roles, list):
        return [str(r) for r in roles if r]
    usage = str(item.get("usage", "") or "")
    return [usage] if usage else ["detail"]


def _choose_role(item: Dict[str, Any]) -> str:
    roles = _roles(item)
    if "main" in roles and _score(item, "quality_score") >= 78:
        return "main"
    if "banner" in roles and _score(item, "style_potential_score") >= 72:
        return "banner"
    if any(role in roles for role in ("lifestyle", "mood", "scene")):
        return "lifestyle"
    if any(role in roles for role in ("detail", "selling_point", "gallery")):
        return "detail"
    return "reference_only" if "reference_only" in roles else "detail"


# 品类关键词 → 背景色调适配（买手店多品牌多品类，按品类微调背景避免千篇一律）
_CATEGORY_BG = {
    # 深色/暗色产品：浅灰底比暖白更衬托
    "dark": ("dark", "black", "navy", "charcoal"),
    # 户外/出行用品：浅木色/自然调更贴合使用场景
    "outdoor": ("carrier", "carrier bag", "stroller", "travel", "outdoor", "car seat"),
    # 食品/零食/保健品：暖米色/奶油调
    "food": ("food", "treat", "snack", "supplement", "chew"),
    # 玩具/娱乐：可稍活泼，浅灰或淡色
    "toy": ("toy", "ball", "rope", "puzzle"),
}


def _category_bg_tone(category: str) -> str:
    """根据商品品类返回适合的背景色调关键词，保持买手店视觉多样性"""
    cat_lower = category.lower()
    for tone, keywords in _CATEGORY_BG.items():
        if any(kw in cat_lower for kw in keywords):
            return tone
    return "default"


def _background_rule(style: str, category: str = "") -> str:
    bg_tone = _category_bg_tone(category)

    if style == "studio_clean":
        if bg_tone == "dark":
            return "light gray (#E8E8E5) seamless background to contrast dark product"
        if bg_tone == "outdoor":
            return "warm white with subtle light wood tone seamless background"
        if bg_tone == "food":
            return "warm cream (#F5F0E8) seamless background, appetizing tone"
        return "warm white (#F5F5F0) seamless background"

    if style == "pet_lifestyle":
        if bg_tone == "outdoor":
            return "natural outdoor scene, light wood or garden/park setting"
        if bg_tone == "dark":
            return "warm gray or muted natural background to complement dark product"
        return "warm white, light wood, light gray, or low-saturation natural background"

    if style == "detail_editorial":
        return "soft clean background that keeps material texture visible"

    if style == "banner_whitespace":
        if bg_tone == "outdoor":
            return "clean extended light wood or natural low-saturation background"
        if bg_tone == "dark":
            return "clean extended light gray or cool neutral background"
        return "clean extended warm white, light gray, or low-saturation natural background"

    return "use only as reference"


def _composition_rule(style: str) -> str:
    if style == "studio_clean":
        return "centered product, 75-85% of frame, soft realistic shadow"
    if style == "pet_lifestyle":
        return "pet-with-product usage composition, clean surroundings, product clearly visible, pet shows fit/scale/comfort"
    if style == "detail_editorial":
        return "close-up or partial detail composition emphasizing texture and craft"
    if style == "banner_whitespace":
        return "16:9, product on one side, generous clean whitespace on the other"
    return "do not output"


def style_assignment_node(
    state: StyleAssignmentInput,
    config: RunnableConfig,
    runtime: Runtime[Context],
) -> StyleAssignmentOutput:
    """
    title: 固定风格分配
    desc: 按素材角色分配 studio_clean / pet_lifestyle / detail_editorial / banner_whitespace 四套固定风格。
    """
    _ = config, runtime
    category = state.category or ""
    assigned: List[Dict[str, Any]] = []
    counts: Counter = Counter()

    for item in state.kept_images:
        if not isinstance(item, dict):
            continue
        repair_level = str(item.get("repair_level", "") or "")
        if repair_level in {"discard", "reference_only"}:
            item_copy = dict(item)
            item_copy["assigned_style"] = "reference_only"
            item_copy["output_role"] = "reference_only"
            assigned.append(item_copy)
            counts["reference_only"] += 1
            continue

        role = _choose_role(item)
        style = STYLE_BY_ROLE.get(role, str(item.get("recommended_style", "detail_editorial")))
        if role == "main":
            style = "studio_clean"
        edit_intensity = repair_level if repair_level in {"light", "medium", "heavy"} else "light"

        item_copy = dict(item)
        item_copy["assigned_style"] = style
        item_copy["output_role"] = role
        item_copy["usage"] = role if role != "lifestyle" else "scene"
        item_copy["edit_intensity"] = edit_intensity
        item_copy["style_reason"] = f"{role} 素材分配到 {style}"
        item_copy["must_preserve"] = ["color", "material", "structure", "pattern", "proportions", "key details"]
        item_copy["must_remove"] = ["watermark", "platform UI", "screenshot border", "unrelated social text", "clutter"]
        item_copy["text_language_rule"] = (
            "Final image text must be English only. Translate Chinese product/size/function text into concise English; "
            "remove Chinese social captions, watermarks and platform UI."
        )
        if item_copy.get("has_pet"):
            item_copy["pet_display_rule"] = "Preserve the real pet and its natural posture when it demonstrates fit, scale or comfort."
        else:
            item_copy["pet_display_rule"] = "Do not invent a pet; use product-only or detail composition unless a pet is already present."
        item_copy["background_rule"] = _background_rule(style, category)
        item_copy["composition_rule"] = _composition_rule(style)
        assigned.append(item_copy)
        counts[style] += 1

    summary = "；".join(f"{style}:{count}" for style, count in counts.items())
    logger.info("[style_assignment] %s", summary)
    return StyleAssignmentOutput(kept_images=assigned, output_style_summary=summary)
