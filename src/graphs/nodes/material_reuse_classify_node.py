"""节点：素材再利用分层

把多模态分析结果标准化为稳定字段，并按 Shopify 可复用价值分层。
核心目标是提高产出率：主图严格，详情/场景/氛围图宽松，只有不可修复素材才废弃。
"""
import logging
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import MaterialReuseClassifyInput, MaterialReuseClassifyOutput

logger = logging.getLogger(__name__)


def _to_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "是")
    return default


def _score(value: Any) -> float:
    try:
        return max(0.0, min(100.0, float(value or 0)))
    except (TypeError, ValueError):
        return 0.0


def _as_list(value: Any) -> List[str]:
    if isinstance(value, list):
        return [str(v) for v in value if v]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _normalize(item: Dict[str, Any]) -> Dict[str, Any]:
    """兼容不同节点/模型返回字段，统一给下游读取。"""
    normalized = dict(item)
    normalized["url"] = str(item.get("url", "") or "")
    normalized["quality_score"] = _score(item.get("quality_score"))
    normalized["image_kind"] = str(item.get("image_kind") or item.get("kind") or "other")
    normalized["is_product_image"] = _to_bool(item.get("is_product_image"), False)
    normalized["has_watermark"] = _to_bool(item.get("has_watermark", item.get("watermark")), False)
    normalized["watermark_cleanable"] = _to_bool(item.get("watermark_cleanable", item.get("cleanable")), True)
    normalized["has_face"] = _to_bool(item.get("has_face"), False)
    normalized["has_brand_logo"] = _to_bool(item.get("has_brand_logo"), False)
    normalized["infringement_risk"] = _to_bool(
        item.get("infringement_risk", item.get("has_infringement_risk")), False
    )
    normalized["text_ratio"] = str(item.get("text_ratio", "none") or "none")
    normalized["text_language"] = str(item.get("text_language", "none") or "none")
    normalized["has_chinese_text"] = _to_bool(item.get("has_chinese_text"), False)
    normalized["needs_chinese_to_english"] = _to_bool(
        item.get("needs_chinese_to_english"),
        normalized["has_chinese_text"] or normalized["text_language"] in {"chinese", "mixed"},
    )
    normalized["text_handling"] = str(item.get("text_handling", "none") or "none")
    normalized["english_text_suggestion"] = str(item.get("english_text_suggestion", "") or "")
    normalized["product_completeness"] = str(item.get("product_completeness", "full") or "full")
    normalized["occlusion"] = str(item.get("occlusion", "none") or "none")
    normalized["resolution_estimate"] = str(item.get("resolution_estimate", "medium") or "medium")
    normalized["angle_tag"] = str(item.get("angle_tag", "other") or "other")
    normalized["has_pet"] = _to_bool(item.get("has_pet"), False)
    normalized["pet_species"] = str(item.get("pet_species", "none") or "none")
    normalized["pet_product_relationship"] = str(item.get("pet_product_relationship", "none") or "none")
    normalized["pet_display_value"] = str(item.get("pet_display_value", "none") or "none")
    normalized["suitable_usages"] = _as_list(item.get("suitable_usages") or item.get("usable_roles"))
    normalized["reject_reasons"] = _as_list(item.get("reject_reasons"))
    return normalized


def _hard_discard_reasons(item: Dict[str, Any]) -> List[str]:
    """硬废弃判断：仅针对图片本身不可用的情况。
    
    品牌 logo / 侵权风险不在此处判断：
    - AI 模型的 infringement_risk 无商标库校验，不可信
    - logo 清理由修图阶段 i2i 处理，不应影响素材可用性
    """
    reasons: List[str] = []
    kind = item["image_kind"]
    if kind in {"platform_ui", "avatar", "comment_screenshot"}:
        reasons.append("平台界面/头像/评论截图不可作为商品素材")
    if not item["is_product_image"] and kind in {"lifestyle_unrelated", "other"}:
        reasons.append("商品相关性不足")
    if item["has_watermark"] and not item["watermark_cleanable"]:
        reasons.append("水印无法清理")
    if item["has_face"] and "detail" not in item["suitable_usages"] and "scene" not in item["suitable_usages"]:
        reasons.append("人脸明显且无法自然裁切")
    if item["product_completeness"] == "severe_crop":
        reasons.append("商品主体严重裁切")
    if item["occlusion"] == "heavy":
        reasons.append("商品主体严重遮挡")
    if item["resolution_estimate"] == "low" and item["quality_score"] < 55:
        reasons.append("低分辨率且质量不足")
    if item["quality_score"] < 40:
        reasons.append("质量评分低于 40")
    return reasons


def _classify(item: Dict[str, Any]) -> Dict[str, Any]:
    score = item["quality_score"]
    hard_reasons = _hard_discard_reasons(item)
    usages = set(item["suitable_usages"])
    is_pet_usage = item["has_pet"] and item["pet_product_relationship"] not in {"none", "unclear"}
    is_scene = item["angle_tag"] in {"scene", "flat_lay", "fit_on_pet", "inside_carrier"} or bool(usages & {"scene", "banner"})
    is_detail = item["angle_tag"] == "detail_closeup" or bool(usages & {"detail", "selling_point"})
    is_size_chart = item["angle_tag"] == "size_chart" or item["image_kind"] == "text_heavy"
    has_cleanup = item["has_watermark"] or item["text_ratio"] in {"low", "medium", "high"}
    has_text_localization = item["needs_chinese_to_english"]

    # 尺码表 / 结构化文字图：标记走 PIL 程序化渲染
    if is_size_chart and item["text_ratio"] in {"medium", "high"}:
        item["edit_mode"] = "size_chart"

    repairability = score
    if item["is_product_image"]:
        repairability += 12
    if is_scene or is_detail:
        repairability += 8
    if is_pet_usage:
        repairability += 10
    if has_cleanup and item["watermark_cleanable"]:
        repairability += 6
    if has_text_localization:
        repairability += 4
    if item["product_completeness"] == "partial":
        repairability -= 8
    if item["occlusion"] == "partial":
        repairability -= 6
    repairability_score = max(0.0, min(100.0, repairability))

    style_potential = score
    if is_scene:
        style_potential += 14
    if is_pet_usage:
        style_potential += 12
    if is_detail:
        style_potential += 10
    if item["text_ratio"] == "high":
        style_potential -= 10
    style_potential_score = max(0.0, min(100.0, style_potential))

    if hard_reasons:
        repair_level = "discard"
        roles = ["discard"]
        recommended_style = "reference_only"
    elif score >= 85:
        repair_level = "light"
        roles = ["main", "gallery", "detail"] if item["is_product_image"] else ["detail", "lifestyle"]
        if is_pet_usage:
            roles = ["scene", "detail", "gallery"]
        recommended_style = "studio_clean" if item["is_product_image"] else "soft_lifestyle"
    elif score >= 70:
        repair_level = "light" if not has_cleanup else "medium"
        roles = ["scene", "detail", "gallery"] if is_pet_usage else (["detail", "gallery", "lifestyle"] if is_scene else ["detail", "gallery"])
        if item["is_product_image"] and score >= 80:
            roles.insert(0, "main")
        recommended_style = "pet_lifestyle" if is_pet_usage else ("soft_lifestyle" if is_scene else "detail_editorial")
    elif score >= 55 and repairability_score >= 75:
        repair_level = "medium" if item["text_ratio"] != "high" else "heavy"
        roles = ["scene", "detail"] if is_pet_usage else (["detail", "lifestyle"] if is_scene else ["detail", "gallery"])
        recommended_style = "pet_lifestyle" if is_pet_usage else ("soft_lifestyle" if is_scene else "detail_editorial")
    elif score >= 40 and style_potential_score >= 75:
        repair_level = "reference_only"
        roles = ["reference_only"]
        recommended_style = "reference_only"
    else:
        repair_level = "discard"
        roles = ["discard"]
        recommended_style = "reference_only"
        hard_reasons = hard_reasons or ["质量与风格潜力都不足"]

    if "banner" in usages and repair_level not in {"discard", "reference_only"}:
        roles.append("banner")
        recommended_style = "banner_whitespace"
    if is_detail and repair_level not in {"discard", "reference_only"}:
        roles.append("selling_point")
    if is_pet_usage and repair_level not in {"discard", "reference_only"}:
        roles.insert(0, "scene")

    # 尺码表强制归入 detail 用途 + 标记 edit_mode
    if is_size_chart and repair_level not in {"discard", "reference_only"}:
        if "detail" not in roles:
            roles.append("detail")
        if "edit_mode" not in item:
            item["edit_mode"] = "size_chart"

    item["repairability_score"] = round(repairability_score, 1)
    item["style_potential_score"] = round(style_potential_score, 1)
    item["usable_roles"] = list(dict.fromkeys(roles))
    item["repair_level"] = repair_level
    item["recommended_style"] = recommended_style
    item["discard_reasons"] = hard_reasons
    item["needs_text_cleanup"] = bool(has_cleanup or has_text_localization)
    item["reason"] = (
        "可用于多风格 Shopify 素材"
        if repair_level not in {"discard", "reference_only"}
        else "仅参考或废弃"
    )
    return item


def material_reuse_classify_node(
    state: MaterialReuseClassifyInput,
    config: RunnableConfig,
    runtime: Runtime[Context],
) -> MaterialReuseClassifyOutput:
    """
    title: 素材再利用分层
    desc: 标准化分析字段，并按优质/可用/可修复/仅参考/废弃分层，提升小红书场景素材产出率。
    """
    _ = config, runtime
    results: List[Dict[str, Any]] = []
    repairable_count = 0
    reference_count = 0

    for raw in state.analysis_results:
        if not isinstance(raw, dict) or not raw.get("url"):
            continue
        item = _classify(_normalize(raw))
        if item["repair_level"] in {"medium", "heavy"}:
            repairable_count += 1
        if item["repair_level"] == "reference_only":
            reference_count += 1
        results.append(item)

    logger.info(
        "[material_reuse_classify] 标准化 %s 张，可修复 %s 张，仅参考 %s 张",
        len(results),
        repairable_count,
        reference_count,
    )
    return MaterialReuseClassifyOutput(
        analysis_results=results,
        repairable_image_count=repairable_count,
        reference_image_count=reference_count,
    )
