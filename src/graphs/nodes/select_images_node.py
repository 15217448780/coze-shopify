"""节点：按再利用价值筛选图片

主图严格，详情/场景/氛围图放宽；可修复素材进入修图，参考素材保留记录但不输出。
"""
import logging
from collections import Counter
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import SelectImagesInput, SelectImagesOutput

logger = logging.getLogger(__name__)

MAX_KEEP = 10
MAX_MAIN = 2
MAX_DETAIL = 5
MAX_LIFESTYLE = 3
MAX_BANNER = 1
MAX_REFERENCE = 3
MAX_PER_ANGLE = 2
MIN_PET_USAGE = 1
MIN_OUTPUT_IMAGES = 6


def _score(item: Dict[str, Any], key: str = "quality_score") -> float:
    try:
        return float(item.get(key, 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _roles(item: Dict[str, Any]) -> List[str]:
    roles = item.get("usable_roles")
    if isinstance(roles, list):
        return [str(r) for r in roles if r]
    usage = str(item.get("usage", "") or "")
    return [usage] if usage else []


def _is_reference(item: Dict[str, Any]) -> bool:
    return str(item.get("repair_level", "")) == "reference_only" or "reference_only" in _roles(item)


def _is_discard(item: Dict[str, Any]) -> bool:
    return str(item.get("repair_level", "")) == "discard" or "discard" in _roles(item)


def _dedupe_angle(items: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    angle_count: Dict[str, int] = {}
    picked: List[Dict[str, Any]] = []
    for item in items:
        tag = str(item.get("angle_tag", item.get("url", "")) or item.get("url", ""))
        if angle_count.get(tag, 0) >= MAX_PER_ANGLE:
            continue
        picked.append(item)
        angle_count[tag] = angle_count.get(tag, 0) + 1
        if len(picked) >= limit:
            break
    return picked


def _sort_key(item: Dict[str, Any]) -> float:
    return (
        _score(item, "quality_score") * 0.55
        + _score(item, "repairability_score") * 0.25
        + _score(item, "style_potential_score") * 0.20
    )


def _mark_usage(item: Dict[str, Any], usage: str) -> Dict[str, Any]:
    item_copy = dict(item)
    item_copy["usage"] = usage
    return item_copy


def _has_pet_usage(item: Dict[str, Any]) -> bool:
    return bool(item.get("has_pet")) and str(item.get("pet_product_relationship", "none")) not in {"none", "unclear"}


def select_images_node(
    state: SelectImagesInput, config: RunnableConfig, runtime: Runtime[Context]
) -> SelectImagesOutput:
    """
    title: 图片再利用筛选
    desc: 按 85+/70-84/55-69可修复/40-54仅参考 分层保留素材，提升小红书图片产出率。
    """
    _ = config, runtime
    analysis = [a for a in state.analysis_results if isinstance(a, dict) and a.get("url")]
    if not analysis:
        return SelectImagesOutput(
            kept_images=[],
            kept_image_count=0,
            removed_image_count=0,
            selection_notes="无分析结果，无可筛选图片",
        )

    discarded = [item for item in analysis if _is_discard(item)]
    usable = [item for item in analysis if not _is_discard(item)]
    references = [item for item in usable if _is_reference(item)]
    candidates = [item for item in usable if not _is_reference(item)]

    main_pool = [
        item for item in candidates
        if "main" in _roles(item) and _score(item) >= 78 and not item.get("has_face") and not item.get("has_brand_logo")
    ]
    banner_pool = [item for item in candidates if "banner" in _roles(item)]
    pet_usage_pool = [
        item for item in candidates
        if _has_pet_usage(item) and any(role in _roles(item) for role in ("lifestyle", "mood", "scene", "detail"))
    ]
    lifestyle_pool = [
        item for item in candidates
        if any(role in _roles(item) for role in ("lifestyle", "mood", "scene"))
    ]
    detail_pool = [
        item for item in candidates
        if any(role in _roles(item) for role in ("detail", "gallery", "selling_point"))
    ]

    main_cands = [_mark_usage(i, "main") for i in _dedupe_angle(sorted(main_pool, key=_sort_key, reverse=True), MAX_MAIN)]
    banner_cands = [_mark_usage(i, "banner") for i in _dedupe_angle(sorted(banner_pool, key=_sort_key, reverse=True), MAX_BANNER)]
    lifestyle_cands = [
        _mark_usage(i, "scene") for i in _dedupe_angle(sorted(lifestyle_pool, key=_sort_key, reverse=True), MAX_LIFESTYLE)
    ]
    pet_usage_cands = [
        _mark_usage(i, "scene")
        for i in _dedupe_angle(sorted(pet_usage_pool, key=_sort_key, reverse=True), MAX_LIFESTYLE)
    ]
    detail_cands = [
        _mark_usage(i, "detail") for i in _dedupe_angle(sorted(detail_pool, key=_sort_key, reverse=True), MAX_DETAIL)
    ]
    reference_cands = [
        _mark_usage(i, "reference_only")
        for i in sorted(references, key=lambda x: _score(x, "style_potential_score"), reverse=True)[:MAX_REFERENCE]
    ]

    kept: List[Dict[str, Any]] = []
    seen_urls = set()
    for bucket in (main_cands, pet_usage_cands, banner_cands, detail_cands, lifestyle_cands, reference_cands):
        for item in bucket:
            url = str(item.get("url", ""))
            if url and url not in seen_urls:
                kept.append(item)
                seen_urls.add(url)
            if len([i for i in kept if i.get("usage") != "reference_only"]) >= MAX_KEEP:
                break

    # 当模型用途标签偏保守时，用可修复素材补足详情/场景图，避免只剩一张主图。
    non_ref_count = len([i for i in kept if i.get("usage") != "reference_only"])
    if non_ref_count < MIN_OUTPUT_IMAGES:
        backfill_pool = [
            item for item in sorted(candidates, key=_sort_key, reverse=True)
            if str(item.get("url", "")) not in seen_urls
            and _score(item, "repairability_score") >= 65
            and not (item.get("has_face") and item.get("occlusion") == "heavy")
        ]
        for item in backfill_pool:
            roles = _roles(item)
            usage = "scene" if _has_pet_usage(item) or any(r in roles for r in ("scene", "lifestyle", "mood")) else "detail"
            kept.append(_mark_usage(item, usage))
            seen_urls.add(str(item.get("url", "")))
            non_ref_count += 1
            if non_ref_count >= MIN_OUTPUT_IMAGES or non_ref_count >= MAX_KEEP:
                break

    # 宠物商品图册至少保留 1 张真实宠物使用/适配图（若候选中存在）。
    non_ref_kept = [i for i in kept if i.get("usage") != "reference_only"]
    if pet_usage_cands and sum(1 for i in non_ref_kept if _has_pet_usage(i)) < MIN_PET_USAGE:
        pet_pick = pet_usage_cands[0]
        pet_url = str(pet_pick.get("url", ""))
        if pet_url and pet_url not in seen_urls:
            replace_idx = None
            for idx, existing in enumerate(kept):
                if existing.get("usage") in {"detail", "banner"} and not _has_pet_usage(existing):
                    replace_idx = idx
                    break
            if replace_idx is not None:
                seen_urls.discard(str(kept[replace_idx].get("url", "")))
                kept[replace_idx] = pet_pick
            else:
                kept.append(pet_pick)
            seen_urls.add(pet_url)

    # 没有合格主图时，尝试用可修复潜力最高的商品图生成主图候选，并强制标记人工复审原因。
    if not any(item.get("usage") == "main" for item in kept):
        fallback_pool = [
            item for item in candidates
            if item.get("is_product_image") and _score(item, "repairability_score") >= 70
        ]
        if fallback_pool:
            fallback = dict(sorted(fallback_pool, key=lambda x: _score(x, "repairability_score"), reverse=True)[0])
            fallback["usage"] = "main"
            fallback["assigned_review_flag"] = "无高分主图，用可修复潜力最高图片生成主图候选，需人工复审"
            if str(fallback.get("url", "")) not in seen_urls:
                kept.insert(0, fallback)
            else:
                for item in kept:
                    if item.get("url") == fallback.get("url"):
                        item.update(fallback)
                        break

    kept_output = [item for item in kept if item.get("usage") != "reference_only"][:MAX_KEEP]
    kept_output.extend([item for item in kept if item.get("usage") == "reference_only"][:MAX_REFERENCE])

    best_raw_score = max((_score(item) for item in analysis), default=0.0)
    main_candidate_score = max((_score(item) for item in kept_output if item.get("usage") == "main"), default=0.0)
    detail_candidate_score = max(
        (_score(item) for item in kept_output if item.get("usage") in {"detail", "scene"}), default=0.0
    )

    level_counts: Counter = Counter(str(item.get("repair_level", "unknown")) for item in analysis)
    style_counts: Counter = Counter(str(item.get("recommended_style", "unknown")) for item in kept_output)
    notes = [
        f"原图 {len(analysis)} 张，保留输出候选 {len([i for i in kept_output if i.get('usage') != 'reference_only'])} 张，参考 {len([i for i in kept_output if i.get('usage') == 'reference_only'])} 张，废弃 {len(discarded)} 张",
        f"分层统计：{dict(level_counts)}",
        f"推荐风格统计：{dict(style_counts)}",
        f"主图候选最高分 {main_candidate_score:.0f}，详情/场景最高分 {detail_candidate_score:.0f}",
        f"宠物使用/适配图 {len([i for i in kept_output if _has_pet_usage(i)])} 张；图片中文字必须输出为英文，中文平台/水印/无关字需删除",
    ]
    if not main_candidate_score:
        notes.append("无可生成主图的素材，后续会进入失败/人工复审")
    if discarded:
        for item in discarded[:6]:
            reasons = item.get("discard_reasons") or item.get("reject_reasons") or ["废弃"]
            notes.append(f"废弃: {str(item.get('url', ''))[:60]}... 原因: {'; '.join(str(r) for r in reasons)}")

    logger.info("[select_images] %s", "；".join(notes[:4]))
    return SelectImagesOutput(
        kept_images=kept_output,
        kept_image_count=len([i for i in kept_output if i.get("usage") != "reference_only"]),
        removed_image_count=len(discarded),
        selection_notes="\n".join(notes),
        best_raw_score=best_raw_score,
        main_candidate_score=main_candidate_score,
        detail_candidate_score=detail_candidate_score,
    )
