"""循环子图：图片 AI 分析循环 + AI 修图循环
主图中的循环一律以子图实现，主图保持 DAG 无环。
"""
import os
import json
import logging
from typing import Any, Dict, List
from jinja2 import Template
from langgraph.graph import StateGraph, END
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient, ImageGenerationClient
from graphs.state import (
    AnalysisLoopState,
    AnalyzeOneInput,
    AnalyzeOneOutput,
    AnalysisMoreInput,
    EditLoopState,
    EditOneInput,
    EditOneOutput,
    EditMoreInput,
)
from tools.retry_utils import call_with_retry
from tools.llm_utils import get_text_content, extract_json_dict

logger = logging.getLogger(__name__)

# ============================================================
# 固定风格修图 Prompt（4 套）
# ============================================================
TEXT_LOCALIZATION_RULE = (
    "Text localization rule: final Shopify images must contain English text only. "
    "If the source image contains Chinese product, size, material, function or selling-point text, "
    "replace it with concise natural English in a premium ecommerce tone. "
    "If the text is a watermark, social caption, platform UI, username, comment or unrelated sticker, remove it. "
    "No Chinese characters may remain."
)

PET_BOUTIQUE_RULE = (
    "Pet boutique rule: keep the product as the commercial hero. "
    "When a real pet is already present and demonstrates fit, scale, comfort or use case, preserve the pet naturally "
    "without changing breed, fur, body shape or posture. Do not invent a new pet."
)

EDIT_PROMPT_STUDIO_CLEAN = (
    "Edit this image into Shopify studio_clean product photography. {style_desc}\n"
    "Product: {name}. Background must be warm white or light gray. Center the product with soft natural light "
    "and a slight realistic shadow. Product should occupy 75-85% of the frame. Remove all watermarks, brand logos, "
    "platform UI, screenshot borders, cluttered background and unrelated text. "
    "{text_localization_rule} {pet_boutique_rule} "
    "Background rule: {background_rule}. Composition rule: {composition_rule}. "
    "STRICTLY preserve the product's real color, material, structure, proportions, pattern and key details. "
    "Do NOT add unauthorized logos, accessories, fake details or new product features."
)

EDIT_PROMPT_PET_LIFESTYLE = (
    "Edit this image into Shopify pet_lifestyle detail or scene photography. {style_desc}\n"
    "Product: {name}. Preserve the real usage scene, but unify it into a clean, bright, natural, low-saturation "
    "premium pet boutique look. Use soft natural light and neutral warm color temperature. Background should stay "
    "warm white, light wood, light gray, or low-saturation natural color. Remove all watermarks, brand logos, "
    "platform UI, clutter and unrelated text. {text_localization_rule} {pet_boutique_rule} "
    "Background rule: {background_rule}. Composition rule: {composition_rule}. "
    "Do NOT make the scene dramatic, do NOT invent props or product functions. Strictly preserve the product body."
)

EDIT_PROMPT_DETAIL_EDITORIAL = (
    "Edit this image into Shopify detail_editorial photography. {style_desc}\n"
    "Product: {name}. Emphasize material, texture, craft, close-up details and real usage feel. Keep a soft clean "
    "background, natural light, neutral warm color temperature, and clear texture without over-sharpening. "
    "Remove all watermarks, brand logos, stickers, platform UI and unrelated text. {text_localization_rule} {pet_boutique_rule} "
    "Background rule: {background_rule}. "
    "Composition rule: {composition_rule}. Do NOT change product color, material, pattern or structure. "
    "Do NOT add non-existent selling points or unauthorized text."
)

EDIT_PROMPT_BANNER_WHITESPACE = (
    "Edit this image into Shopify banner_whitespace homepage photography. {style_desc}\n"
    "Product: {name}. Create a wide 16:9-friendly composition with the product on the left or right side and "
    "generous clean whitespace on the other side. Background may be extended only as warm white, light gray, "
    "light wood or low-saturation natural background. Use soft natural light. Remove all promotional text, logos, "
    "watermarks and platform UI. {text_localization_rule} {pet_boutique_rule} "
    "Background rule: {background_rule}. Composition rule: {composition_rule}. "
    "Only extend background and whitespace; do NOT redesign the product or generate fake details."
)

STYLE_PROMPT_MAP = {
    "studio_clean": EDIT_PROMPT_STUDIO_CLEAN,
    "pet_lifestyle": EDIT_PROMPT_PET_LIFESTYLE,
    "soft_lifestyle": EDIT_PROMPT_PET_LIFESTYLE,
    "detail_editorial": EDIT_PROMPT_DETAIL_EDITORIAL,
    "banner_whitespace": EDIT_PROMPT_BANNER_WHITESPACE,
}


def _build_style_desc(style_profile: Dict[str, Any]) -> str:
    """从风格模板构建提示词片段"""
    if not style_profile:
        return "Shopify fixed four-style system"
    parts = []
    global_style = style_profile.get("global", {}) if isinstance(style_profile, dict) else {}
    lighting = global_style.get("lighting", "")
    if lighting:
        parts.append(f"Lighting: {lighting}")
    ct = global_style.get("color_temperature", "")
    if ct:
        parts.append(f"Color temperature: {ct}")
    contrast = global_style.get("contrast", "")
    if contrast:
        parts.append(f"Contrast: {contrast}")
    saturation = global_style.get("saturation", "")
    if saturation:
        parts.append(f"Saturation: {saturation}")
    forbidden = style_profile.get("global_forbidden", [])
    if forbidden and isinstance(forbidden, list):
        parts.append(f"Forbidden: {', '.join(forbidden)}")
    return "; ".join(parts) if parts else "Shopify fixed four-style system"


def _load_llm_cfg(config: RunnableConfig) -> Dict[str, Any]:
    """从节点 metadata 中读取 LLM 配置文件路径并加载"""
    metadata = config.get("metadata", {}) if isinstance(config, dict) else {}
    cfg_rel = str(metadata.get("llm_cfg", ""))
    cfg_path = os.path.join(os.getenv("COZE_WORKSPACE_PATH", ""), cfg_rel)
    with open(cfg_path, "r", encoding="utf-8") as fd:
        cfg: Dict[str, Any] = json.load(fd)
    return cfg


# ============================================================
# 子图 1：图片 AI 分析循环
# ============================================================
def analyze_one_image(state: AnalyzeOneInput, config: RunnableConfig, runtime: Runtime[Context]) -> AnalyzeOneOutput:
    """
    title: 单图AI分析
    desc: 调用多模态大模型分析当前下标的图片，输出图片类型、质量评分、水印/人脸/侵权风险、用途建议等结构化结果；单张失败记为分析失败并继续后续图片。
    integrations: 大语言模型
    """
    ctx = runtime.context
    idx = state.index
    results: List[Dict[str, Any]] = list(state.results)
    if idx >= len(state.images):
        return AnalyzeOneOutput(results=results, index=idx)

    image = state.images[idx]
    cfg = _load_llm_cfg(config)
    model_cfg = cfg.get("config", {})
    sp = str(cfg.get("sp", ""))
    up = Template(str(cfg.get("up", ""))).render(product_name=state.product_name, category=state.category)

    entry: Dict[str, Any] = {"url": image.url}
    try:
        client = LLMClient(ctx=ctx)
        messages = [
            SystemMessage(content=sp),
            HumanMessage(content=[
                {"type": "text", "text": up},
                {"type": "image_url", "image_url": {"url": image.url}},
            ]),
        ]
        resp = call_with_retry(
            lambda: client.invoke(
                messages=messages,
                model=model_cfg.get("model"),
                temperature=model_cfg.get("temperature", 0.1),
                top_p=model_cfg.get("top_p", 0.7),
                max_completion_tokens=model_cfg.get("max_completion_tokens", 2000),
                thinking=model_cfg.get("thinking", "disabled"),
            ),
            retries=1,
            delay=2.0,
        )
        text = get_text_content(resp.content)
        parsed = extract_json_dict(text)
        entry.update(parsed)
        entry["parse_ok"] = True
    except Exception as exc:
        logger.warning(f"[analyze_one_image] 第 {idx + 1} 张分析失败: {exc}")
        entry.update({
            "parse_ok": False,
            "is_product_image": False,
            "keep": False,
            "quality_score": 0,
            "reject_reasons": [f"AI分析失败: {exc}"],
        })

    results.append(entry)
    return AnalyzeOneOutput(results=results, index=idx + 1)


def has_more_analysis(state: AnalysisMoreInput) -> str:
    """
    title: 是否还有待分析图片
    desc: 判断分析循环是否继续：当前下标小于图片总数则继续分析下一张，否则结束循环。
    """
    if state.index < len(state.images):
        return "继续分析"
    return "结束分析"


_analysis_builder = StateGraph(AnalysisLoopState)
_analysis_builder.add_node(
    "analyze_one",
    analyze_one_image,
    metadata={"type": "agent", "llm_cfg": "config/image_analysis_llm_cfg.json"},
)
_analysis_builder.set_entry_point("analyze_one")
_analysis_builder.add_conditional_edges(
    source="analyze_one",
    path=has_more_analysis,
    path_map={"继续分析": "analyze_one", "结束分析": END},
)
analysis_loop_graph = _analysis_builder.compile()


# ============================================================
# 子图 2：AI 修图循环（分用途 prompt）
# ============================================================
def edit_one_image(state: EditOneInput, config: RunnableConfig, runtime: Runtime[Context]) -> EditOneOutput:
    """
    title: 单图AI修图
    desc: 根据图片用途（主图/详情/场景/banner）选择对应修图prompt，读取风格模板执行图生图修图；失败时回退使用原图并记录。
    integrations: 图像生成
    """
    ctx = runtime.context
    idx = state.index
    results: List[Dict[str, Any]] = list(state.results)
    if idx >= len(state.kept_images):
        return EditOneOutput(results=results, index=idx)

    item = state.kept_images[idx]
    source_url = str(item.get("url", "") or "")
    edited_url = ""
    edit_status = "ok"
    assigned_style = str(item.get("assigned_style") or "detail_editorial")
    if assigned_style == "reference_only":
        new_item: Dict[str, Any] = dict(item)
        new_item["edited_url"] = source_url
        new_item["edit_status"] = "skipped_reference_only"
        results.append(new_item)
        return EditOneOutput(results=results, index=idx + 1)

    try:
        client = ImageGenerationClient(ctx=ctx)
        style_desc = _build_style_desc(state.style_profile)
        prompt_tmpl = STYLE_PROMPT_MAP.get(assigned_style, EDIT_PROMPT_DETAIL_EDITORIAL)
        prompt = prompt_tmpl.format(
            name=state.product_name,
            style_desc=style_desc,
            background_rule=item.get("background_rule", ""),
            composition_rule=item.get("composition_rule", ""),
            text_localization_rule=item.get("text_language_rule", TEXT_LOCALIZATION_RULE),
            pet_boutique_rule=item.get("pet_display_rule", PET_BOUTIQUE_RULE),
        )

        # 文字清理增强
        if (
            item.get("needs_text_cleanup")
            or item.get("needs_chinese_to_english")
            or item.get("text_ratio") in {"low", "medium", "high"}
        ):
            prompt += (
                " Text handling is mandatory: translate useful Chinese product information into English, "
                "remove irrelevant text, and verify that no Chinese characters remain."
            )
        if item.get("edit_intensity") == "heavy":
            prompt += (
                " This source needs heavy cleanup, but keep edits conservative: repair background and remove clutter "
                "without repainting the product."
            )

        resp = call_with_retry(
            lambda: client.generate(prompt=prompt, image=source_url, size="2K"),
            retries=1,
            delay=3.0,
        )
        if getattr(resp, "success", False):
            image_urls = getattr(resp, "image_urls", None) or []
            if image_urls:
                edited_url = str(image_urls[0])
        if not edited_url:
            raise Exception(f"图像生成失败: {getattr(resp, 'error_messages', None)}")
    except Exception as exc:
        logger.warning(f"[edit_one_image] 第 {idx + 1} 张修图失败，回退原图: {exc}")
        edited_url = source_url
        edit_status = f"fallback_original: {exc}"

    new_item: Dict[str, Any] = dict(item)
    new_item["edited_url"] = edited_url
    new_item["edit_status"] = edit_status
    new_item["edit_model"] = "doubao-seedream-5-0-260128"
    new_item["edit_prompt_style"] = assigned_style
    results.append(new_item)
    return EditOneOutput(results=results, index=idx + 1)


def has_more_edit(state: EditMoreInput) -> str:
    """
    title: 是否还有待修图片
    desc: 判断修图循环是否继续：当前下标小于待修图片总数则继续修下一张，否则结束循环。
    """
    if state.index < len(state.kept_images):
        return "继续修图"
    return "结束修图"


_edit_builder = StateGraph(EditLoopState)
_edit_builder.add_node("edit_one", edit_one_image)
_edit_builder.set_entry_point("edit_one")
_edit_builder.add_conditional_edges(
    source="edit_one",
    path=has_more_edit,
    path_map={"继续修图": "edit_one", "结束修图": END},
)
edit_loop_graph = _edit_builder.compile()
