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
# 修图 Prompt 系统（Gemini 风格提示词工程，约束 Doubao 输出一致性）
#
# 设计原则：
#   1. 身份锚定：给模型明确的“职业角色”，约束输出风格范围
#   2. 视觉DNA前置：所有风格共享统一视觉系统，确保多图一致性
#   3. 分步编辑指令：引导模型按顺序处理，避免遗漏
#   4. 输出规格明确：描述期望的输出图片属性
#   5. 自检清单：让模型在输出前“自检”，减少AI塑料感/幻觉
#   6. 负面约束显式化：明确列出禁止项
#
# 结构：Role → Visual DNA → Task → Steps → Output Spec → Constraints → Negative → Checklist
# ============================================================

# ---------- 角色锚定（所有风格共享）----------
ROLE_ANCHOR = (
    "You are a professional Shopify pet boutique product photographer AI. "
    "Your output must look like it was shot in a real commercial studio — "
    "clean, authentic, premium, with natural textures and zero AI artifacts."
)

# ---------- 视觉DNA（所有风格共享的统一视觉系统）----------
VISUAL_DNA = (
    "VISUAL SYSTEM (apply to ALL outputs): "
    "Color palette: warm neutrals — warm white (#F5F5F0), light gray (#E8E8E5), "
    "low-saturation natural tones. Color temperature: 3500-4500K neutral warm. "
    "Contrast: medium-low, soft and natural — not punchy. "
    "Saturation: slightly desaturated, muted premium feel. "
    "Texture: preserve real material grain, fabric weave, stitching detail — never smooth or plastic. "
    "Light quality: soft diffused daylight, no harsh shadows, no lens flare. "
    "Overall mood: clean, bright, warm, trustworthy — like a Scandinavian pet boutique brand."
)

# ---------- 全局规则片段 ----------
TEXT_LOCALIZATION_RULE = (
    "TEXT RULE: Final image must contain English text ONLY. "
    "Chinese product info (size/material/function) → replace with concise natural English, premium ecommerce tone. "
    "Watermarks, social captions, platform UI, usernames, comments, stickers → remove completely. "
    "Zero Chinese characters may remain. If uncertain whether text is useful, remove it."
)

PET_BOUTIQUE_RULE = (
    "PET RULE: Product is always the commercial hero. "
    "If a real pet is present demonstrating fit/scale/comfort/use-case → preserve the pet naturally, "
    "do NOT change breed, fur color, body shape, posture or expression. "
    "Do NOT add a pet that wasn't in the original. Do NOT remove a pet that was in the original."
)

# ---------- 输出规格（所有风格共享）----------
OUTPUT_SPEC = (
    "OUTPUT SPECIFICATION: "
    "- Photorealistic product photography, indistinguishable from a real studio shoot\n"
    "- No visible AI artifacts: no melting edges, no warped geometry, no hallucinated details\n"
    "- No plastic/smooth/waxy skin on materials — real texture must be preserved\n"
    "- No over-sharpening halos, no over-saturation, no HDR look\n"
    "- Resolution: high detail, suitable for 2048x2048 print\n"
    "- File should look like a professional e-commerce listing photo, not an AI render"
)

# ---------- 通用负面约束（显式化禁止项）----------
NEGATIVE_CONSTRAINTS = (
    "STRICTLY FORBIDDEN (violations will be rejected):\n"
    "- Do NOT add logos, brand names, watermarks, or text that didn't exist on the original product\n"
    "- Do NOT change the product's real color, material, structure, proportions, or pattern\n"
    "- Do NOT add accessories, decorations, or features the product doesn't actually have\n"
    "- Do NOT apply Instagram/Xiaohongshu-style filters, heavy vignetting, or artistic effects\n"
    "- Do NOT create plastic, waxy, or over-smoothed surfaces — preserve real material texture\n"
    "- Do NOT generate dramatic lighting, lens flare, neon glow, or unrealistic shadows\n"
    "- Do NOT hallucinate size labels, certification marks, or brand tags\n"
    "- Do NOT make the image look like an AI render — it must look like a real photograph"
)

# ---------- 自检清单（让模型输出前自检）----------
SELF_CHECK = (
    "Before outputting, verify:\n"
    "✓ Product color matches original exactly\n"
    "✓ Material texture is real and visible (not smooth/plastic)\n"
    "✓ No Chinese characters remain anywhere\n"
    "✓ No watermarks, logos, or platform UI visible\n"
    "✓ Lighting is soft, natural, warm — no dramatic effects\n"
    "✓ Image looks like a real studio photograph, not an AI generation"
)

# ---------- 四套风格 Prompt（Gemini 结构化模板）----------
EDIT_PROMPT_STUDIO_CLEAN = (
    "{role_anchor}\n\n"
    "{visual_dna}\n\n"
    "## TASK\n"
    "Edit this product photo into Shopify `studio_clean` hero image.\n\n"
    "## EDITING STEPS (follow in order)\n"
    "1. Remove ALL non-product elements: watermarks, brand logos, platform UI, screenshot borders, "
    "cluttered background, unrelated text, stickers, comments.\n"
    "2. Replace background with seamless warm white (#F5F5F0) or light gray (#E8E8E5).\n"
    "3. Center the product, occupying 75-85% of the frame.\n"
    "4. Apply soft diffused natural light from upper-left at ~45°.\n"
    "5. Add subtle realistic contact shadow beneath product (not floating).\n"
    "6. Handle text: {text_localization_rule}\n"
    "7. Pet handling: {pet_boutique_rule}\n\n"
    "## STYLE DETAILS\n"
    "Background rule: {background_rule}\n"
    "Composition rule: {composition_rule}\n"
    "Global style: {style_desc}\n\n"
    "## PRESERVE STRICTLY\n"
    "Product's real color, material, texture (visible grain/weave), stitching, hardware (zippers/buckles/clips), "
    "proportions, pattern, and all physical details. The product must be 100% faithful to the original.\n\n"
    "{output_spec}\n\n"
    "{negative_constraints}\n\n"
    "{self_check}"
)

EDIT_PROMPT_PET_LIFESTYLE = (
    "{role_anchor}\n\n"
    "{visual_dna}\n\n"
    "## TASK\n"
    "Edit this photo into Shopify `pet_lifestyle` scene/detail image.\n\n"
    "## EDITING STEPS (follow in order)\n"
    "1. Remove ALL non-product/non-scene elements: watermarks, brand logos, platform UI, clutter, "
    "unrelated text, stickers, Xiaohongshu overlays.\n"
    "2. Clean and unify the background into: warm white, light wood, light gray, or low-saturation natural tone.\n"
    "3. Preserve the real usage scene authenticity — this should feel like a genuine lifestyle moment.\n"
    "4. Apply soft natural daylight, neutral warm color temperature (3500-4500K).\n"
    "5. Ensure product is clearly visible and identifiable (it's the hero, not the pet).\n"
    "6. Handle text: {text_localization_rule}\n"
    "7. Pet handling: {pet_boutique_rule}\n\n"
    "## STYLE DETAILS\n"
    "Background rule: {background_rule}\n"
    "Composition rule: {composition_rule}\n"
    "Global style: {style_desc}\n\n"
    "## PRESERVE STRICTLY\n"
    "Product body, pet appearance (breed/fur/posture), real usage scene authenticity, "
    "natural lighting feel. Must feel like a real customer photo, not staged or artificial.\n\n"
    "{output_spec}\n\n"
    "{negative_constraints}\n\n"
    "{self_check}"
)

EDIT_PROMPT_DETAIL_EDITORIAL = (
    "{role_anchor}\n\n"
    "{visual_dna}\n\n"
    "## TASK\n"
    "Edit this photo into Shopify `detail_editorial` close-up photography.\n\n"
    "## EDITING STEPS (follow in order)\n"
    "1. Remove ALL distractions: watermarks, brand logos, stickers, platform UI, unrelated text.\n"
    "2. Soften and clean background to neutral warm tone (not pure white — warm off-white).\n"
    "3. Enhance material texture visibility: fabric weave, stitching, hardware detail, grain.\n"
    "4. Apply soft natural light, neutral warm color temperature.\n"
    "5. Ensure close-up details are sharp and clear (but NOT over-sharpened).\n"
    "6. Handle text: {text_localization_rule}\n"
    "7. Pet handling: {pet_boutique_rule}\n\n"
    "## STYLE DETAILS\n"
    "Background rule: {background_rule}\n"
    "Composition rule: {composition_rule}\n"
    "Global style: {style_desc}\n\n"
    "## PRESERVE STRICTLY\n"
    "Product color accuracy, real material texture (must show grain/weave, not smooth), "
    "pattern fidelity, construction details (stitching, zippers, seams). "
    "This is a detail shot — texture accuracy is critical.\n\n"
    "{output_spec}\n\n"
    "{negative_constraints}\n\n"
    "{self_check}"
)

EDIT_PROMPT_BANNER_WHITESPACE = (
    "{role_anchor}\n\n"
    "{visual_dna}\n\n"
    "## TASK\n"
    "Edit this photo into Shopify `banner_whitespace` homepage image.\n\n"
    "## EDITING STEPS (follow in order)\n"
    "1. Remove ALL text, logos, watermarks, platform UI, and promotional elements.\n"
    "2. Position product on the left or right third of the frame (rule of thirds).\n"
    "3. Extend background on the opposite side as clean whitespace — "
    "warm white, light gray, light wood, or low-saturation natural tone only.\n"
    "4. Apply soft natural light consistent with the product image set.\n"
    "5. Ensure generous breathing space — this is a homepage hero, not a product listing.\n"
    "6. Handle text: {text_localization_rule}\n"
    "7. Pet handling: {pet_boutique_rule}\n\n"
    "## STYLE DETAILS\n"
    "Background rule: {background_rule}\n"
    "Composition rule: {composition_rule}\n"
    "Global style: {style_desc}\n\n"
    "## PRESERVE STRICTLY\n"
    "Product appearance; only extend background and whitespace. "
    "Do NOT redesign the product or add elements that weren't in the original.\n\n"
    "{output_spec}\n\n"
    "{negative_constraints}\n\n"
    "{self_check}"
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
# 尺码表数据提取 Prompt（LLM 从原图提取结构化表格 → JSON）
# ============================================================

SIZE_CHART_EXTRACT_PROMPT = (
    "You are a data extraction specialist. Analyze this size chart / measurement table image "
    "and extract ALL structured data as JSON.\n\n"
    "RULES:\n"
    "- Translate ALL Chinese text to accurate English\n"
    "- Preserve exact numeric values; convert units only when clearly needed:\n"
    "  - Weight in 斤 (jin) → kg: kg = jin × 0.5\n"
    "  - Weight in 斤 → lbs: lbs = jin × 1.1023\n"
    "  - Length in cm stays cm\n"
    "- Fix any obvious OCR-like artifacts\n"
    "- Ensure column headers are correctly spelled English\n"
    "- Output ONLY valid JSON, no markdown, no explanation\n\n"
    "OUTPUT FORMAT:\n"
    "{\n"
    '  "title": "SIZE CHART",\n'
    '  "subtitle": "product type sizing guide",\n'
    '  "columns": ["Size", "Neck (cm)", "Chest (cm)", "Weight (kg)"],\n'
    '  "rows": [["S", "28-33", "36-46", "2-5"], ["M", "33-40", "46-56", "5-10"]],\n'
    '  "notes": ["* Measure with a soft tape, reserve 2-3 cm for comfort.", "* Manual measurement may have 1-2 cm error."],\n'
    '  "measurement_diagram_labels": ["Neck", "Chest"]\n'
    "}\n"
)


def _extract_size_chart_data(ctx, source_url: str) -> dict:
    """调用多模态 LLM 从尺码表原图提取结构化表格数据"""
    client = LLMClient(ctx=ctx)
    messages = [
        SystemMessage(content=SIZE_CHART_EXTRACT_PROMPT),
        HumanMessage(content=[
            {"type": "text", "text": "Extract all table data from this size chart image into JSON."},
            {"type": "image_url", "image_url": {"url": source_url}},
        ]),
    ]
    resp = call_with_retry(
        lambda: client.invoke(
            messages=messages,
            model="doubao-seed-2.0-pro",
            temperature=0.1,
            top_p=0.7,
            max_completion_tokens=2000,
            thinking="disabled",
        ),
        retries=1,
        delay=2.0,
    )
    text = get_text_content(resp.content)
    data = extract_json_dict(text)
    if not data or not data.get("columns") or not data.get("rows"):
        raise Exception(f"尺码表数据提取失败: {text[:200]}")
    return data


def _upload_pil_chart(ctx, local_path: str, file_name: str) -> str:
    """将 PIL 渲染的本地图片上传到 S3 并返回签名 URL"""
    from coze_coding_dev_sdk.s3 import S3SyncStorage
    storage = S3SyncStorage(
        endpoint_url=os.getenv("COZE_BUCKET_ENDPOINT_URL"),
        access_key="",
        secret_key="",
        bucket_name=os.getenv("COZE_BUCKET_NAME"),
        region="cn-beijing",
    )
    with open(local_path, "rb") as fd:
        data: bytes = fd.read()
    key = storage.upload_file(file_content=data, file_name=file_name, content_type="image/jpeg")
    url = storage.generate_presigned_url(key=key, expire_time=30 * 24 * 3600)
    return url


def _edit_size_chart_pil(ctx, item: Dict[str, Any], source_url: str, product_name: str) -> tuple:
    """尺码表 PIL 程序化渲染路径：LLM 提取数据 → PIL 渲染 → S3 上传"""
    from tools.image_ops import render_size_chart_image
    table_data = _extract_size_chart_data(ctx, source_url)
    table_data.setdefault("subtitle", f"{product_name} Sizing Guide" if product_name else "Sizing Guide")

    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in product_name)[:20]
    workdir = os.path.join("/tmp", f"pil_chart_{safe_name}")
    os.makedirs(workdir, exist_ok=True)
    out_path = os.path.join(workdir, f"size_chart_{item.get('index', 0)}.jpg")

    render_size_chart_image(table_data, out_path)

    upload_name = f"shopify/pil_charts/size_chart_{safe_name}_{item.get('index', 0)}.jpg"
    edited_url = _upload_pil_chart(ctx, out_path, upload_name)
    return edited_url, table_data



def _build_edit_prompt(
    assigned_style: str,
    product_name: str,
    style_profile: Dict[str, Any],
    item: Dict[str, Any],
) -> str:
    """
    构建 Gemini 风格结构化修图 Prompt。
    通过 Role → Visual DNA → Task → Steps → Output Spec → Constraints → Negative → Checklist
    的固定结构约束 Doubao 生成，确保多图风格统一、降低 AI 塑料感。
    当存在 fidelity_retry_prompt 时追加保真反馈，指导模型针对性修正。
    """
    style_desc = _build_style_desc(style_profile)
    prompt_tmpl = STYLE_PROMPT_MAP.get(assigned_style, EDIT_PROMPT_DETAIL_EDITORIAL)
    prompt = prompt_tmpl.format(
        role_anchor=ROLE_ANCHOR,
        visual_dna=VISUAL_DNA,
        name=product_name,
        style_desc=style_desc,
        background_rule=item.get("background_rule", ""),
        composition_rule=item.get("composition_rule", ""),
        text_localization_rule=item.get("text_language_rule", TEXT_LOCALIZATION_RULE),
        pet_boutique_rule=item.get("pet_display_rule", PET_BOUTIQUE_RULE),
        output_spec=OUTPUT_SPEC,
        negative_constraints=NEGATIVE_CONSTRAINTS,
        self_check=SELF_CHECK,
    )

    # ---- 保真质检反馈注入（返工时使用）----
    fidelity_retry = str(item.get("fidelity_retry_prompt", "") or "").strip()
    fidelity_issues = item.get("fidelity_issues", [])
    if fidelity_retry or (fidelity_issues and isinstance(fidelity_issues, list) and len(fidelity_issues) > 0):
        prompt += "\n\n## FIDELITY CORRECTION (previous edit failed quality check)\n"
        prompt += "The previous edit was rejected for these specific issues:\n"
        if fidelity_issues and isinstance(fidelity_issues, list):
            for issue in fidelity_issues:
                prompt += f"  - {issue}\n"
        if fidelity_retry:
            prompt += f"\nRequired correction: {fidelity_retry}\n"
        prompt += (
            "\nCRITICAL: This is a RETRY. Be MORE conservative with the product body. "
            "Focus on fixing the above issues WITHOUT altering the product's real color, "
            "material, texture, or structure. If the issue is text-related, be extra "
            "careful with spelling and translation accuracy."
        )

    # 文字清理增强（当检测到需要处理文字时追加明确指令）
    if (
        item.get("needs_text_cleanup")
        or item.get("needs_chinese_to_english")
        or item.get("text_ratio") in {"low", "medium", "high"}
    ):
        prompt += (
            "\n\n## CRITICAL TEXT OVERRIDE\n"
            "This image contains Chinese text that MUST be handled:\n"
            "- Useful product info (size/material/function/selling points) → translate to natural English\n"
            "- Irrelevant text (social captions, platform UI, usernames) → remove completely\n"
            "- After editing, scan the entire image: ZERO Chinese characters may remain."
        )

    # 重度清理场景：强调保守编辑策略
    if item.get("edit_intensity") == "heavy":
        prompt += (
            "\n\n## HEAVY CLEANUP MODE\n"
            "This source image has significant clutter, but you MUST keep edits conservative:\n"
            "- Repair and clean the background thoroughly\n"
            "- Remove all non-product elements\n"
            "- Do NOT repaint, redesign, or alter the product itself\n"
            "- Product fidelity is more important than background perfection"
        )

    return prompt


# ============================================================
# 子图 2：AI 修图循环（Gemini 风格 Prompt + Doubao 执行）
# ============================================================
def edit_one_image(state: EditOneInput, config: RunnableConfig, runtime: Runtime[Context]) -> EditOneOutput:
    """
    title: 单图AI修图
    desc: 路由式修图——尺码表/结构化数据图走 PIL 程序化渲染（文字 100% 正确），
          其他图片走 Gemini 风格 Prompt + i2i。失败时回退原图。
    integrations: 图像生成/大语言模型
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
        new_item["original_url"] = source_url
        new_item["edit_status"] = "skipped_reference_only"
        results.append(new_item)
        return EditOneOutput(results=results, index=idx + 1)

    # ---- 尺码表 / 结构化数据图：走 PIL 程序化渲染 ----
    edit_mode = str(item.get("edit_mode") or "")
    if edit_mode == "size_chart":
        try:
            logger.info(f"[edit_one_image] 第 {idx + 1} 张尺码表 → PIL 程序化渲染")
            chart_url, table_data = _edit_size_chart_pil(ctx, item, source_url, state.product_name)
            new_item: Dict[str, Any] = dict(item)
            new_item["edited_url"] = chart_url
            new_item["original_url"] = source_url
            new_item["edit_status"] = "pil_rendered"
            new_item["edit_model"] = "pil_render"
            new_item["edit_prompt_style"] = "size_chart_pil"
            new_item["extracted_table_data"] = table_data
            results.append(new_item)
            return EditOneOutput(results=results, index=idx + 1)
        except Exception as exc:
            logger.warning(f"[edit_one_image] 第 {idx + 1} 张尺码表 PIL 渲染失败，回退 i2i: {exc}")

    # ---- 常规图片：走 i2i ----
    try:
        client = ImageGenerationClient(ctx=ctx)
        prompt = _build_edit_prompt(assigned_style, state.product_name, state.style_profile, item)

        resp = call_with_retry(
            lambda: client.generate(prompt=prompt, image=source_url, size="2K"),
            retries=2,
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
    new_item["original_url"] = source_url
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
