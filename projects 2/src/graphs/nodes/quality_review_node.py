"""节点：AI 质量终审（多模态），三维度评分（质量+保真+风格一致性）"""
import os
import json
import logging
from typing import Any, Dict, List
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient
from graphs.state import QualityReviewInput, QualityReviewOutput
from tools.retry_utils import call_with_retry
from tools.llm_utils import get_text_content, extract_json_dict

logger = logging.getLogger(__name__)

# 硬性规则关键词
HARD_REVIEW_KEYWORDS = [
    "侵权",
    "人脸",
    "品牌logo",
    "水印残留",
    "中文文字残留",
    "中文字符",
    "商品变形",
    "商品改款",
    "AI变形",
    "宠物变形",
]


def _load_llm_cfg(config: RunnableConfig) -> Dict[str, Any]:
    metadata = config.get("metadata", {}) if isinstance(config, dict) else {}
    cfg_rel = str(metadata.get("llm_cfg", ""))
    cfg_path = os.path.join(os.getenv("COZE_WORKSPACE_PATH", ""), cfg_rel)
    with open(cfg_path, "r", encoding="utf-8") as fd:
        cfg: Dict[str, Any] = json.load(fd)
    return cfg


def quality_review_node(state: QualityReviewInput, config: RunnableConfig, runtime: Runtime[Context]) -> QualityReviewOutput:
    """
    title: 质量终审
    desc: 三维度终审：质量评分(quality_score) + 主体保真评分(fidelity_score) + 风格一致性评分(style_score)。三项均≥90可直接上架；任一80-89人工快审；任一<80返工或人工复审；命中侵权/人脸/品牌logo/水印残留/商品变形必须人工复审。
    integrations: 大语言模型
    """
    ctx = runtime.context
    warnings: List[str] = [w for w in state.process_warnings if isinstance(w, str) and w]

    # 无产出：直接标记复审
    if not state.main_image_url:
        reasons = warnings + ["未产出可用主图，请检查原始链接与素材质量"]
        return QualityReviewOutput(quality_score=0.0, needs_review=True, review_reasons=reasons)

    cfg = _load_llm_cfg(config)
    model_cfg = cfg.get("config", {})
    sp = str(cfg.get("sp", ""))
    up = Template(str(cfg.get("up", ""))).render(product_name=state.product_name, category=state.category)

    content_blocks: List[Dict[str, Any]] = [{"type": "text", "text": up}]
    content_blocks.append({"type": "image_url", "image_url": {"url": state.main_image_url}})
    extra_urls: List[str] = []
    if state.detail_image_urls:
        extra_urls.append(state.detail_image_urls[0])
    if state.home_image_url:
        extra_urls.append(state.home_image_url)
    for extra_url in extra_urls[:2]:
        content_blocks.append({"type": "image_url", "image_url": {"url": extra_url}})

    score = 0.0
    needs_review = True
    reasons: List[str] = []

    try:
        client = LLMClient(ctx=ctx)
        resp = call_with_retry(
            lambda: client.invoke(
                messages=[SystemMessage(content=sp), HumanMessage(content=content_blocks)],
                model=model_cfg.get("model"),
                temperature=model_cfg.get("temperature", 0.1),
                top_p=model_cfg.get("top_p", 0.7),
                max_completion_tokens=model_cfg.get("max_completion_tokens", 3000),
                thinking=model_cfg.get("thinking", "disabled"),
            ),
            retries=1,
            delay=2.0,
        )
        text = get_text_content(resp.content)
        parsed = extract_json_dict(text)
        score = max(0.0, min(100.0, float(parsed.get("quality_score", 0) or 0)))
        needs_review = bool(parsed.get("needs_review", True))
        raw_reasons = parsed.get("review_reasons", [])
        if isinstance(raw_reasons, list):
            reasons = [str(r) for r in raw_reasons if r]
    except Exception as exc:
        logger.error(f"[quality_review] AI 终审失败: {exc}")
        reasons = [f"AI 终审调用失败：{exc}，默认转人工复审"]
        needs_review = True
        score = 0.0

    # 合并三维度评分
    fidelity = float(state.fidelity_score or 0)
    style = float(state.style_score or 0)
    all_scores = {"quality": score, "fidelity": fidelity, "style": style}
    all_values = list(all_scores.values())

    merged_reasons: List[str] = list(warnings) + reasons

    # 硬性规则检查
    hard_hit = False
    all_text = " ".join(merged_reasons)
    for kw in HARD_REVIEW_KEYWORDS:
        if kw in all_text:
            hard_hit = True
            merged_reasons.append(f"命中硬性规则: {kw}，必须人工复审")

    # 三维度阈值判定
    if not hard_hit:
        if min(all_values) >= 90:
            needs_review = False
            merged_reasons.append("三维度评分均≥90，可直接上架")
        elif min(all_values) >= 80:
            needs_review = True
            merged_reasons.append(f"三维度评分中存在80-89区间(quality={score:.0f}, fidelity={fidelity:.0f}, style={style:.0f})，需人工快审")
        else:
            needs_review = True
            merged_reasons.append(f"存在评分<80(quality={score:.0f}, fidelity={fidelity:.0f}, style={style:.0f})，需返工或人工复审")
    else:
        needs_review = True

    logger.info(f"[quality_review] quality={score}, fidelity={fidelity}, style={style}, needs_review={needs_review}")
    return QualityReviewOutput(quality_score=score, needs_review=needs_review, review_reasons=merged_reasons)
