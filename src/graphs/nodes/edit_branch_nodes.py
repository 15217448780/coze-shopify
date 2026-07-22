"""
修图分支节点（4 个独立图像生成节点 + 1 个合并节点）

每个分支节点在 Coze 平台配置为"图像生成"技能类型，
使用 doubao-seedream-5-0-260128 模型，通过 Gemini 风格结构化 Prompt 约束输出。
分支按 assigned_style 过滤图片，复用 edit_loop_graph 子图执行修图。
"""
import logging
from typing import Any, Dict, List

from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context

from graphs.state import (
    EditMainInput,
    EditMainOutput,
    EditDetailInput,
    EditDetailOutput,
    EditLifestyleInput,
    EditLifestyleOutput,
    EditBannerInput,
    EditBannerOutput,
    MergeEditResultsInput,
    MergeEditResultsOutput,
)
from graphs.loop_graph import edit_loop_graph

logger = logging.getLogger(__name__)


def _run_edit_branch(
    kept_images: List[Dict[str, Any]],
    target_styles: List[str],
    branch_name: str,
    product_name: str,
    style_profile: Dict[str, Any],
    config: RunnableConfig,
) -> List[Dict[str, Any]]:
    """通用分支修图逻辑：过滤本分支图片 → 调用 edit_loop_graph → 返回结果"""
    branch_images = [
        item for item in kept_images
        if isinstance(item, dict) and str(item.get("assigned_style", "")) in target_styles
    ]

    if not branch_images:
        logger.info(f"[edit_{branch_name}] 无 {target_styles} 风格图片，跳过")
        return []

    logger.info(f"[edit_{branch_name}] 处理 {len(branch_images)} 张 {target_styles} 图片")

    payload: Dict[str, Any] = {
        "kept_images": branch_images,
        "product_name": product_name,
        "style_profile": style_profile,
        "index": 0,
        "results": [],
    }
    raw_result = edit_loop_graph.invoke(payload, config=config)

    results: List[Dict[str, Any]] = []
    if isinstance(raw_result, dict):
        raw_list = raw_result.get("results", [])
        if isinstance(raw_list, list):
            results = [r for r in raw_list if isinstance(r, dict)]

    fallback_count = sum(
        1 for r in results if str(r.get("edit_status", "")).startswith("fallback")
    )
    logger.info(
        f"[edit_{branch_name}] 完成 {len(results)} 张，回退原图 {fallback_count} 张"
    )
    return results


# ============================================================
# 分支 1：主图修图（studio_clean）
# ============================================================
def edit_main_loop_node(
    state: EditMainInput, config: RunnableConfig, runtime: Runtime[Context]
) -> EditMainOutput:
    """
    title: 主图修图分支
    desc: 图像生成节点。过滤 studio_clean 风格图片，调用 doubao-seedream i2i 修图：去水印/背景替换/居中构图，Gemini 风格 Prompt 约束输出质量。
    integrations: 图像生成
    """
    results = _run_edit_branch(
        state.kept_images,
        ["studio_clean"],
        "main",
        state.product_name,
        state.style_profile,
        config,
    )
    return EditMainOutput(main_edited=results)


# ============================================================
# 分支 2：详情图修图（detail_editorial）
# ============================================================
def edit_detail_loop_node(
    state: EditDetailInput, config: RunnableConfig, runtime: Runtime[Context]
) -> EditDetailOutput:
    """
    title: 详情图修图分支
    desc: 图像生成节点。过滤 detail_editorial 风格图片，调用 doubao-seedream i2i 修图：增强材质纹理/清理背景/细节特写优化。
    integrations: 图像生成
    """
    results = _run_edit_branch(
        state.kept_images,
        ["detail_editorial"],
        "detail",
        state.product_name,
        state.style_profile,
        config,
    )
    return EditDetailOutput(detail_edited=results)


# ============================================================
# 分支 3：场景图修图（pet_lifestyle / soft_lifestyle）
# ============================================================
def edit_lifestyle_loop_node(
    state: EditLifestyleInput, config: RunnableConfig, runtime: Runtime[Context]
) -> EditLifestyleOutput:
    """
    title: 场景图修图分支
    desc: 图像生成节点。过滤 pet_lifestyle/soft_lifestyle 风格图片，调用 doubao-seedream i2i 修图：保留真实使用场景/宠物自然状态/暖调光线。
    integrations: 图像生成
    """
    results = _run_edit_branch(
        state.kept_images,
        ["pet_lifestyle", "soft_lifestyle"],
        "lifestyle",
        state.product_name,
        state.style_profile,
        config,
    )
    return EditLifestyleOutput(lifestyle_edited=results)


# ============================================================
# 分支 4：Banner 修图（banner_whitespace）
# ============================================================
def edit_banner_loop_node(
    state: EditBannerInput, config: RunnableConfig, runtime: Runtime[Context]
) -> EditBannerOutput:
    """
    title: Banner修图分支
    desc: 图像生成节点。过滤 banner_whitespace 风格图片，调用 doubao-seedream i2i 修图：三分构图/留白扩展/去除所有文字。
    integrations: 图像生成
    """
    results = _run_edit_branch(
        state.kept_images,
        ["banner_whitespace"],
        "banner",
        state.product_name,
        state.style_profile,
        config,
    )
    return EditBannerOutput(banner_edited=results)


# ============================================================
# 合并节点：汇总 4 个分支的修图结果
# ============================================================
def merge_edit_results_node(
    state: MergeEditResultsInput, config: RunnableConfig, runtime: Runtime[Context]
) -> MergeEditResultsOutput:
    """
    title: 修图结果合并
    desc: 将 4 个修图分支的结果合并为统一的 edited_images 列表，传递给规格图生成节点。
    """
    merged: List[Dict[str, Any]] = []
    for branch_name, branch_results in [
        ("main", state.main_edited),
        ("detail", state.detail_edited),
        ("lifestyle", state.lifestyle_edited),
        ("banner", state.banner_edited),
    ]:
        if branch_results:
            merged.extend(branch_results)
            logger.info(f"[merge_edit] {branch_name}: {len(branch_results)} 张")

    logger.info(f"[merge_edit] 合并总计 {len(merged)} 张修图结果")
    return MergeEditResultsOutput(edited_images=merged)
