"""
主图编排：小红书 → Shopify 商品图片处理工作流（保真修图 + 风格统一 + 规格输出）

DAG 结构：
extract_images → merge_images ─┬─(有候选)→ analysis_loop → material_reuse_classify → select_images ─┬─(有合格)→ style_assignment → theme_style_profile → edit_loop → product_fidelity_review ─┬─(保真通过)→ generate_specs → finalize_upload → style_consistency_review → quality_review → feishu_backfill → END
                               └─(无候选)────────────────────────────────────────────────────────────┴─(无合格)──────────────────────────────────────────────────────────────────────────────┴─(保真失败)→ finalize_upload
"""
from langgraph.graph import StateGraph, END
from graphs.state import (
    GlobalState,
    GraphInput,
    GraphOutput,
    HasImagesInput,
    KeptCheckInput,
    FidelityCheckInput,
)
from graphs.nodes.extract_images_node import extract_images_node
from graphs.nodes.merge_images_node import merge_images_node
from graphs.nodes.analysis_loop_node import analysis_loop_node
from graphs.nodes.material_reuse_classify_node import material_reuse_classify_node
from graphs.nodes.select_images_node import select_images_node
from graphs.nodes.style_assignment_node import style_assignment_node
from graphs.nodes.theme_style_profile_node import theme_style_profile_node
from graphs.nodes.edit_loop_node import edit_loop_node
from graphs.nodes.product_fidelity_review_node import product_fidelity_review_node
from graphs.nodes.generate_specs_node import generate_specs_node
from graphs.nodes.style_consistency_review_node import style_consistency_review_node
from graphs.nodes.finalize_upload_node import finalize_upload_node
from graphs.nodes.quality_review_node import quality_review_node
from graphs.nodes.feishu_backfill_node import feishu_backfill_node


def has_candidate_images(state: HasImagesInput) -> str:
    """
    title: 是否有候选图片
    desc: 合并去重后若没有任何候选图片（链接无图且未手动上传），直接跳到结果整理节点走失败兜底，避免空跑后续 AI 节点。
    """
    if state.raw_image_count > 0:
        return "有候选图片"
    return "无候选图片"


def has_kept_images(state: KeptCheckInput) -> str:
    """
    title: 是否有合格图片
    desc: 筛选后若没有合格图片（全部被规则剔除），直接跳到结果整理节点走失败兜底，避免空跑修图与规格生成。
    """
    if state.kept_image_count > 0:
        return "有合格图片"
    return "无合格图片"


def fidelity_check(state: FidelityCheckInput) -> str:
    """
    title: 主体保真质检结果判断
    desc: 渐进式判断——≥65 放行（含降级标记），<65 才阻断。降级图片在后续 quality_review 终审中标记人工复审。
    """
    if state.fidelity_score >= 65:
        return "保真通过"
    return "保真失败"


builder = StateGraph(GlobalState, input_schema=GraphInput, output_schema=GraphOutput)

# 注册节点
builder.add_node("extract_images", extract_images_node)
builder.add_node("merge_images", merge_images_node)
builder.add_node(
    "analysis_loop",
    analysis_loop_node,
    metadata={"type": "looparray", "llm_cfg": "config/image_analysis_llm_cfg.json"},
)
builder.add_node("material_reuse_classify", material_reuse_classify_node)
builder.add_node("select_images", select_images_node)
builder.add_node("style_assignment", style_assignment_node)
builder.add_node("theme_style_profile", theme_style_profile_node)
builder.add_node("edit_loop", edit_loop_node, metadata={"type": "looparray"})
builder.add_node(
    "product_fidelity_review",
    product_fidelity_review_node,
    metadata={"type": "agent", "llm_cfg": "config/fidelity_review_llm_cfg.json"},
)
builder.add_node("generate_specs", generate_specs_node)
builder.add_node(
    "style_consistency_review",
    style_consistency_review_node,
    metadata={"type": "agent", "llm_cfg": "config/style_consistency_review_llm_cfg.json"},
)
builder.add_node("finalize_upload", finalize_upload_node)
builder.add_node(
    "quality_review",
    quality_review_node,
    metadata={"type": "agent", "llm_cfg": "config/quality_review_llm_cfg.json"},
)
builder.add_node("feishu_backfill", feishu_backfill_node)

# 编排边
builder.set_entry_point("extract_images")
builder.add_edge("extract_images", "merge_images")
builder.add_conditional_edges(
    source="merge_images",
    path=has_candidate_images,
    path_map={"有候选图片": "analysis_loop", "无候选图片": "finalize_upload"},
)
builder.add_edge("analysis_loop", "material_reuse_classify")
builder.add_edge("material_reuse_classify", "select_images")
builder.add_conditional_edges(
    source="select_images",
    path=has_kept_images,
    path_map={"有合格图片": "style_assignment", "无合格图片": "finalize_upload"},
)
builder.add_edge("style_assignment", "theme_style_profile")
builder.add_edge("theme_style_profile", "edit_loop")
builder.add_edge("edit_loop", "product_fidelity_review")
builder.add_conditional_edges(
    source="product_fidelity_review",
    path=fidelity_check,
    path_map={"保真通过": "generate_specs", "保真失败": "finalize_upload"},
)
builder.add_edge("generate_specs", "finalize_upload")
builder.add_edge("finalize_upload", "style_consistency_review")
builder.add_edge("style_consistency_review", "quality_review")
builder.add_edge("quality_review", "feishu_backfill")
builder.add_edge("feishu_backfill", END)

main_graph = builder.compile()
