"""
主图编排：小红书 → Shopify 商品图片处理工作流（分支修图 + 规格输出）

DAG 结构：
extract_images → merge_images ─┬─(有候选)→ analysis_loop → material_reuse_classify → select_images ─┬─(有合格)→ style_assignment → theme_style_profile
                               └─(无候选)→ finalize_upload                                           └─(无合格)→ finalize_upload
→ edit_main_loop → edit_detail_loop → edit_lifestyle_loop → edit_banner_loop → merge_edit_results
→ generate_specs → finalize_upload → feishu_backfill → END
"""
from langgraph.graph import StateGraph, END
from graphs.state import (
    GlobalState,
    GraphInput,
    GraphOutput,
    HasImagesInput,
    KeptCheckInput,
)
from graphs.nodes.extract_images_node import extract_images_node
from graphs.nodes.merge_images_node import merge_images_node
from graphs.nodes.analysis_loop_node import analysis_loop_node
from graphs.nodes.material_reuse_classify_node import material_reuse_classify_node
from graphs.nodes.select_images_node import select_images_node
from graphs.nodes.style_assignment_node import style_assignment_node
from graphs.nodes.theme_style_profile_node import theme_style_profile_node
from graphs.nodes.edit_branch_nodes import (
    edit_main_loop_node,
    edit_detail_loop_node,
    edit_lifestyle_loop_node,
    edit_banner_loop_node,
    merge_edit_results_node,
)
from graphs.nodes.generate_specs_node import generate_specs_node
from graphs.nodes.finalize_upload_node import finalize_upload_node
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
# 4 个修图分支节点（图像生成类型，使用 doubao-seedream）
builder.add_node("edit_main_loop", edit_main_loop_node, metadata={"type": "image_generation"})
builder.add_node("edit_detail_loop", edit_detail_loop_node, metadata={"type": "image_generation"})
builder.add_node("edit_lifestyle_loop", edit_lifestyle_loop_node, metadata={"type": "image_generation"})
builder.add_node("edit_banner_loop", edit_banner_loop_node, metadata={"type": "image_generation"})
builder.add_node("merge_edit_results", merge_edit_results_node)
builder.add_node("generate_specs", generate_specs_node)
builder.add_node("finalize_upload", finalize_upload_node)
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
# 修图分支：串行执行 4 个独立图像生成节点 → 合并结果
builder.add_edge("theme_style_profile", "edit_main_loop")
builder.add_edge("edit_main_loop", "edit_detail_loop")
builder.add_edge("edit_detail_loop", "edit_lifestyle_loop")
builder.add_edge("edit_lifestyle_loop", "edit_banner_loop")
builder.add_edge("edit_banner_loop", "merge_edit_results")
builder.add_edge("merge_edit_results", "generate_specs")
# 直达飞书，无质检
builder.add_edge("generate_specs", "finalize_upload")
builder.add_edge("finalize_upload", "feishu_backfill")
builder.add_edge("feishu_backfill", END)

main_graph = builder.compile()
