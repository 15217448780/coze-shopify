"""节点：修图循环（调用修图子图逐图处理）"""
import logging
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import EditLoopInput, EditLoopOutput
from graphs.loop_graph import edit_loop_graph

logger = logging.getLogger(__name__)


def edit_loop_node(state: EditLoopInput, config: RunnableConfig, runtime: Runtime[Context]) -> EditLoopOutput:
    """
    title: AI修图循环
    desc: 列表循环节点。对每张保留图片执行 AI 图生图修图：去水印/贴纸/文字/平台UI、补全背景、校正亮度对比度白平衡锐度；修图失败自动回退原图并记录，保证流程不中断。
    integrations: 图像生成
    """
    if not state.kept_images:
        return EditLoopOutput(edited_images=[])

    payload: Dict[str, Any] = {
        "kept_images": state.kept_images,
        "product_name": state.product_name,
        "style_profile": state.style_profile,
        "index": 0,
        "results": [],
    }
    raw_result = edit_loop_graph.invoke(payload, config=config)

    results: List[Dict[str, Any]] = []
    if isinstance(raw_result, dict):
        raw_list = raw_result.get("results", [])
        if isinstance(raw_list, list):
            results = [r for r in raw_list if isinstance(r, dict)]

    fallback_count = sum(1 for r in results if str(r.get("edit_status", "")).startswith("fallback"))
    logger.info(f"[edit_loop] 修图完成 {len(results)} 张，其中回退原图 {fallback_count} 张")
    return EditLoopOutput(edited_images=results)
