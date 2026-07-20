"""节点：图片 AI 分析循环（调用分析子图逐图处理）"""
import logging
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import AnalysisLoopInput, AnalysisLoopOutput
from graphs.loop_graph import analysis_loop_graph

logger = logging.getLogger(__name__)


def analysis_loop_node(state: AnalysisLoopInput, config: RunnableConfig, runtime: Runtime[Context]) -> AnalysisLoopOutput:
    """
    title: 图片AI分析循环
    desc: 列表循环节点。对每张候选图片调用一次多模态大模型，输出图片类型、质量评分、水印/人脸/侵权风险、用途建议等结构化分析结果。
    integrations: 大语言模型
    """
    if not state.all_images:
        return AnalysisLoopOutput(analysis_results=[])

    payload: Dict[str, Any] = {
        "images": state.all_images,
        "product_name": state.product_name,
        "category": state.category,
        "index": 0,
        "results": [],
    }
    # 将当前节点 config（含 metadata.llm_cfg）透传给子图节点
    raw_result = analysis_loop_graph.invoke(payload, config=config)

    results: List[Dict[str, Any]] = []
    if isinstance(raw_result, dict):
        raw_list = raw_result.get("results", [])
        if isinstance(raw_list, list):
            results = [r for r in raw_list if isinstance(r, dict)]

    logger.info(f"[analysis_loop] 完成 {len(results)} 张图片分析")
    return AnalysisLoopOutput(analysis_results=results)
