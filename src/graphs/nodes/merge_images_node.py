"""节点：合并手动上传与链接提取的图片并去重"""
import logging
from typing import List, Set
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from utils.file.file import File
from graphs.state import MergeImagesInput, MergeImagesOutput

logger = logging.getLogger(__name__)

MAX_CANDIDATES = 24  # 候选图片分析上限，兼顾产出率与处理成本


def merge_images_node(state: MergeImagesInput, config: RunnableConfig, runtime: Runtime[Context]) -> MergeImagesOutput:
    """
    title: 图片合并去重
    desc: 将手动上传图片与页面提取图片合并，按 URL 去重；候选超过上限时仅保留前 24 张进入分析，兼顾产出率与处理成本。
    """
    merged: List[File] = []
    seen: Set[str] = set()

    for file_obj in list(state.uploaded_images) + list(state.extracted_images):
        url: str = file_obj.url if isinstance(file_obj, File) else ""
        if not url or url in seen:
            continue
        seen.add(url)
        merged.append(file_obj)

    raw_count = len(merged)
    if raw_count > MAX_CANDIDATES:
        logger.info(f"[merge_images] 候选 {raw_count} 张超过上限 {MAX_CANDIDATES}，仅分析前 {MAX_CANDIDATES} 张")

    return MergeImagesOutput(all_images=merged[:MAX_CANDIDATES], raw_image_count=raw_count)
