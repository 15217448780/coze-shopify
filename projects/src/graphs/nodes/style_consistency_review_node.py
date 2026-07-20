"""
风格一致性质检节点（Agent）
规格图生成后执行，检查所有输出图片风格是否统一。
"""
import os
import json
import logging
from jinja2 import Template
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk import LLMClient
from graphs.state import StyleConsistencyReviewInput, StyleConsistencyReviewOutput
from tools.llm_utils import get_text_content, extract_json_dict
from tools.retry_utils import call_with_retry


def style_consistency_review_node(
    state: StyleConsistencyReviewInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> StyleConsistencyReviewOutput:
    """
    title: 风格一致性质检
    desc: 检查所有 Shopify 规格图背景/光线/色温/商品占比是否统一，是否有小红书滤镜感或AI塑料感，是否符合同一店铺风格
    integrations: 大语言模型
    """
    logger = logging.getLogger("style_consistency_review")

    # 收集所有非空规格图 URL
    all_urls: list[str] = []
    if state.main_image_url:
        all_urls.append(state.main_image_url)
    if state.detail_image_urls:
        all_urls.extend(state.detail_image_urls)
    if state.collection_image_url:
        all_urls.append(state.collection_image_url)
    if state.home_image_url:
        all_urls.append(state.home_image_url)
    if state.mobile_image_url:
        all_urls.append(state.mobile_image_url)

    if not all_urls:
        logger.warning("[style_consistency_review] 无输出图片，跳过风格一致性检查")
        return StyleConsistencyReviewOutput(
            style_review_results={"style_score": 0, "pass": False, "review_reasons": ["无输出图片"]},
            style_score=0.0
        )

    # 读取配置文件
    cfg_file = os.path.join(os.getenv("COZE_WORKSPACE_PATH"), config["metadata"]["llm_cfg"])
    with open(cfg_file, "r") as fd:
        _cfg: dict = json.load(fd)

    llm_config: dict = _cfg.get("config", {})
    sp: str = _cfg.get("sp", "")
    up: str = _cfg.get("up", "")

    style_json_str = json.dumps(state.style_profile, ensure_ascii=False) if state.style_profile else "{}"

    up_tpl = Template(up)
    user_prompt = up_tpl.render({
        "product_name": state.product_name,
        "style_profile": style_json_str,
        "image_count": len(all_urls)
    })

    # 构建多模态消息：文字 + 所有图片
    user_content: list[dict] = [{"type": "text", "text": user_prompt}]
    for i, url in enumerate(all_urls):
        user_content.append({"type": "text", "text": f"图片 {i+1}:"})
        user_content.append({"type": "image_url", "image_url": {"url": url}})

    try:
        client = LLMClient(ctx=runtime.context)

        messages = [
            SystemMessage(content=sp),
            HumanMessage(content=user_content),
        ]
        resp = call_with_retry(
            lambda: client.invoke(
                messages=messages,
                model=llm_config.get("model", "doubao-seed-1-8-251228"),
                temperature=llm_config.get("temperature", 0.1),
                top_p=llm_config.get("top_p", 0.7),
                max_completion_tokens=llm_config.get("max_completion_tokens", 2000),
                thinking=llm_config.get("thinking", "disabled"),
            ),
            retries=1,
            delay=2.0,
        )
        resp_text = get_text_content(resp.content)
        result_dict = extract_json_dict(resp_text)

        if result_dict:
            style_score = float(result_dict.get("style_score", 0))
            logger.info(f"[style_consistency_review] 完成, style_score={style_score}")
            return StyleConsistencyReviewOutput(
                style_review_results=result_dict,
                style_score=style_score
            )
        else:
            logger.warning(f"[style_consistency_review] 解析失败, resp={resp_text[:200]}")
            return StyleConsistencyReviewOutput(
                style_review_results={"style_score": 50, "pass": False, "review_reasons": ["风格一致性结果解析失败"]},
                style_score=50.0
            )

    except Exception as e:
        logger.error(f"[style_consistency_review] 异常: {e}")
        return StyleConsistencyReviewOutput(
            style_review_results={"style_score": 50, "pass": False, "review_reasons": [f"质检异常: {e}"]},
            style_score=50.0
        )
