"""
主体保真质检节点（Agent）
修图后、规格图生成前执行。
通过多模态大模型对比修图前后图片，检查商品主体是否保真。
仅对失败图片精准返工一次（注入质检反馈），返工后择优保留；
仍不通过则渐进式降级放行或剔除。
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
from graphs.state import ProductFidelityReviewInput, ProductFidelityReviewOutput
from tools.llm_utils import get_text_content, extract_json_dict
from tools.retry_utils import call_with_retry
from graphs.loop_graph import edit_loop_graph


MAIN_FIDELITY_THRESHOLD = 80
NON_MAIN_FIDELITY_THRESHOLD = 70
DEGRADED_PASS_THRESHOLD = 65


def product_fidelity_review_node(
    state: ProductFidelityReviewInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> ProductFidelityReviewOutput:
    """
    title: 主体保真质检
    desc: 精准返工失败图片+择优保留+渐进式降级，避免盲目全量返工导致好图被修坏
    integrations: 大语言模型
    """
    logger = logging.getLogger("product_fidelity_review")
    ctx = runtime.context

    kept_images: list = state.kept_images if state.kept_images else []
    edited_images: list = state.edited_images if state.edited_images else []
    has_retried: bool = state.has_retried

    if not edited_images:
        logger.warning("[product_fidelity_review] 无修图后图片，跳过保真质检")
        return ProductFidelityReviewOutput(
            fidelity_results=[],
            fidelity_score=0.0,
            has_retried=has_retried,
            retry_count=0,
            retry_reasons=[]
        )

    cfg_file = os.path.join(os.getenv("COZE_WORKSPACE_PATH"), config["metadata"]["llm_cfg"])
    with open(cfg_file, "r") as fd:
        _cfg: dict = json.load(fd)

    llm_config: dict = _cfg.get("config", {})
    sp: str = _cfg.get("sp", "")
    up: str = _cfg.get("up", "")

    def _get_threshold(role: str) -> float:
        """根据图片用途返回对应的保真阈值：主图从严，非主图从宽"""
        if role == "main":
            return MAIN_FIDELITY_THRESHOLD
        return NON_MAIN_FIDELITY_THRESHOLD

    def _evaluate_fidelity(images_to_check: list) -> tuple:
        """对一批图片执行保真质检，返回 (results, min_score)"""
        results: list = []
        min_score: float = 100.0

        for edited_item in images_to_check:
            edited_url: str = edited_item.get("edited_url", edited_item.get("url", "")) if isinstance(edited_item, dict) else ""
            original_url: str = edited_item.get("original_url", edited_item.get("url", "")) if isinstance(edited_item, dict) else ""
            purpose: str = edited_item.get("output_role", edited_item.get("usage", "unknown")) if isinstance(edited_item, dict) else "unknown"
            edited_idx: int = edited_item.get("index", 0) if isinstance(edited_item, dict) else 0

            if not edited_url:
                continue

            orig_url: str = original_url if original_url else edited_url

            up_tpl = Template(up)
            user_prompt = up_tpl.render({
                "original_url": orig_url,
                "edited_url": edited_url,
                "purpose": purpose,
                "product_name": state.product_name
            })

            try:
                client = LLMClient(ctx=ctx)
                messages = [
                    SystemMessage(content=sp),
                    HumanMessage(content=[
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": orig_url}},
                        {"type": "text", "text": "以上是修图前原图"},
                        {"type": "image_url", "image_url": {"url": edited_url}},
                        {"type": "text", "text": "以上是修图后图片"}
                    ]),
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
                    fidelity_score = float(result_dict.get("fidelity_score", 0))
                    result_dict["edited_url"] = edited_url
                    result_dict["original_url"] = orig_url
                    result_dict["purpose"] = purpose
                    result_dict["index"] = edited_idx
                    results.append(result_dict)
                    if fidelity_score < min_score:
                        min_score = fidelity_score
                else:
                    logger.warning(f"[product_fidelity_review] 图片{edited_idx} 解析失败，resp={resp_text[:200]}")
                    results.append({
                        "fidelity_score": 50,
                        "pass": False,
                        "needs_retry": True,
                        "retry_prompt": "无法解析保真质检结果",
                        "review_reasons": ["质检结果解析失败"],
                        "edited_url": edited_url,
                        "original_url": orig_url,
                        "purpose": purpose,
                        "index": edited_idx
                    })
                    min_score = min(min_score, 50.0)

            except Exception as e:
                logger.error(f"[product_fidelity_review] 图片{edited_idx} 质检异常: {e}")
                results.append({
                    "fidelity_score": 50,
                    "pass": False,
                    "needs_retry": True,
                    "retry_prompt": f"质检异常: {e}",
                    "review_reasons": [f"质检异常: {e}"],
                    "edited_url": edited_url,
                    "original_url": orig_url,
                    "purpose": purpose,
                    "index": edited_idx
                })
                min_score = min(min_score, 50.0)

        if not results:
            min_score = 0.0
        return results, min_score

    def _find_failed_items(fidelity_results: list) -> list:
        """从质检结果中筛选出未通过的图片"""
        failed = []
        for r in fidelity_results:
            score = float(r.get("fidelity_score", 0) or 0)
            role = str(r.get("purpose", "unknown"))
            if score < _get_threshold(role):
                failed.append(r)
        return failed

    # ========== 第一轮保真质检 ==========
    fidelity_results, min_score = _evaluate_fidelity(edited_images)
    logger.info(f"[product_fidelity_review] 第一轮质检 min_score={min_score}, has_retried={has_retried}, 图片数={len(edited_images)}")

    retry_reasons: list = []
    failed_items = _find_failed_items(fidelity_results)

    # ========== 精准返工：仅修保真失败的图片 ==========
    if failed_items and not has_retried:
        has_retried = True

        for r in failed_items:
            reasons = r.get("review_reasons", [])
            if reasons:
                retry_reasons.extend(reasons)

        # 收集失败图片的 original_url
        failed_orig_urls = set()
        for r in failed_items:
            orig = str(r.get("original_url", ""))
            if orig:
                failed_orig_urls.add(orig)

        # 从 kept_images 中仅提取失败图片 + 注入保真反馈
        retry_kept = []
        for item in kept_images:
            if not isinstance(item, dict):
                continue
            item_url = str(item.get("url", ""))
            if item_url not in failed_orig_urls:
                continue
            retry_item = dict(item)
            matching_review = next(
                (r for r in failed_items if str(r.get("original_url", "")) == item_url),
                None
            )
            if matching_review:
                retry_item["fidelity_retry_prompt"] = str(matching_review.get("retry_prompt", ""))
                retry_item["fidelity_issues"] = matching_review.get("review_reasons", [])
            retry_kept.append(retry_item)

        if retry_kept:
            logger.info(f"[product_fidelity_review] 精准返工 {len(retry_kept)}/{len(edited_images)} 张失败图片")
            try:
                retry_edit_input = {
                    "kept_images": retry_kept,
                    "style_profile": state.style_profile if hasattr(state, 'style_profile') else {},
                    "product_name": state.product_name,
                    "index": 0,
                    "results": []
                }
                retry_result = edit_loop_graph.invoke(retry_edit_input, config=config)
                retried_images: list = retry_result.get("results", []) if isinstance(retry_result, dict) else []

                if retried_images:
                    # 对返工后的图片重新质检
                    retried_results, retried_min = _evaluate_fidelity(retried_images)
                    logger.info(f"[product_fidelity_review] 返工图片质检 min_score={retried_min}")

                    # 构建返工结果映射：original_url → review_result
                    retried_by_orig = {}
                    for rr in retried_results:
                        orig = str(rr.get("original_url", ""))
                        retried_by_orig[orig] = rr

                    # 构建第一轮结果映射：original_url → review_result
                    first_round_by_orig = {}
                    for r in fidelity_results:
                        orig = str(r.get("original_url", ""))
                        first_round_by_orig[orig] = r

                    # 构建返工图片映射：original_url → edited_item
                    retried_img_by_orig = {}
                    for ri in retried_images:
                        if isinstance(ri, dict):
                            orig = str(ri.get("original_url", ri.get("url", "")))
                            retried_img_by_orig[orig] = ri

                    # ========== 择优保留 ==========
                    merged_images = []
                    merged_results = []
                    for img in edited_images:
                        if not isinstance(img, dict):
                            continue
                        orig = str(img.get("original_url", img.get("url", "")))

                        if orig in retried_by_orig:
                            old_review = first_round_by_orig.get(orig)
                            new_review = retried_by_orig[orig]
                            old_score = float(old_review.get("fidelity_score", 0)) if old_review else 0
                            new_score = float(new_review.get("fidelity_score", 0))

                            if new_score >= old_score:
                                logger.info(f"[product_fidelity_review] 择优: {orig[:60]}... 采用返工版 ({old_score:.0f}→{new_score:.0f})")
                                merged_images.append(retried_img_by_orig.get(orig, img))
                                merged_results.append(new_review)
                            else:
                                logger.info(f"[product_fidelity_review] 择优: {orig[:60]}... 保留原版 ({old_score:.0f}>{new_score:.0f})")
                                merged_images.append(img)
                                if old_review:
                                    merged_results.append(old_review)
                        else:
                            merged_images.append(img)
                            old_review = first_round_by_orig.get(orig)
                            if old_review:
                                merged_results.append(old_review)

                    edited_images = merged_images
                    fidelity_results = merged_results
                    min_score = min(
                        (float(r.get("fidelity_score", 0) or 0) for r in fidelity_results),
                        default=0.0
                    )
                    logger.info(f"[product_fidelity_review] 择优合并后 min_score={min_score}, 图片数={len(edited_images)}, 结果数={len(fidelity_results)}")
                else:
                    logger.warning("[product_fidelity_review] 返工修图无结果，保留原始评分")
            except Exception as e:
                logger.error(f"[product_fidelity_review] 返工修图异常: {e}")
                retry_reasons.append(f"返工修图异常: {e}")

    retry_count = 1 if has_retried else 0

    # ========== 渐进式过滤 ==========
    logger.info(f"[product_fidelity_review] 最终 min_score={min_score}, has_retried={has_retried}")

    score_by_orig = {
        str(r.get("original_url", "")): r
        for r in fidelity_results if isinstance(r, dict)
    }
    score_by_edited = {
        str(r.get("edited_url", "")): r
        for r in fidelity_results if isinstance(r, dict)
    }

    filtered_images: list = []
    main_blocked = False
    has_degraded = False

    for item in edited_images:
        if not isinstance(item, dict):
            continue
        edited_url = str(item.get("edited_url", item.get("url", "")) or "")
        orig_url = str(item.get("original_url", item.get("url", "")) or "")
        role = str(item.get("output_role", item.get("usage", "")) or "")

        review = score_by_orig.get(orig_url) or score_by_edited.get(edited_url)
        score = float(review.get("fidelity_score", min_score)) if review else min_score

        if role == "reference_only":
            continue

        threshold = _get_threshold(role)

        if score >= threshold:
            filtered_images.append(item)
        elif score >= DEGRADED_PASS_THRESHOLD:
            # 降级区间：标记人工复审，但仍放行
            degraded_item = dict(item)
            degraded_item["fidelity_degraded"] = True
            degraded_item["fidelity_score"] = score
            has_degraded = True
            retry_reasons.append(
                f"{role} 图保真评分 {score:.0f} 处于降级区间 [{DEGRADED_PASS_THRESHOLD}, {threshold})，标记人工复审"
            )
            filtered_images.append(degraded_item)
        elif role == "main":
            # 主图严重失败：阻断
            main_blocked = True
            retry_reasons.append(
                f"主图保真评分 {score:.0f}<{DEGRADED_PASS_THRESHOLD}，严重失败，已阻断"
            )
            filtered_images.append(item)
        else:
            # 非主图严重失败：剔除
            retry_reasons.append(
                f"{role} 图保真评分 {score:.0f}<{DEGRADED_PASS_THRESHOLD}，已剔除"
            )

    # 计算 effective_score
    if main_blocked:
        effective_score = min_score
    elif has_degraded:
        degraded_scores = [
            float(item.get("fidelity_score", DEGRADED_PASS_THRESHOLD))
            for item in filtered_images if isinstance(item, dict) and item.get("fidelity_degraded")
        ]
        effective_score = max(DEGRADED_PASS_THRESHOLD, min(degraded_scores)) if degraded_scores else DEGRADED_PASS_THRESHOLD
    else:
        effective_score = min_score if min_score >= MAIN_FIDELITY_THRESHOLD else min_score

    logger.info(
        f"[product_fidelity_review] 输出: {len(filtered_images)} 张图片, "
        f"effective_score={effective_score}, main_blocked={main_blocked}, has_degraded={has_degraded}"
    )

    return ProductFidelityReviewOutput(
        edited_images=filtered_images,
        fidelity_results=fidelity_results,
        fidelity_score=effective_score,
        has_retried=has_retried,
        retry_count=retry_count,
        retry_reasons=list(set(retry_reasons))
    )
"""
主体保真质检节点（Agent）
修图后、规格图生成前执行。
通过多模态大模型对比修图前后图片，检查商品主体是否保真。
若保真评分 < 80 且未返工过，节点内部调用修图子图重试一次。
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
from graphs.state import ProductFidelityReviewInput, ProductFidelityReviewOutput
from tools.llm_utils import get_text_content, extract_json_dict
from tools.retry_utils import call_with_retry
from graphs.loop_graph import edit_loop_graph


def product_fidelity_review_node(
    state: ProductFidelityReviewInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> ProductFidelityReviewOutput:
    """
    title: 主体保真质检
    desc: 对比修图前后图片，检查商品颜色/材质/图案/结构是否改变，是否出现AI变形或残留水印；评分<80且未返工时内部调用修图子图重试一次，返工后仍<80则标记人工复审
    integrations: 大语言模型
    """
    logger = logging.getLogger("product_fidelity_review")

    ctx = runtime.context

    kept_images: list = state.kept_images if state.kept_images else []
    edited_images: list = state.edited_images if state.edited_images else []
    has_retried: bool = state.has_retried

    if not edited_images:
        logger.warning("[product_fidelity_review] 无修图后图片，跳过保真质检")
        return ProductFidelityReviewOutput(
            fidelity_results=[],
            fidelity_score=0.0,
            has_retried=has_retried,
            retry_count=0,
            retry_reasons=[]
        )

    # 读取配置文件
    cfg_file = os.path.join(os.getenv("COZE_WORKSPACE_PATH"), config["metadata"]["llm_cfg"])
    with open(cfg_file, "r") as fd:
        _cfg: dict = json.load(fd)

    llm_config: dict = _cfg.get("config", {})
    sp: str = _cfg.get("sp", "")
    up: str = _cfg.get("up", "")

    def _evaluate_fidelity(images_to_check: list, original_map: dict) -> tuple:
        """对一批图片执行保真质检，返回 (results, min_score)"""
        results: list = []
        min_score: float = 100.0

        for edited_item in images_to_check:
            edited_url: str = edited_item.get("edited_url", edited_item.get("url", "")) if isinstance(edited_item, dict) else ""
            original_url: str = edited_item.get("original_url", edited_item.get("url", "")) if isinstance(edited_item, dict) else ""
            purpose: str = edited_item.get("output_role", edited_item.get("usage", "unknown")) if isinstance(edited_item, dict) else "unknown"
            edited_idx: int = edited_item.get("index", 0) if isinstance(edited_item, dict) else 0

            if not edited_url:
                continue

            orig_url: str = original_url if original_url else edited_url

            up_tpl = Template(up)
            user_prompt = up_tpl.render({
                "original_url": orig_url,
                "edited_url": edited_url,
                "purpose": purpose,
                "product_name": state.product_name
            })

            try:
                client = LLMClient(ctx=ctx)

                messages = [
                    SystemMessage(content=sp),
                    HumanMessage(content=[
                        {"type": "text", "text": user_prompt},
                        {"type": "image_url", "image_url": {"url": orig_url}},
                        {"type": "text", "text": "以上是修图前原图"},
                        {"type": "image_url", "image_url": {"url": edited_url}},
                        {"type": "text", "text": "以上是修图后图片"}
                    ]),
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
                    fidelity_score = float(result_dict.get("fidelity_score", 0))
                    result_dict["edited_url"] = edited_url
                    result_dict["original_url"] = orig_url
                    result_dict["purpose"] = purpose
                    result_dict["index"] = edited_idx
                    results.append(result_dict)

                    if fidelity_score < min_score:
                        min_score = fidelity_score
                else:
                    logger.warning(f"[product_fidelity_review] 图片{edited_idx} 解析失败，resp={resp_text[:200]}")
                    results.append({
                        "fidelity_score": 50,
                        "pass": False,
                        "needs_retry": True,
                        "retry_prompt": "无法解析保真质检结果",
                        "review_reasons": ["质检结果解析失败"],
                        "edited_url": edited_url,
                        "original_url": orig_url,
                        "purpose": purpose,
                        "index": edited_idx
                    })
                    min_score = min(min_score, 50.0)

            except Exception as e:
                logger.error(f"[product_fidelity_review] 图片{edited_idx} 质检异常: {e}")
                results.append({
                    "fidelity_score": 50,
                    "pass": False,
                    "needs_retry": True,
                    "retry_prompt": f"质检异常: {e}",
                    "review_reasons": [f"质检异常: {e}"],
                    "edited_url": edited_url,
                    "original_url": orig_url,
                    "purpose": purpose,
                    "index": edited_idx
                })
                min_score = min(min_score, 50.0)

        if not results:
            min_score = 0.0
        return results, min_score

    # 构建 original_url → kept_item 映射
    original_map: dict = {}
    for item in kept_images:
        url = item.get("url", "") if isinstance(item, dict) else ""
        if url:
            original_map[url] = item

    # 第一轮保真质检
    fidelity_results, min_score = _evaluate_fidelity(edited_images, original_map)
    logger.info(f"[product_fidelity_review] 第一轮质检 min_score={min_score}, has_retried={has_retried}")

    retry_reasons: list = []

    # 如果评分 < 80 且未返工过，内部调用修图子图重试一次
    if min_score < 80 and not has_retried:
        has_retried = True
        logger.info("[product_fidelity_review] 保真评分<80，启动返工修图")

        # 收集返工原因
        for r in fidelity_results:
            if r.get("needs_retry", False):
                reason = r.get("review_reasons", [])
                if reason:
                    retry_reasons.extend(reason)

        try:
            # 对保真失败的图片重新修图
            retry_edit_input = {
                "kept_images": kept_images,
                "style_profile": state.style_profile if hasattr(state, 'style_profile') else {},
                "product_name": state.product_name,
                "index": 0,
                "results": []
            }
            retry_result = edit_loop_graph.invoke(
                retry_edit_input,
                config=config
            )
            retried_images: list = retry_result.get("results", []) if isinstance(retry_result, dict) else []

            if retried_images:
                # 用返工后的图片替换
                edited_images = retried_images
                # 重新执行保真质检
                fidelity_results, min_score = _evaluate_fidelity(retried_images, original_map)
                logger.info(f"[product_fidelity_review] 返工后质检 min_score={min_score}")
            else:
                logger.warning("[product_fidelity_review] 返工修图无结果，保留原始评分")
        except Exception as e:
            logger.error(f"[product_fidelity_review] 返工修图异常: {e}")
            retry_reasons.append(f"返工修图异常: {e}")

    retry_count = 1 if has_retried else 0

    logger.info(f"[product_fidelity_review] 最终 min_score={min_score}, has_retried={has_retried}")

    score_by_url = {
        str(r.get("edited_url", "")): float(r.get("fidelity_score", 0) or 0)
        for r in fidelity_results
        if isinstance(r, dict)
    }
    filtered_images: list = []
    hard_main_failed = False
    for item in edited_images:
        if not isinstance(item, dict):
            continue
        edited_url = str(item.get("edited_url", item.get("url", "")) or "")
        role = str(item.get("output_role", item.get("usage", "")) or "")
        score = score_by_url.get(edited_url, min_score)
        if role == "reference_only":
            continue
        if score < 80 and role == "main":
            hard_main_failed = True
            filtered_images.append(item)
        elif score < 80 and role in {"detail", "scene", "lifestyle", "banner"}:
            retry_reasons.append(f"{role} 图保真评分 {score:.0f}<80，已从规格图候选中剔除")
            continue
        else:
            filtered_images.append(item)

    # 主图失败才阻断整个商品；非主图失败仅剔除单张，提高整体产出率。
    effective_score = min_score if hard_main_failed else max(80.0, min_score)

    return ProductFidelityReviewOutput(
        edited_images=filtered_images,
        fidelity_results=fidelity_results,
        fidelity_score=effective_score,
        has_retried=has_retried,
        retry_count=retry_count,
        retry_reasons=list(set(retry_reasons))
    )
