"""节点：将结构化处理结果回填飞书多维表格"""
import time
import logging
from typing import Any, Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import FeishuBackfillInput, FeishuBackfillOutput
from tools.feishu_bitable import FeishuBitable, MATERIAL_TABLE_NAME, MATERIAL_TABLE_FIELDS
from tools.retry_utils import call_with_retry

logger = logging.getLogger(__name__)

BASE_NAME = "Shopify商品素材管理"


def _build_table_url(app_token: str, table_id: str) -> str:
    return f"https://feishu.cn/base/{app_token}?table={table_id}"


def feishu_backfill_node(state: FeishuBackfillInput, config: RunnableConfig, runtime: Runtime[Context]) -> FeishuBackfillOutput:
    """
    title: 飞书结果回填
    desc: 将 SKU、图片数量统计、各规格图链接、质量评分、保真评分、风格评分、返工记录等结构化结果写入飞书多维表格；未提供表时自动创建"Shopify商品素材管理"多维表格及标准字段；回填失败不中断流程，错误信息写入回填状态。
    integrations: 飞书多维表格
    """
    # 最终素材状态
    if not state.main_image_url:
        final_status = "处理失败"
    elif state.needs_review:
        final_status = "待人工复审"
    else:
        final_status = "可直接上架"

    # 人工复审优先级
    if final_status == "处理失败":
        review_priority = "高"
    elif state.needs_review:
        review_priority = "中"
    else:
        review_priority = "低"

    # 版权/侵权风险判断
    infringement_risk = "无"
    risk_keywords = ["侵权", "logo", "品牌", "水印"]
    for reason in state.review_reasons:
        for kw in risk_keywords:
            if kw in str(reason):
                infringement_risk = "有风险"
                break

    source_links: List[str] = [p.link.strip() for p in state.note_pages if isinstance(p.link, str) and p.link.strip()]

    # 风格模板名称
    style_name = ""
    if isinstance(state.style_profile, dict):
        style_name = str(state.style_profile.get("style_name", "") or "")
    output_count = len(state.all_output_urls)
    output_rate = round(output_count / state.raw_image_count, 3) if state.raw_image_count else 0.0
    low_score_reasons = "；".join(
        reason for reason in state.review_reasons
        if any(key in str(reason) for key in ("<80", "低", "废弃", "保真", "风格"))
    )

    result_record: Dict[str, Any] = {
        "sku": state.sku,
        "product_name": state.product_name,
        "category": state.category,
        "source_links": source_links,
        "raw_image_count": state.raw_image_count,
        "kept_image_count": state.kept_image_count,
        "removed_image_count": state.removed_image_count,
        "main_image_url": state.main_image_url,
        "gallery_image_urls": state.gallery_image_urls,
        "detail_image_urls": state.detail_image_urls,
        "collection_image_url": state.collection_image_url,
        "home_image_url": state.home_image_url,
        "mobile_image_url": state.mobile_image_url,
        "quality_score": state.quality_score,
        "fidelity_score": state.fidelity_score,
        "style_score": state.style_score,
        "needs_review": state.needs_review,
        "review_reasons": state.review_reasons,
        "process_status": final_status,
        "style_profile": style_name,
        "has_retried": state.has_retried,
        "retry_count": state.retry_count,
        "retry_reasons": state.retry_reasons,
        "spec_gen_method": state.spec_gen_method,
        "main_source": state.main_source,
        "banner_source": state.banner_source,
        "best_raw_score": state.best_raw_score,
        "main_candidate_score": state.main_candidate_score,
        "detail_candidate_score": state.detail_candidate_score,
        "repairable_image_count": state.repairable_image_count,
        "reference_image_count": state.reference_image_count,
        "output_rate": output_rate,
        "output_style_summary": state.output_style_summary,
        "file_naming_rule": "{SKU}-main-01.jpg / {SKU}-gallery-XX.jpg / {SKU}-detail-XX.jpg / {SKU}-collection-01.jpg / {SKU}-home-01.jpg / {SKU}-mobile-01.jpg",
    }

    record_id = ""
    table_url = ""
    feishu_status = ""

    try:
        client = FeishuBitable()
        app_token = state.feishu_app_token or ""
        table_id = state.feishu_table_id or ""

        # 未指定多维表格 → 自动创建
        base_url = ""
        if not app_token:
            base_resp = call_with_retry(lambda: client.create_base(name=BASE_NAME), retries=2, delay=2.0)
            base_data = base_resp.get("data", {})
            app_info = base_data.get("app", {})
            if not isinstance(app_info, dict):
                app_info = {}
            app_token = str(app_info.get("app_token", "") or base_data.get("app_token", "") or "")
            base_url = str(app_info.get("url", "") or "")
            logger.info(f"[feishu_backfill] 已创建多维表格: {app_token}")

        # 未指定数据表 → 查找同名表或按标准字段创建
        if app_token and not table_id:
            try:
                tables_resp = client.list_tables(app_token)
                table_items = tables_resp.get("data", {}).get("items", []) or []
                for item in table_items:
                    if isinstance(item, dict) and item.get("name") == MATERIAL_TABLE_NAME:
                        table_id = str(item.get("table_id", "") or "")
                        break
            except Exception as exc:
                logger.warning(f"[feishu_backfill] 查询数据表失败: {exc}")
            if not table_id:
                table_resp = call_with_retry(
                    lambda: client.create_table(app_token, MATERIAL_TABLE_NAME, MATERIAL_TABLE_FIELDS),
                    retries=2,
                    delay=2.0,
                )
                table_id = str(table_resp.get("data", {}).get("table_id", "") or "")
                logger.info(f"[feishu_backfill] 已创建数据表: {table_id}")

        if not app_token or not table_id:
            raise Exception("飞书 app_token 或 table_id 获取失败")

        fields: Dict[str, Any] = {
            "SKU": state.sku,
            "商品名称": state.product_name,
            "商品分类": state.category,
            "原始链接": "\n".join(source_links),
            "素材状态": final_status,
            "原始图片数量": state.raw_image_count,
            "保留图片数量": state.kept_image_count,
            "剔除图片数量": state.removed_image_count,
            "可修复图片数量": state.repairable_image_count,
            "参考图数量": state.reference_image_count,
            "产出率": output_rate,
            "主图链接": state.main_image_url,
            "详情图链接": "\n".join(state.detail_image_urls),
            "画廊图链接": "\n".join(state.gallery_image_urls),
            "集合页图链接": state.collection_image_url,
            "首页图链接": state.home_image_url,
            "移动端图链接": state.mobile_image_url,
            "图片质量评分": state.quality_score,
            "主体保真评分": state.fidelity_score,
            "风格一致性评分": state.style_score,
            "是否建议人工复审": "是" if state.needs_review else "否",
            "复审原因": "；".join(state.review_reasons),
            "处理结果链接": "\n".join(state.all_output_urls),
            "处理时间": int(time.time() * 1000),
            "风格模板": style_name,
            "原图最高评分": state.best_raw_score,
            "主图候选评分": state.main_candidate_score,
            "详情图候选评分": state.detail_candidate_score,
            "风格分配摘要": state.output_style_summary,
            "素材分层": state.selection_notes,
            "最终分配风格": state.output_style_summary,
            "低分图片原因": low_score_reasons,
            "是否返工过": "是" if state.has_retried else "否",
            "返工次数": state.retry_count,
            "返工原因": "；".join(state.retry_reasons),
            "修图模型": "doubao-seedream-5-0-260128",
            "规格图生成方式": state.spec_gen_method,
            "主图来源": state.main_source,
            "Banner来源": state.banner_source,
            "人工复审优先级": review_priority,
            "人工复审结论": "待复审" if state.needs_review else "免复审",
            "Shopify上传状态": "未上架",
            "版权/侵权风险": infringement_risk,
            "备注": "；".join(state.process_warnings) if state.process_warnings else "",
        }

        add_resp = call_with_retry(
            lambda: client.add_records(app_token, table_id, [{"fields": fields}]),
            retries=2,
            delay=2.0,
        )
        records = add_resp.get("data", {}).get("records", []) or []
        if records and isinstance(records[0], dict):
            record_id = str(records[0].get("record_id", "") or "")
        table_url = base_url if base_url else _build_table_url(app_token, table_id)
        feishu_status = "回填成功"
        logger.info(f"[feishu_backfill] 记录已写入: {record_id}")
    except Exception as exc:
        logger.error(f"[feishu_backfill] 回填失败: {exc}")
        feishu_status = f"回填失败：{exc}"

    return FeishuBackfillOutput(
        feishu_record_id=record_id,
        feishu_table_url=table_url,
        feishu_status=feishu_status,
        process_status=final_status,
        result_record=result_record,
    )
