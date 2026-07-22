"""节点：按命名规则上传规格图到对象存储，产出交付链接"""
import os
import re
import logging
from typing import Dict, List
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from coze_coding_dev_sdk.s3 import S3SyncStorage
from graphs.state import FinalizeUploadInput, FinalizeUploadOutput
from tools.retry_utils import call_with_retry

logger = logging.getLogger(__name__)

PRESIGN_EXPIRE_SECONDS = 30 * 24 * 3600  # 链接有效期 30 天
SPEC_ORDER = ["main", "gallery", "detail", "collection", "home", "mobile"]


def _safe_sku(sku: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", sku.strip())
    return cleaned or "SKU"


def finalize_upload_node(state: FinalizeUploadInput, config: RunnableConfig, runtime: Runtime[Context]) -> FinalizeUploadOutput:
    """
    title: 命名上传与结果整理
    desc: 将本地规格图按 {SKU}-用途-编号.webp 规则命名并上传对象存储，生成带有效期的访问链接；自动检测 WebP/JPEG content_type；无合格素材时走失败兗底，状态标记为处理失败。
    integrations: 对象存储
    """
    safe = _safe_sku(state.sku)
    warnings: List[str] = []

    if state.extract_notes and ("失败" in state.extract_notes or "解析失败" in state.extract_notes):
        warnings.append(f"链接提取存在失败：{state.extract_notes}")

    urls_by_spec: Dict[str, List[str]] = {key: [] for key in SPEC_ORDER}

    if not state.spec_files:
        warnings.append("无合格图片产出，请检查原始链接与素材质量")
        return FinalizeUploadOutput(
            main_image_url="",
            gallery_image_urls=[],
            detail_image_urls=[],
            collection_image_url="",
            home_image_url="",
            mobile_image_url="",
            all_output_urls=[],
            process_warnings=warnings,
            process_status="处理失败：无合格图片",
        )

    storage = S3SyncStorage(
        endpoint_url=os.getenv("COZE_BUCKET_ENDPOINT_URL"),
        access_key="",
        secret_key="",
        bucket_name=os.getenv("COZE_BUCKET_NAME"),
        region="cn-beijing",
    )

    for spec in state.spec_files:
        if not isinstance(spec, dict):
            continue
        name = str(spec.get("name", "") or "")
        path = str(spec.get("path", "") or "")
        kind = str(spec.get("spec", "") or "")
        if not name or not path or kind not in urls_by_spec:
            continue
        try:
            with open(path, "rb") as fd:
                data: bytes = fd.read()
            # 根据文件扩展名自动检测 content_type
            ct = "image/webp" if name.lower().endswith(".webp") else "image/jpeg"
            object_name = f"shopify/{safe}/{name}"
            key = call_with_retry(
                lambda d=data, n=object_name, c=ct: storage.upload_file(file_content=d, file_name=n, content_type=c),
                retries=2,
                delay=1.5,
            )
            url = storage.generate_presigned_url(key=key, expire_time=PRESIGN_EXPIRE_SECONDS)
            if isinstance(url, str) and url:
                urls_by_spec[kind].append(url)
            else:
                warnings.append(f"{name} 获取访问链接失败")
        except Exception as exc:
            logger.warning(f"[finalize_upload] {name} 上传失败: {exc}")
            warnings.append(f"{name} 上传失败：{exc}")

    if any(isinstance(s, dict) and s.get("source") == "fallback" for s in state.spec_files):
        warnings.append("部分规格图使用兜底裁切产出（AI 精修失败），建议人工重点检查")

    main_url = urls_by_spec["main"][0] if urls_by_spec["main"] else ""
    all_urls: List[str] = []
    for key in SPEC_ORDER:
        all_urls.extend(urls_by_spec[key])

    process_status = "处理完成" if main_url else "处理失败：图片上传失败"

    return FinalizeUploadOutput(
        main_image_url=main_url,
        gallery_image_urls=urls_by_spec["gallery"],
        detail_image_urls=urls_by_spec["detail"],
        collection_image_url=urls_by_spec["collection"][0] if urls_by_spec["collection"] else "",
        home_image_url=urls_by_spec["home"][0] if urls_by_spec["home"] else "",
        mobile_image_url=urls_by_spec["mobile"][0] if urls_by_spec["mobile"] else "",
        all_output_urls=all_urls,
        process_warnings=warnings,
        process_status=process_status,
    )
