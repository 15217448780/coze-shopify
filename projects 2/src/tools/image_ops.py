"""图像处理工具：下载、居中裁切（cover）、缩放、JPEG 输出"""
import io
import os
import time
import logging
import requests
from PIL import Image

logger = logging.getLogger(__name__)


def download_image_bytes(url: str, timeout: int = 45, max_retries: int = 3) -> bytes:
    """下载图片字节内容，失败自动重试，最终失败抛异常"""
    if not isinstance(url, str) or not url:
        raise ValueError("无效的图片 URL")
    last_exc: Exception = Exception("未知下载错误")
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout)
            if resp.status_code >= 500:
                raise Exception(f"图片服务器异常 (HTTP {resp.status_code})")
            resp.raise_for_status()
            data: bytes = resp.content
            if not data:
                raise ValueError("图片内容为空")
            return data
        except Exception as e:
            last_exc = e
            if attempt < max_retries - 1:
                wait = 2.0 * (attempt + 1)
                logger.warning(f"[image_ops] 下载失败(第{attempt+1}次)，{wait}s后重试: {url[:100]} - {e}")
                time.sleep(wait)
    raise last_exc


def cover_resize_bytes(data: bytes, target_w: int, target_h: int, out_path: str) -> str:
    """
    将图片字节按 cover 模式（居中裁切填满）处理为目标尺寸并保存为 JPEG。
    商品主体通常位于画面中心，居中裁切可最大程度保留主体。
    """
    img = Image.open(io.BytesIO(data)).convert("RGB")
    src_w, src_h = img.size
    if src_w <= 0 or src_h <= 0:
        raise ValueError("源图片尺寸异常")

    target_ratio = target_w / target_h
    src_ratio = src_w / src_h
    if src_ratio > target_ratio:
        # 源图偏宽：裁左右
        new_w = max(1, int(src_h * target_ratio))
        left = (src_w - new_w) // 2
        img = img.crop((left, 0, left + new_w, src_h))
    else:
        # 源图偏高：裁上下
        new_h = max(1, int(src_w / target_ratio))
        top = (src_h - new_h) // 2
        img = img.crop((0, top, src_w, top + new_h))

    img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.save(out_path, format="JPEG", quality=92)
    return out_path


def cover_resize_url(url: str, target_w: int, target_h: int, out_path: str) -> str:
    """下载 URL 图片并做 cover 裁切缩放到目标尺寸"""
    data = download_image_bytes(url)
    return cover_resize_bytes(data, target_w, target_h, out_path)


def cover_resize_file(src_path: str, target_w: int, target_h: int, out_path: str) -> str:
    """读取本地图片文件并做 cover 裁切缩放到目标尺寸"""
    with open(src_path, "rb") as fd:
        data: bytes = fd.read()
    return cover_resize_bytes(data, target_w, target_h, out_path)
