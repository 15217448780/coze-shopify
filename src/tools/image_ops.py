"""图像处理工具：下载、居中裁切（cover）、缩放、WebP/JPEG 输出、尺码表程序化渲染"""
import io
import os
import time
import logging
import requests
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def download_image_bytes(url: str, timeout: int = 45, max_retries: int = 3) -> bytes:
    """下载图片字节内容，失败指数退避重试，最终失败抛异常"""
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
                wait = 2.0 * (2.0 ** attempt)  # 指数退避：2s, 4s, 8s
                logger.warning(f"[image_ops] 下载失败(第{attempt+1}次)，{wait:.0f}s后重试: {url[:100]} - {e}")
                time.sleep(wait)
    raise last_exc


def cover_resize_bytes(
    data: bytes, target_w: int, target_h: int, out_path: str,
    fmt: str = "WEBP", quality: int = 85,
) -> str:
    """
    将图片字节按 cover 模式（居中裁切填满）处理为目标尺寸并保存。
    fmt: 输出格式，'WEBP'（默认，Shopify 推荐）或 'JPEG'。
    quality: 压缩质量，主图建议 92，详情/画廊建议 85，移动端建议 80。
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
    img.save(out_path, format=fmt, quality=quality)
    return out_path


def cover_resize_url(
    url: str, target_w: int, target_h: int, out_path: str,
    fmt: str = "WEBP", quality: int = 85,
) -> str:
    """下载 URL 图片并做 cover 裁切缩放到目标尺寸"""
    data = download_image_bytes(url)
    return cover_resize_bytes(data, target_w, target_h, out_path, fmt=fmt, quality=quality)


def cover_resize_file(
    src_path: str, target_w: int, target_h: int, out_path: str,
    fmt: str = "WEBP", quality: int = 85,
) -> str:
    """读取本地图片文件并做 cover 裁切缩放到目标尺寸"""
    with open(src_path, "rb") as fd:
        data: bytes = fd.read()
    return cover_resize_bytes(data, target_w, target_h, out_path, fmt=fmt, quality=quality)


# ============================================================
# 尺码表 / 结构化数据图 PIL 程序化渲染
# ============================================================

_BG_COLOR = (245, 245, 240)
_HEADER_BG = (232, 232, 229)
_BORDER_COLOR = (200, 200, 196)
_TEXT_COLOR = (51, 51, 51)
_HEADER_TEXT_COLOR = (80, 80, 80)
_ACCENT_COLOR = (139, 115, 85)


def _get_font(size: int, bold: bool = False) -> "ImageFont.FreeTypeFont":
    """获取字体，优先系统英文字体，回退默认"""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def render_size_chart_image(
    table_data: dict,
    out_path: str,
    width: int = 2048,
    height: int = 2048,
    fmt: str = "WEBP",
    quality: int = 85,
) -> str:
    """
    用 PIL 程序化渲染干净的英文尺码表图片。
    绕开 AI 文字生成，保证拼写 100% 正确、无中文残留、无 AI 水印。

    table_data 结构：
    {
        "title": "SIZE CHART",
        "subtitle": "Pet Harness Sizing Guide",
        "columns": ["Size", "Neck (cm)", "Chest (cm)", "Weight (kg)"],
        "rows": [["S", "28-33", "36-46", "2-5"], ...],
        "notes": ["* Manual measurement may have 1-2 cm error."],
        "measurement_diagram_labels": ["Neck", "Chest"]
    }
    """
    img = Image.new("RGB", (width, height), _BG_COLOR)
    draw = ImageDraw.Draw(img)

    margin_x = int(width * 0.08)
    margin_top = int(height * 0.08)
    content_width = width - 2 * margin_x

    title_font = _get_font(int(height * 0.04), bold=True)
    subtitle_font = _get_font(int(height * 0.022))
    header_font = _get_font(int(height * 0.024), bold=True)
    cell_font = _get_font(int(height * 0.023))
    note_font = _get_font(int(height * 0.018))

    y = margin_top

    title = str(table_data.get("title", "SIZE CHART"))
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_w = title_bbox[2] - title_bbox[0]
    draw.text(((width - title_w) // 2, y), title, fill=_ACCENT_COLOR, font=title_font)
    y += int(height * 0.06)

    subtitle = str(table_data.get("subtitle", ""))
    if subtitle:
        sub_bbox = draw.textbbox((0, 0), subtitle, font=subtitle_font)
        sub_w = sub_bbox[2] - sub_bbox[0]
        draw.text(((width - sub_w) // 2, y), subtitle, fill=_HEADER_TEXT_COLOR, font=subtitle_font)
        y += int(height * 0.04)

    columns = table_data.get("columns", [])
    rows = table_data.get("rows", [])
    if not columns or not rows:
        draw.text((margin_x, y), "No size data available", fill=_TEXT_COLOR, font=cell_font)
        _save_chart(img, out_path, fmt=fmt, quality=quality)
        return out_path

    num_cols = len(columns)
    col_width = content_width // num_cols
    row_height = int(height * 0.052)
    table_left = margin_x

    draw.rectangle(
        [table_left, y, table_left + content_width, y + row_height],
        fill=_HEADER_BG, outline=_BORDER_COLOR,
    )
    for ci, col_name in enumerate(columns):
        cx = table_left + ci * col_width + int(col_width * 0.08)
        draw.text((cx, y + int(row_height * 0.25)), str(col_name), fill=_HEADER_TEXT_COLOR, font=header_font)
    y += row_height

    for ri, row in enumerate(rows):
        bg = _BG_COLOR if ri % 2 == 0 else (250, 250, 247)
        draw.rectangle(
            [table_left, y, table_left + content_width, y + row_height],
            fill=bg, outline=_BORDER_COLOR,
        )
        for ci in range(num_cols):
            cell_val = str(row[ci]) if ci < len(row) else ""
            cx = table_left + ci * col_width + int(col_width * 0.08)
            draw.text((cx, y + int(row_height * 0.25)), cell_val, fill=_TEXT_COLOR, font=cell_font)
        y += row_height

    y += int(height * 0.04)

    diagram_labels = table_data.get("measurement_diagram_labels", [])
    if diagram_labels:
        label_text = "How to Measure: " + " · ".join(str(lb) for lb in diagram_labels)
        draw.text((margin_x, y), label_text, fill=_ACCENT_COLOR, font=subtitle_font)
        y += int(height * 0.04)

    notes = table_data.get("notes", [])
    for note in notes:
        draw.text((margin_x, y), str(note), fill=_HEADER_TEXT_COLOR, font=note_font)
        y += int(height * 0.03)

    _save_chart(img, out_path, fmt=fmt, quality=quality)
    return out_path


def _save_chart(img: Image.Image, out_path: str, fmt: str = "WEBP", quality: int = 85) -> None:
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    img.save(out_path, format=fmt, quality=quality)
