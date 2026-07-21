"""节点：从用户提供的小红书页面 HTML 中解析商品图片"""
import re
import html as html_lib
import logging
from typing import List, Set, Tuple
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from utils.file.file import File
from graphs.state import ExtractImagesInput, ExtractImagesOutput, NotePage

logger = logging.getLogger(__name__)

_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_IMG_SRC_RE = re.compile(r'(?:src|data-src|data-original|data-lazy-src)\s*=\s*"([^"]+)"', re.IGNORECASE)
_IMG_SRCSET_RE = re.compile(r'(?:srcset|data-srcset)\s*=\s*"([^"]+)"', re.IGNORECASE)
_IMG_CLASS_RE = re.compile(r'class\s*=\s*"([^"]*)"', re.IGNORECASE)
# 小红书商品图 CDN 白名单：mall-*.xhscdn.com/arkgoods/...（商品图）与 mall-*.xhscdn.com/b/...（图文详情图）
# 天然排除 picasso-static（平台图标）、sns-avatar（头像）、qimg（平台运营图）等噪音域名
_PRODUCT_IMG_RE = re.compile(r"^https://[a-z0-9.-]*xhscdn\.com/(?:arkgoods|b)/", re.IGNORECASE)
_PRODUCT_URL_RE = re.compile(r"https?:\\?/\\?/[a-z0-9.-]*xhscdn\.com/(?:arkgoods|b)/[^\"'<>\\\s]+", re.IGNORECASE)

_MAX_CAROUSEL_PER_PAGE = 12  # 每页轮播图取用量上限（主图候选）
_MAX_DETAIL_PER_PAGE = 12    # 每页详情图取用量上限


def _normalize_url(raw_url: str) -> str:
    url: str = html_lib.unescape(raw_url).strip().replace("\\/", "/")
    if url.startswith("//"):
        url = f"https:{url}"
    # 统一转为 jpg，提升下游多模态分析与图像处理的兼容性
    url = url.replace("format/webp", "format/jpg")
    return url


def _iter_tag_urls(tag: str) -> List[str]:
    urls: List[str] = []
    for src_match in _IMG_SRC_RE.finditer(tag):
        urls.append(src_match.group(1))
    for srcset_match in _IMG_SRCSET_RE.finditer(tag):
        for candidate in srcset_match.group(1).split(","):
            url = candidate.strip().split(" ")[0]
            if url:
                urls.append(url)
    return urls


def _parse_page_images(page_html: str) -> Tuple[List[str], List[str]]:
    """从单页 HTML 提取 (轮播图URL列表, 详情图URL列表)，按出现顺序去重"""
    carousel: List[str] = []
    detail: List[str] = []
    seen: Set[str] = set()
    if not isinstance(page_html, str) or not page_html.strip():
        return carousel, detail
    for tag_match in _IMG_TAG_RE.finditer(page_html):
        tag = tag_match.group(0)
        class_match = _IMG_CLASS_RE.search(tag)
        class_attr = class_match.group(1) if class_match else ""
        for raw_url in _iter_tag_urls(tag):
            url = _normalize_url(raw_url)
            if not _PRODUCT_IMG_RE.match(url) or url in seen:
                continue
            seen.add(url)
            if "carousel-image" in class_attr:
                carousel.append(url)
            else:
                detail.append(url)

    # 有些页面把详情图放在 JSON/内联状态里，不一定落到 img 标签。
    # 这些 URL 仍按出现顺序作为详情候选补充，保持域名白名单过滤。
    for raw_url in _PRODUCT_URL_RE.findall(page_html):
        url = _normalize_url(raw_url)
        if url not in seen:
            seen.add(url)
            detail.append(url)
    return carousel, detail


def extract_images_node(state: ExtractImagesInput, config: RunnableConfig, runtime: Runtime[Context]) -> ExtractImagesOutput:
    """
    title: 小红书页面图片提取
    desc: 解析用户提供的小红书商品页 HTML，提取商品轮播图与图文详情图（白名单过滤 CDN 域名，自动排除头像、平台图标等无关图片）；轮播图优先作为候选，每类限量取用控制成本。
    """
    extracted: List[File] = []
    notes: List[str] = []

    pages: List[NotePage] = []
    note_html_value: str = state.note_html if isinstance(state.note_html, str) else ""
    if note_html_value.strip():
        pages.append(NotePage(html=note_html_value.strip()))
    pages.extend(state.note_pages)

    if not pages:
        notes.append("未提供小红书页面 HTML，仅使用手动上传图片")

    for idx, page in enumerate(pages, start=1):
        page_html = page.html if isinstance(page.html, str) else ""
        page_link = page.link if isinstance(page.link, str) else ""
        label = page_link.strip() if page_link.strip() else f"第{idx}个页面"
        if not page_html.strip():
            notes.append(f"{label}：HTML 内容为空，已跳过")
            continue
        carousel, detail = _parse_page_images(page_html)
        if not carousel and not detail:
            notes.append(f"{label}：未识别到商品图片，请确认提供的是小红书商品页的完整 HTML")
            continue
        picked = carousel[:_MAX_CAROUSEL_PER_PAGE] + detail[:_MAX_DETAIL_PER_PAGE]
        for url in picked:
            extracted.append(File(url=url, file_type="image"))
        notes.append(f"{label}：识别轮播图 {len(carousel)} 张、详情图 {len(detail)} 张，取用 {len(picked)} 张")

    return ExtractImagesOutput(
        extracted_images=extracted,
        extract_notes="；".join(notes),
    )
