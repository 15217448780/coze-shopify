"""节点：Shopify 规格图生成（纯 PIL，禁止二次图生图，输出 WebP）"""
import os
import re
import logging
from typing import Any, Dict, List
from PIL import Image
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import GenerateSpecsInput, GenerateSpecsOutput
from tools.image_ops import cover_resize_url, cover_resize_file

logger = logging.getLogger(__name__)

# WebP 输出格式 + 按规格分级压缩质量
FMT = "WEBP"
EXT = "webp"
QUALITY_MAP = {
    "main": 92,        # 主图最高质量
    "detail": 85,      # 详情图平衡
    "gallery": 85,     # 画廊图平衡
    "collection": 85,  # 集合页平衡
    "home": 85,        # 首页图平衡
    "mobile": 80,      # 移动端优先体积
}


def _safe_sku(sku: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]", "-", sku.strip())
    return cleaned or "SKU"


def _score(item: Dict[str, Any]) -> float:
    try:
        return float(item.get("quality_score", 0) or 0)
    except (TypeError, ValueError):
        return 0.0


def _pad_to_ratio(
    img_path: str, target_w: int, target_h: int, out_path: str,
    bg_color=(245, 245, 245), fmt: str = "WEBP", quality: int = 85,
) -> None:
    """将图片按比例缩放后居中放置在目标尺寸画布上（留白而非裁切），背景填充暖白"""
    src = Image.open(img_path).convert("RGB")
    src_w, src_h = src.size
    # 计算缩放比：使图片完全放入目标尺寸内
    scale = min(target_w / src_w, target_h / src_h)
    new_w = int(src_w * scale)
    new_h = int(src_h * scale)
    resized = src.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), bg_color)
    x = (target_w - new_w) // 2
    y = (target_h - new_h) // 2
    canvas.paste(resized, (x, y))
    canvas.save(out_path, fmt, quality=quality)


def generate_specs_node(
    state: GenerateSpecsInput, config: RunnableConfig, runtime: Runtime[Context]
) -> GenerateSpecsOutput:
    """
    title: Shopify规格图生成
    desc: 纯PIL裁切/扩图/留白生成5类规格图，WebP输出+质量分级压缩，禁止二次图生图。主图从最高分main候选裁切2048²；详情图4:5 1600x2000；集合页1:1 1200²；首页16:9 1920x1080用banner/scene候选裁切或主图留白；移动端4:5 1080x1350。
    """
    edited: List[Dict[str, Any]] = [
        e for e in state.edited_images
        if isinstance(e, dict) and isinstance(e.get("edited_url"), str) and e.get("edited_url")
        and str(e.get("assigned_style", "")) != "reference_only"
        and str(e.get("output_role", e.get("usage", ""))) != "reference_only"
    ]
    if not edited:
        logger.warning("[generate_specs] 无修图产出，跳过规格图生成")
        return GenerateSpecsOutput(spec_files=[], spec_gen_method="无修图产出，跳过", main_source="", banner_source="")

    safe = _safe_sku(state.sku)
    workdir = os.path.join("/tmp", f"shopify_{safe}")
    os.makedirs(workdir, exist_ok=True)

    ranked = sorted(edited, key=_score, reverse=True)

    # 按固定风格与输出角色分组
    main_cands = [
        e for e in ranked
        if str(e.get("assigned_style", "")) == "studio_clean" or str(e.get("output_role", e.get("usage", ""))) == "main"
    ]
    detail_cands = [
        e for e in ranked
        if str(e.get("assigned_style", "")) in ("detail_editorial", "pet_lifestyle", "soft_lifestyle")
        or str(e.get("output_role", e.get("usage", ""))) in ("detail", "scene", "lifestyle")
    ]
    lifestyle_cands = [
        e for e in ranked
        if str(e.get("assigned_style", "")) in ("pet_lifestyle", "soft_lifestyle")
        or str(e.get("output_role", e.get("usage", ""))) in ("scene", "lifestyle")
    ]
    banner_cands = [
        e for e in ranked
        if str(e.get("assigned_style", "")) == "banner_whitespace"
        or str(e.get("output_role", e.get("usage", ""))) == "banner"
    ]

    specs: List[Dict[str, Any]] = []
    gen_methods: List[str] = []
    main_src_desc = ""
    banner_src_desc = ""

    # ---- A. 主图：1:1 2048x2048，从最高分main候选裁切 ----
    best_main = main_cands[0] if main_cands else ranked[0]
    best_url = str(best_main.get("edited_url", ""))
    main_src_desc = (
        f"{'studio_clean/main候选' if main_cands else '可修复最高分降级主图'} "
        f"#{ranked.index(best_main) + 1} (score={_score(best_main):.0f}, style={best_main.get('assigned_style', '')})"
    )
    main_name = f"{safe}-main-01.{EXT}"
    main_path = os.path.join(workdir, main_name)
    main_ok = False
    try:
        cover_resize_url(best_url, 2048, 2048, main_path, fmt=FMT, quality=QUALITY_MAP["main"])
        specs.append({
            "spec": "main",
            "name": main_name,
            "path": main_path,
            "source": "crop_resize",
            "needs_review": not bool(main_cands) or bool(best_main.get("assigned_review_flag")),
        })
        gen_methods.append(f"主图: PIL裁切2048² WebP q{QUALITY_MAP['main']}")
        main_ok = True
    except Exception as exc:
        logger.error(f"[generate_specs] 主图处理失败: {exc}")
        gen_methods.append(f"主图: 处理失败({exc})")

    # ---- B. 详情图：4:5 1600x2000，取 detail_editorial / pet_lifestyle（最多4张）----
    detail_pool = detail_cands if detail_cands else ranked[:4]
    for idx, item in enumerate(detail_pool[:4], 1):
        name = f"{safe}-detail-{idx:02d}.{EXT}"
        path = os.path.join(workdir, name)
        try:
            cover_resize_url(str(item.get("edited_url", "")), 1600, 2000, path, fmt=FMT, quality=QUALITY_MAP["detail"])
            specs.append({"spec": "detail", "name": name, "path": path, "source": "crop_resize"})
        except Exception as exc:
            logger.warning(f"[generate_specs] 详情图 {name} 处理失败: {exc}")
    gen_methods.append(f"详情图: PIL裁切1600x2000 WebP q{QUALITY_MAP['detail']} ({len(detail_pool[:4])}张)")

    # ---- 画廊图：剩余图片 1:1 2048，优先 lifestyle/detail 补足 ----
    used_urls = {str(e.get("edited_url", "")) for e in detail_pool[:4]}
    used_urls.add(best_url)
    gallery_source = lifestyle_cands + detail_cands + ranked
    gallery_cands: List[Dict[str, Any]] = []
    seen_gallery = set()
    for item in gallery_source:
        url = str(item.get("edited_url", ""))
        if url and url not in used_urls and url not in seen_gallery:
            gallery_cands.append(item)
            seen_gallery.add(url)
        if len(gallery_cands) >= 3:
            break
    for idx, item in enumerate(gallery_cands, 1):
        name = f"{safe}-gallery-{idx:02d}.{EXT}"
        path = os.path.join(workdir, name)
        try:
            cover_resize_url(str(item.get("edited_url", "")), 2048, 2048, path, fmt=FMT, quality=QUALITY_MAP["gallery"])
            specs.append({"spec": "gallery", "name": name, "path": path, "source": "crop_resize"})
        except Exception as exc:
            logger.warning(f"[generate_specs] 画廊图 {name} 处理失败: {exc}")

    # ---- C. 集合页封面：主图缩放 1:1 1200x1200 ----
    if main_ok:
        coll_name = f"{safe}-collection-01.{EXT}"
        coll_path = os.path.join(workdir, coll_name)
        try:
            cover_resize_file(main_path, 1200, 1200, coll_path, fmt=FMT, quality=QUALITY_MAP["collection"])
            specs.append({"spec": "collection", "name": coll_name, "path": coll_path, "source": "resize"})
            gen_methods.append(f"集合页: PIL缩放1200² WebP q{QUALITY_MAP['collection']}")
        except Exception as exc:
            logger.warning(f"[generate_specs] 集合页处理失败: {exc}")
            gen_methods.append(f"集合页: 处理失败({exc})")
    else:
        gen_methods.append("集合页: 跳过(主图未生成)")

    # ---- D. 首页推荐图：16:9 1920x1080 ----
    # 优先从 banner/scene 候选裁切；无候选时用主图留白
    home_name = f"{safe}-home-01.{EXT}"
    home_path = os.path.join(workdir, home_name)
    home_ok = False
    if banner_cands:
        home_url = str(banner_cands[0].get("edited_url", ""))
        banner_src_desc = f"banner_whitespace候选 (score={_score(banner_cands[0]):.0f})"
        try:
            cover_resize_url(home_url, 1920, 1080, home_path, fmt=FMT, quality=QUALITY_MAP["home"])
            gen_methods.append(f"首页图: PIL裁切1920x1080 WebP q{QUALITY_MAP['home']} (banner_whitespace候选)")
            home_ok = True
        except Exception as exc:
            logger.warning(f"[generate_specs] 首页图(banner)处理失败: {exc}")
            gen_methods.append(f"首页图: banner处理失败({exc})")
    elif lifestyle_cands:
        home_url = str(lifestyle_cands[0].get("edited_url", ""))
        banner_src_desc = f"pet_lifestyle候选 (score={_score(lifestyle_cands[0]):.0f})"
        try:
            cover_resize_url(home_url, 1920, 1080, home_path, fmt=FMT, quality=QUALITY_MAP["home"])
            gen_methods.append(f"首页图: PIL裁切1920x1080 WebP q{QUALITY_MAP['home']} (pet_lifestyle候选)")
            home_ok = True
        except Exception as exc:
            logger.warning(f"[generate_specs] 首页图(lifestyle)处理失败: {exc}")
            gen_methods.append(f"首页图: lifestyle处理失败({exc})")
    elif main_ok:
        # 无合适候选：用主图留白生成
        banner_src_desc = "无banner/scene候选，用主图留白"
        try:
            _pad_to_ratio(main_path, 1920, 1080, home_path, fmt=FMT, quality=QUALITY_MAP["home"])
            gen_methods.append(f"首页图: PIL留白1920x1080 WebP q{QUALITY_MAP['home']} (主图降级)")
            home_ok = True
        except Exception as exc:
            logger.warning(f"[generate_specs] 首页图(留白)处理失败: {exc}")
            gen_methods.append(f"首页图: 留白处理失败({exc})")
    else:
        banner_src_desc = "无可用候选"
        gen_methods.append("首页图: 跳过(无可用候选)")
    if home_ok:
        specs.append({"spec": "home", "name": home_name, "path": home_path, "source": "crop_resize" if (banner_cands or lifestyle_cands) else "pad_whitespace"})

    # ---- E. 移动端展示图：4:5 1080x1350 ----
    if main_ok:
        mob_name = f"{safe}-mobile-01.{EXT}"
        mob_path = os.path.join(workdir, mob_name)
        try:
            cover_resize_file(main_path, 1080, 1350, mob_path, fmt=FMT, quality=QUALITY_MAP["mobile"])
            specs.append({"spec": "mobile", "name": mob_name, "path": mob_path, "source": "crop_resize"})
            gen_methods.append(f"移动端: PIL裁切1080x1350 WebP q{QUALITY_MAP['mobile']}")
        except Exception as exc:
            logger.warning(f"[generate_specs] 移动端处理失败: {exc}")
            gen_methods.append(f"移动端: 处理失败({exc})")
    else:
        gen_methods.append("移动端: 跳过(主图未生成)")

    # ---- 安全区检查：主图在移动端 4:5 裁切后产品主体是否仍完整 ----
    if main_ok:
        try:
            main_img = Image.open(main_path)
            mw, mh = main_img.size
            # 移动端 4:5 裁切：从 1:1 主图上下各裁 10% 得到 4:5
            safe_margin = 0.10
            safe_top = int(mh * safe_margin)
            safe_bottom = mh - safe_top
            # 检查上下边带是否有非背景像素（简化判断：边带平均亮度偏离背景色 > 15 即有内容）
            bg_ref = (245, 245, 240)
            top_strip = main_img.crop((0, 0, mw, safe_top))
            bottom_strip = main_img.crop((0, safe_bottom, mw, mh))

            def _mean_diff(strip: Image.Image, ref: tuple) -> float:
                """计算条带像素平均值与参考色的平均绝对差"""
                pixels = list(strip.getdata())
                if not pixels:
                    return 0.0
                total_r = sum(p[0] for p in pixels)
                total_g = sum(p[1] for p in pixels)
                total_b = sum(p[2] for p in pixels)
                n = len(pixels)
                avg = (total_r / n, total_g / n, total_b / n)
                return (abs(avg[0] - ref[0]) + abs(avg[1] - ref[1]) + abs(avg[2] - ref[2])) / 3.0

            top_diff = _mean_diff(top_strip, bg_ref)
            bot_diff = _mean_diff(bottom_strip, bg_ref)
            if top_diff > 15 or bot_diff > 15:
                logger.warning(
                    f"[generate_specs] 安全区警告: 主图上下 {safe_margin*100:.0f}% 边带存在非背景内容 "
                    f"(top_diff={top_diff:.1f}, bot_diff={bot_diff:.1f})，移动端 4:5 裁切可能截断产品主体"
                )
                gen_methods.append("安全区: 边带存在内容，移动端裁切风险")
            else:
                gen_methods.append("安全区: 通过")
        except Exception as exc:
            logger.debug(f"[generate_specs] 安全区检查跳过: {exc}")

    spec_method_str = "; ".join(gen_methods)
    logger.info(f"[generate_specs] 共生成 {len(specs)} 张规格图, 方式: {spec_method_str}")
    return GenerateSpecsOutput(
        spec_files=specs,
        spec_gen_method=spec_method_str,
        main_source=main_src_desc,
        banner_source=banner_src_desc,
    )
