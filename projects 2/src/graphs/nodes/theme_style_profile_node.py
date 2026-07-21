"""Shopify 主题风格模板节点：输出宠物买手店固定风格系统。"""
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime
from coze_coding_utils.runtime_ctx.context import Context
from graphs.state import ThemeStyleProfileInput, ThemeStyleProfileOutput


def theme_style_profile_node(
    state: ThemeStyleProfileInput,
    config: RunnableConfig,
    runtime: Runtime[Context]
) -> ThemeStyleProfileOutput:
    """
    title: Shopify主题风格模板
    desc: 生成 studio_clean / pet_lifestyle / detail_editorial / banner_whitespace 四套固定风格，并固定宠物商铺图册结构与英文文案规则。
    """
    _ = config, runtime.context, state.product_name

    style_profile: dict[str, object] = {
        "style_name": "pet_boutique_gallery_system",
        "global": {
            "lighting": "soft natural daylight, even exposure",
            "color_temperature": "neutral warm",
            "contrast": "medium",
            "saturation": "natural, not vivid",
            "texture": "realistic product texture, not plastic",
            "store_positioning": "premium pet boutique / buyer-selected pet products",
            "gallery_mix": "about 40% clean product-only images, 40% pet-with-product usage images, 20% detail/size/function images",
            "pet_display_rule": "for wearable, carrier, leash, harness, raincoat, cooling vest and apparel products, include real pet usage images whenever source material allows",
            "product_display_rule": "the product must remain the commercial hero; pets prove fit, scale and comfort but must not obscure key product structure",
            "text_language": "English only on output images",
        },
        "studio_clean": {
            "background": "warm white or light gray",
            "lighting": "soft natural daylight",
            "composition": "centered, product occupies 75%-85%",
            "shadow": "soft realistic shadow",
            "pet_rule": "product-only preferred; pet is optional only if it improves scale without hiding the product",
            "use_for": ["main", "collection"],
        },
        "pet_lifestyle": {
            "background": "warm white, light wood, light gray, low-saturation natural scene",
            "lighting": "soft daylight, neutral warm",
            "composition": "natural pet-with-product composition with clean surroundings; show fit, scale, comfort and use case",
            "shadow": "natural soft shadow",
            "use_for": ["detail", "lifestyle", "mood"],
        },
        "detail_editorial": {
            "background": "soft clean background",
            "lighting": "natural light, texture visible",
            "composition": "close-up or partial detail, material, craft, buckles, zippers, straps, fabric and sizing information emphasized",
            "shadow": "soft",
            "use_for": ["detail", "selling_point", "gallery"],
        },
        "banner_whitespace": {
            "background": "clean extended warm white or natural low-saturation background",
            "lighting": "soft daylight",
            "composition": "16:9, product on one side, whitespace on the other",
            "shadow": "soft natural",
            "use_for": ["banner", "home"],
        },
        "text_localization": {
            "output_language": "English",
            "rule": "If source images contain Chinese product, size, function or selling-point text, replace it with concise natural English; remove platform UI, watermarks, social captions and unrelated text.",
            "forbidden": "No Chinese characters may remain in final Shopify output images.",
            "tone": "short premium ecommerce copy, not loud marketplace copy",
        },
        "global_forbidden": [
            "change product color",
            "change product material",
            "change product structure",
            "add unauthorized logo",
            "add unrelated text",
            "leave Chinese text visible",
            "leave social platform UI or watermark visible",
            "fake details",
            "Xiaohongshu heavy filter",
            "plastic AI look",
            "overexposure",
        ],
    }

    return ThemeStyleProfileOutput(style_profile=style_profile)
