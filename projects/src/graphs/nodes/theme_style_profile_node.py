"""Shopify 主题风格模板节点：输出四套固定风格系统。"""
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
    desc: 生成 studio_clean / soft_lifestyle / detail_editorial / banner_whitespace 四套固定风格，避免所有图片都被白底化。
    """
    _ = config, runtime.context, state.product_name

    style_profile: dict[str, object] = {
        "style_name": "shopify_fixed_four_style_system",
        "global": {
            "lighting": "soft natural daylight, even exposure",
            "color_temperature": "neutral warm",
            "contrast": "medium",
            "saturation": "natural, not vivid",
            "texture": "realistic product texture, not plastic",
        },
        "studio_clean": {
            "background": "warm white or light gray",
            "lighting": "soft natural daylight",
            "composition": "centered, product occupies 75%-85%",
            "shadow": "soft realistic shadow",
            "use_for": ["main", "collection"],
        },
        "soft_lifestyle": {
            "background": "warm white, light wood, light gray, low-saturation natural scene",
            "lighting": "soft daylight, neutral warm",
            "composition": "natural lifestyle composition with clean surroundings",
            "shadow": "natural soft shadow",
            "use_for": ["detail", "lifestyle", "mood"],
        },
        "detail_editorial": {
            "background": "soft clean background",
            "lighting": "natural light, texture visible",
            "composition": "close-up or partial detail, material and craft emphasized",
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
        "global_forbidden": [
            "change product color",
            "change product material",
            "change product structure",
            "add logo",
            "add text",
            "fake details",
            "Xiaohongshu heavy filter",
            "plastic AI look",
            "overexposure",
        ],
    }

    return ThemeStyleProfileOutput(style_profile=style_profile)
