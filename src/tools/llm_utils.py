"""LLM 响应处理工具：安全提取文本内容与 JSON 对象"""
import json
import re
from typing import Any, Dict, List, Optional


def get_text_content(content: Any) -> str:
    """
    安全地从 LLM 响应 content 中提取纯文本。
    content 可能是 str、list[str] 或 list[dict]（多模态响应块）。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if content and all(isinstance(item, str) for item in content):
            return " ".join(content)
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return " ".join(parts)
    return str(content)


def extract_json_dict(text: str) -> Dict[str, Any]:
    """
    从 LLM 输出文本中提取第一个 JSON 对象并解析。
    支持 ```json ... ``` 代码块包裹或裸 JSON。
    :raises ValueError: 未找到合法 JSON 对象
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("LLM 响应为空，无法解析 JSON")
    cleaned: str = text.strip()

    candidate: Optional[str] = None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fenced is not None:
        candidate = fenced.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = cleaned[start:end + 1]

    if candidate is None:
        raise ValueError("LLM 响应中未找到 JSON 对象")

    data: Any = json.loads(candidate)
    if not isinstance(data, dict):
        raise ValueError("LLM 响应 JSON 不是对象结构")
    return data
