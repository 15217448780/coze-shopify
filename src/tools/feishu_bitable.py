"""飞书多维表格工具：建表、追加记录"""
import os
import json
import logging
import time
import requests
from typing import Any, Dict, List, Optional
from coze_workload_identity import Client as WorkloadClient

try:
    from cozeloop.decorator import observe
except Exception:
    def observe(func):  # type: ignore
        return func

logger = logging.getLogger(__name__)

BASE_URL = "https://open.larkoffice.com/open-apis"
MATERIAL_TABLE_NAME = "商品素材处理记录"

MATERIAL_TABLE_FIELDS: List[Dict[str, Any]] = [
    # 基础字段
    {"field_name": "SKU", "type": 1},
    {"field_name": "商品名称", "type": 1},
    {"field_name": "商品分类", "type": 1},
    {"field_name": "原始链接", "type": 1},
    {"field_name": "素材状态", "type": 1},
    {"field_name": "处理结果链接", "type": 1},
    # 图片统计
    {"field_name": "原始图片数量", "type": 2},
    {"field_name": "保留图片数量", "type": 2},
    {"field_name": "剔除图片数量", "type": 2},
    {"field_name": "可修复图片数量", "type": 2},
    {"field_name": "参考图数量", "type": 2},
    {"field_name": "产出率", "type": 2},
    # Shopify 规格图
    {"field_name": "主图链接", "type": 1},
    {"field_name": "详情图链接", "type": 1},
    {"field_name": "画廊图链接", "type": 1},
    {"field_name": "集合页图链接", "type": 1},
    {"field_name": "首页图链接", "type": 1},
    {"field_name": "移动端图链接", "type": 1},
    # 质量评估
    {"field_name": "图片质量评分", "type": 2},
    {"field_name": "主体保真评分", "type": 2},
    {"field_name": "风格一致性评分", "type": 2},
    {"field_name": "是否建议人工复审", "type": 1},
    {"field_name": "复审原因", "type": 1},
    {"field_name": "处理时间", "type": 2},
    # 新增：风格与保真
    {"field_name": "风格模板", "type": 1},
    {"field_name": "原图最高评分", "type": 2},
    {"field_name": "主图候选评分", "type": 2},
    {"field_name": "详情图候选评分", "type": 2},
    {"field_name": "风格分配摘要", "type": 1},
    {"field_name": "素材分层", "type": 1},
    {"field_name": "最终分配风格", "type": 1},
    {"field_name": "低分图片原因", "type": 1},
    # 新增：返工信息
    {"field_name": "是否返工过", "type": 1},
    {"field_name": "返工次数", "type": 2},
    {"field_name": "返工原因", "type": 1},
    # 新增：修图与规格
    {"field_name": "修图模型", "type": 1},
    {"field_name": "规格图生成方式", "type": 1},
    {"field_name": "主图来源", "type": 1},
    {"field_name": "Banner来源", "type": 1},
    # 新增：SEO alt text
    {"field_name": "主图 alt text", "type": 1},
    {"field_name": "详情图 alt text", "type": 1},
    {"field_name": "画廊图 alt text", "type": 1},
    {"field_name": "集合页图 alt text", "type": 1},
    {"field_name": "首页图 alt text", "type": 1},
    {"field_name": "移动端 alt text", "type": 1},
    {"field_name": "图片输出格式", "type": 1},
    # 新增：人工复审与上架
    {"field_name": "人工复审优先级", "type": 1},
    {"field_name": "人工复审结论", "type": 1},
    {"field_name": "Shopify上传状态", "type": 1},
    {"field_name": "版权/侵权风险", "type": 1},
    {"field_name": "备注", "type": 1},
]


class FeishuBitable:
    def __init__(self, ctx: Optional[Any] = None) -> None:
        self._ctx = ctx
        self._token: str = ""
        self._headers: Dict[str, str] = {}

    @staticmethod
    def _safe_json_resp(resp: requests.Response) -> Dict[str, Any]:
        """安全解析 HTTP 响应 JSON，处理 500 等异常状态码"""
        if resp.status_code >= 500:
            raise Exception(f"飞书API服务异常 (HTTP {resp.status_code}): {resp.text[:200]}")
        try:
            rj: Dict[str, Any] = resp.json()
        except (json.JSONDecodeError, ValueError) as e:
            raise Exception(f"飞书API响应解析失败 (HTTP {resp.status_code}): {resp.text[:200]}") from e
        return rj

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> Dict[str, Any]:
        """带重试的 HTTP 请求，处理 500 和网络异常"""
        max_retries = 3
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                if method == "GET":
                    resp = requests.get(url, headers=self._headers, timeout=30, **kwargs)
                else:
                    resp = requests.post(url, headers=self._headers, timeout=30, **kwargs)
                rj = self._safe_json_resp(resp)
                # 飞书 code=0 表示成功
                if rj.get("code", -1) == 0:
                    return rj
                # 非成功但非500的飞书业务错误，直接返回（由调用方处理）
                return rj
            except Exception as e:
                last_exc = e
                if attempt < max_retries - 1:
                    wait = 2.0 * (attempt + 1)
                    logger.warning(f"[feishu] 请求失败(第{attempt+1}次)，{wait}s后重试: {e}")
                    time.sleep(wait)
        raise last_exc if last_exc else Exception("飞书API请求失败: 未知错误")

    def _get_token(self) -> str:
        if self._token:
            return self._token
        wl_client = WorkloadClient()
        cred = wl_client.get_integration_credential("integration-feishu-base")
        if not cred:
            raise Exception("未获取到飞书集成凭证")
        _token_val = ""
        if isinstance(cred, dict):
            _token_val = str(cred.get("access_token", "") or cred.get("token", "") or "")
        else:
            _token_val = str(cred or "")
        self._token = _token_val
        if not self._token:
            raise Exception("飞书 token 为空")
        self._headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
        }
        return self._token

    @observe()
    def create_base(self, name: str) -> Dict[str, Any]:
        self._get_token()
        url = f"{BASE_URL}/bitable/v1/apps"
        body = {"name": name, "folder_token": ""}
        rj = self._request_with_retry("POST", url, json=body)
        if rj.get("code", -1) != 0:
            raise Exception(f"create_base 失败: {rj}")
        return rj

    @observe()
    def list_tables(self, app_token: str) -> Dict[str, Any]:
        self._get_token()
        url = f"{BASE_URL}/bitable/v1/apps/{app_token}/tables?page_size=100"
        rj = self._request_with_retry("GET", url)
        if rj.get("code", -1) != 0:
            raise Exception(f"list_tables 失败: {rj}")
        return rj

    @observe()
    def create_table(self, app_token: str, table_name: str, fields: List[Dict[str, Any]]) -> Dict[str, Any]:
        self._get_token()
        url = f"{BASE_URL}/bitable/v1/apps/{app_token}/tables"
        body: Dict[str, Any] = {"table": {"name": table_name, "fields": fields}}
        rj = self._request_with_retry("POST", url, json=body)
        if rj.get("code", -1) != 0:
            raise Exception(f"create_table 失败: {rj}")
        return rj

    def _get_table_fields(self, app_token: str, table_id: str) -> List[str]:
        """获取数据表实际存在的字段名列表"""
        self._get_token()
        url = f"{BASE_URL}/bitable/v1/apps/{app_token}/tables/{table_id}/fields?page_size=100"
        try:
            rj = self._request_with_retry("GET", url)
        except Exception as e:
            logger.warning(f"[feishu] 获取字段列表失败: {e}")
            return []
        if rj.get("code", -1) != 0:
            return []
        items = rj.get("data", {}).get("items", []) or []
        return [str(item.get("field_name", "")) for item in items if isinstance(item, dict)]

    @observe()
    def add_records(self, app_token: str, table_id: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        self._get_token()
        url = f"{BASE_URL}/bitable/v1/apps/{app_token}/tables/{table_id}/records/batch_create"

        def _do_post(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
            body: Dict[str, Any] = {"records": [{"fields": r.get("fields", {})} for r in recs]}
            return self._request_with_retry("POST", url, json=body)

        rj: Dict[str, Any] = _do_post(records)
        if rj.get("code", -1) != 0:
            # 遇到 FieldNameNotFound → 获取实际字段名列表，过滤后重试
            err_msg = str(rj.get("msg", "") or "")
            if "FieldNameNotFound" in err_msg or "field_name not found" in err_msg:
                valid_fields = self._get_table_fields(app_token, table_id)
                if valid_fields:
                    filtered_records: List[Dict[str, Any]] = []
                    for rec in records:
                        raw_fields = rec.get("fields", {})
                        if isinstance(raw_fields, dict):
                            filtered = {k: v for k, v in raw_fields.items() if k in valid_fields}
                        else:
                            filtered = {}
                        filtered_records.append({"fields": filtered})
                    rj = _do_post(filtered_records)
            if rj.get("code", -1) != 0:
                raise Exception(f"add_records 失败: {rj}")
        return rj
