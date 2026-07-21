"""
小红书 → Shopify 商品图片处理工作流 状态定义
包含：全局状态、图出入参、各节点独立出入参、循环子图出入参
"""
from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field, field_validator
from utils.file.file import File


class NotePage(BaseModel):
    """一个小红书页面：link 仅用于溯源记录，html 用于解析商品图片"""
    link: str = Field(default="", description="小红书页面链接（可选，仅用于记录溯源）")
    html: str = Field(default="", description="小红书页面的 HTML 源码（用于解析商品图片）")


def _coerce_note_pages(value: Any) -> Any:
    """容错：允许 note_pages 元素为纯 HTML 字符串，自动包装为 NotePage"""
    if isinstance(value, list):
        coerced: List[Any] = []
        for item in value:
            if isinstance(item, str):
                coerced.append(NotePage(html=item))
            else:
                coerced.append(item)
        return coerced
    return value


# ============================================================
# 全局状态（贯穿整个工作流的过程数据，节点禁止直接用作出入参）
# ============================================================
class GlobalState(BaseModel):
    """全局状态定义"""
    # ---- 输入 ----
    sku: str = Field(default="", description="商品编号 SKU")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")
    note_pages: List[NotePage] = Field(default=[], description="小红书页面列表（HTML 源码，支持批量）")
    note_html: str = Field(default="", description="单个小红书页面的 HTML 源码（便捷输入，等价于一个 note_pages 元素）")

    @field_validator("note_pages", mode="before")
    @classmethod
    def _v_coerce_note_pages(cls, v: Any) -> Any:
        return _coerce_note_pages(v)
    uploaded_images: List[File] = Field(default=[], description="手动上传的补充图片")
    feishu_app_token: Optional[str] = Field(default=None, description="飞书多维表格 app_token（可选，为空则自动创建）")
    feishu_table_id: Optional[str] = Field(default=None, description="飞书数据表 table_id（可选，为空则自动创建）")
    # ---- 图片提取 ----
    extracted_images: List[File] = Field(default=[], description="从小红书页面 HTML 提取的图片")
    extract_notes: str = Field(default="", description="提取过程说明与失败记录")
    all_images: List[File] = Field(default=[], description="合并去重后的全部候选图片")
    raw_image_count: int = Field(default=0, description="原始图片数量")
    # ---- 分析筛选 ----
    analysis_results: List[Dict[str, Any]] = Field(default=[], description="每张图片的多模态分析结果")
    kept_images: List[Dict[str, Any]] = Field(default=[], description="筛选保留的图片（含用途标签）")
    kept_image_count: int = Field(default=0, description="保留图片数量")
    removed_image_count: int = Field(default=0, description="剔除图片数量")
    selection_notes: str = Field(default="", description="筛选过程说明")
    best_raw_score: float = Field(default=0.0, description="原图最高评分")
    main_candidate_score: float = Field(default=0.0, description="主图候选最高评分")
    detail_candidate_score: float = Field(default=0.0, description="详情图候选最高评分")
    repairable_image_count: int = Field(default=0, description="可修复图片数量")
    reference_image_count: int = Field(default=0, description="仅作为参考的图片数量")
    output_style_summary: str = Field(default="", description="最终分配风格摘要")
    # ---- 风格模板 ----
    style_profile: Dict[str, Any] = Field(default={}, description="Shopify 主题风格模板 JSON")
    # ---- 修图 ----
    edited_images: List[Dict[str, Any]] = Field(default=[], description="修图后的图片（含失败回退信息）")
    # ---- 主体保真质检 ----
    fidelity_results: List[Dict[str, Any]] = Field(default=[], description="每张修图后图片的保真质检结果")
    fidelity_score: float = Field(default=0.0, description="主体保真评分（0-100，取最低值）")
    has_retried: bool = Field(default=False, description="是否已返工过")
    retry_count: int = Field(default=0, description="返工次数")
    retry_reasons: List[str] = Field(default=[], description="返工原因列表")
    # ---- 规格图 ----
    spec_files: List[Dict[str, Any]] = Field(default=[], description="Shopify 规格图本地文件（spec/name/path/source）")
    spec_gen_method: str = Field(default="", description="规格图生成方式（PIL裁切/扩图/留白等）")
    main_source: str = Field(default="", description="主图来源（原图 URL 或候选编号）")
    banner_source: str = Field(default="", description="Banner 来源（原图 URL 或候选编号）")
    # ---- 风格一致性质检 ----
    style_review_results: Dict[str, Any] = Field(default={}, description="风格一致性质检结果")
    style_score: float = Field(default=0.0, description="风格一致性评分（0-100）")
    # ---- 上传结果 ----
    main_image_url: str = Field(default="", description="主图链接")
    gallery_image_urls: List[str] = Field(default=[], description="画廊图链接列表")
    detail_image_urls: List[str] = Field(default=[], description="详情图链接列表")
    collection_image_url: str = Field(default="", description="集合页封面图链接")
    home_image_url: str = Field(default="", description="首页推荐图链接")
    mobile_image_url: str = Field(default="", description="移动端展示图链接")
    all_output_urls: List[str] = Field(default=[], description="全部输出图片链接")
    process_warnings: List[str] = Field(default=[], description="处理过程告警（兜底/失败信息）")
    # ---- 质量复审 ----
    quality_score: float = Field(default=0.0, description="图片质量评分（0-100）")
    needs_review: bool = Field(default=True, description="是否建议人工复审")
    review_reasons: List[str] = Field(default=[], description="复审原因列表")
    # ---- 结果回填 ----
    process_status: str = Field(default="处理中", description="素材状态：处理中/处理完成/处理失败")
    result_record: Dict[str, Any] = Field(default={}, description="结构化处理结果记录")
    feishu_record_id: str = Field(default="", description="飞书记录 ID")
    feishu_table_url: str = Field(default="", description="飞书数据表链接")
    feishu_status: str = Field(default="", description="飞书回填状态")


# ============================================================
# 图输入 / 输出
# ============================================================
class GraphInput(BaseModel):
    """工作流的输入"""
    sku: str = Field(..., description="商品编号 SKU，用于文件命名与记录绑定")
    product_name: str = Field(..., description="商品名称")
    category: str = Field(..., description="商品分类")
    note_pages: List[NotePage] = Field(default=[], description="小红书页面列表（含 HTML 源码），支持批量")
    note_html: str = Field(default="", description="单个小红书页面的 HTML 源码（便捷输入，粘贴整页 HTML 即可）")
    uploaded_images: List[File] = Field(default=[], description="手动上传的补充图片（可选）")

    @field_validator("note_pages", mode="before")
    @classmethod
    def _v_coerce_note_pages(cls, v: Any) -> Any:
        return _coerce_note_pages(v)
    feishu_app_token: Optional[str] = Field(default=None, description="飞书多维表格 app_token（可选，不填则自动创建新表）")
    feishu_table_id: Optional[str] = Field(default=None, description="飞书数据表 table_id（可选）")


class GraphOutput(BaseModel):
    """工作流的输出"""
    sku: str = Field(..., description="商品编号 SKU")
    product_name: str = Field(..., description="商品名称")
    process_status: str = Field(..., description="素材状态：处理完成/待人工复审/处理失败等")
    raw_image_count: int = Field(..., description="原始图片数量")
    kept_image_count: int = Field(..., description="保留图片数量")
    removed_image_count: int = Field(..., description="剔除图片数量")
    main_image_url: str = Field(..., description="主图链接")
    gallery_image_urls: List[str] = Field(..., description="画廊图链接列表")
    detail_image_urls: List[str] = Field(..., description="详情图链接列表")
    collection_image_url: str = Field(..., description="集合页图链接")
    home_image_url: str = Field(..., description="首页图链接")
    mobile_image_url: str = Field(..., description="移动端图链接")
    quality_score: float = Field(..., description="图片质量评分（0-100）")
    fidelity_score: float = Field(default=0.0, description="主体保真评分（0-100）")
    style_score: float = Field(default=0.0, description="风格一致性评分（0-100）")
    needs_review: bool = Field(..., description="是否建议人工复审")
    review_reasons: List[str] = Field(..., description="复审原因")
    spec_gen_method: str = Field(default="", description="规格图生成方式")
    feishu_record_id: str = Field(..., description="飞书记录 ID")
    feishu_table_url: str = Field(..., description="飞书数据表链接")
    feishu_status: str = Field(..., description="飞书回填状态")
    extract_notes: str = Field(..., description="页面图片提取过程说明")
    result_record: Dict[str, Any] = Field(..., description="结构化处理结果记录")


# ============================================================
# 节点 1：小红书图片提取
# ============================================================
class ExtractImagesInput(BaseModel):
    """图片提取节点的输入"""
    note_pages: List[NotePage] = Field(default=[], description="小红书页面列表（HTML 源码）")
    note_html: str = Field(default="", description="单个小红书页面的 HTML 源码（便捷输入）")

    @field_validator("note_pages", mode="before")
    @classmethod
    def _v_coerce_note_pages(cls, v: Any) -> Any:
        return _coerce_note_pages(v)


class ExtractImagesOutput(BaseModel):
    """图片提取节点的输出"""
    extracted_images: List[File] = Field(default=[], description="提取到的图片列表")
    extract_notes: str = Field(default="", description="提取过程说明与失败记录")


# ============================================================
# 节点 2：图片合并去重
# ============================================================
class MergeImagesInput(BaseModel):
    """合并去重节点的输入"""
    uploaded_images: List[File] = Field(default=[], description="手动上传的补充图片")
    extracted_images: List[File] = Field(default=[], description="链接提取的图片")


class MergeImagesOutput(BaseModel):
    """合并去重节点的输出"""
    all_images: List[File] = Field(default=[], description="合并去重后的候选图片")
    raw_image_count: int = Field(default=0, description="原始图片数量")


class HasImagesInput(BaseModel):
    """候选图片检查条件节点的输入"""
    raw_image_count: int = Field(default=0, description="原始图片数量")


# ============================================================
# 节点 3：图片分析循环（主图包装节点，调用分析子图）
# ============================================================
class AnalysisLoopInput(BaseModel):
    """图片分析循环节点的输入"""
    all_images: List[File] = Field(default=[], description="待分析的候选图片")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")


class AnalysisLoopOutput(BaseModel):
    """图片分析循环节点的输出"""
    analysis_results: List[Dict[str, Any]] = Field(default=[], description="每张图片的分析结果")


# ============================================================
# 节点 4：素材再利用分层
# ============================================================
class MaterialReuseClassifyInput(BaseModel):
    """素材再利用分层节点的输入"""
    analysis_results: List[Dict[str, Any]] = Field(default=[], description="每张图片的分析结果")


class MaterialReuseClassifyOutput(BaseModel):
    """素材再利用分层节点的输出"""
    analysis_results: List[Dict[str, Any]] = Field(default=[], description="标准化并补充再利用字段后的分析结果")
    repairable_image_count: int = Field(default=0, description="可修复图片数量")
    reference_image_count: int = Field(default=0, description="仅参考图片数量")


# ============================================================
# 节点 5：图片分层筛选
# ============================================================
class SelectImagesInput(BaseModel):
    """图片筛选节点的输入"""
    analysis_results: List[Dict[str, Any]] = Field(default=[], description="每张图片的分析结果")


class SelectImagesOutput(BaseModel):
    """图片筛选节点的输出"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="保留的图片（含用途标签 main/detail/scene/banner）")
    kept_image_count: int = Field(default=0, description="保留图片数量")
    removed_image_count: int = Field(default=0, description="剔除图片数量")
    selection_notes: str = Field(default="", description="筛选过程说明")
    best_raw_score: float = Field(default=0.0, description="原图最高评分")
    main_candidate_score: float = Field(default=0.0, description="主图候选最高评分")
    detail_candidate_score: float = Field(default=0.0, description="详情图候选最高评分")


class KeptCheckInput(BaseModel):
    """合格图片检查条件节点的输入"""
    kept_image_count: int = Field(default=0, description="保留图片数量")


# ============================================================
# 节点 6：风格分配
# ============================================================
class StyleAssignmentInput(BaseModel):
    """风格分配节点的输入"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="筛选保留图片")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")


class StyleAssignmentOutput(BaseModel):
    """风格分配节点的输出"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="已分配固定风格的图片")
    output_style_summary: str = Field(default="", description="风格分配摘要")


# ============================================================
# 节点 7：Shopify 主题风格模板读取
# ============================================================
class ThemeStyleProfileInput(BaseModel):
    """风格模板节点的输入（无实际输入，输出固定模板）"""
    product_name: str = Field(default="", description="商品名称（仅用于日志记录）")


class ThemeStyleProfileOutput(BaseModel):
    """风格模板节点的输出"""
    style_profile: Dict[str, Any] = Field(default={}, description="Shopify 主题风格模板 JSON")


# ============================================================
# 节点 8：修图循环（主图包装节点，调用修图子图）
# ============================================================
class EditLoopInput(BaseModel):
    """修图循环节点的输入"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="待修图的图片（含用途标签）")
    product_name: str = Field(default="", description="商品名称")
    style_profile: Dict[str, Any] = Field(default={}, description="Shopify 主题风格模板")


class EditLoopOutput(BaseModel):
    """修图循环节点的输出"""
    edited_images: List[Dict[str, Any]] = Field(default=[], description="修图后的图片（含失败回退信息）")


# ============================================================
# 节点 9：主体保真质检（Agent）
# ============================================================
class ProductFidelityReviewInput(BaseModel):
    """主体保真质检节点的输入"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="原始保留图片（含 url）")
    edited_images: List[Dict[str, Any]] = Field(default=[], description="修图后图片（含 url）")
    product_name: str = Field(default="", description="商品名称")
    style_profile: Dict[str, Any] = Field(default={}, description="风格模板")
    has_retried: bool = Field(default=False, description="是否已返工过")


class ProductFidelityReviewOutput(BaseModel):
    """主体保真质检节点的输出"""
    edited_images: List[Dict[str, Any]] = Field(default=[], description="通过保真质检后保留的修图图片")
    fidelity_results: List[Dict[str, Any]] = Field(default=[], description="每张图片的保真质检结果")
    fidelity_score: float = Field(default=0.0, description="主体保真评分（0-100，取最低值）")
    has_retried: bool = Field(default=False, description="是否已返工过")
    retry_count: int = Field(default=0, description="返工次数")
    retry_reasons: List[str] = Field(default=[], description="返工原因列表")


class FidelityCheckInput(BaseModel):
    """保真质检条件节点的输入"""
    fidelity_score: float = Field(default=0.0, description="主体保真评分")
    has_retried: bool = Field(default=False, description="是否已返工过")


# ============================================================
# 节点 10：Shopify 五规格图生成（纯 PIL，禁止二次图生图）
# ============================================================
class GenerateSpecsInput(BaseModel):
    """规格图生成节点的输入"""
    edited_images: List[Dict[str, Any]] = Field(default=[], description="修图后的图片")
    kept_images: List[Dict[str, Any]] = Field(default=[], description="原始保留图片（用于来源追踪）")
    sku: str = Field(default="", description="商品编号 SKU")
    product_name: str = Field(default="", description="商品名称")


class GenerateSpecsOutput(BaseModel):
    """规格图生成节点的输出"""
    spec_files: List[Dict[str, Any]] = Field(default=[], description="规格图本地文件（spec/name/path/source）")
    spec_gen_method: str = Field(default="", description="规格图生成方式说明")
    main_source: str = Field(default="", description="主图来源")
    banner_source: str = Field(default="", description="Banner 来源")


# ============================================================
# 节点 11：风格一致性质检（Agent）
# ============================================================
class StyleConsistencyReviewInput(BaseModel):
    """风格一致性质检节点的输入"""
    main_image_url: str = Field(default="", description="主图链接")
    detail_image_urls: List[str] = Field(default=[], description="详情图链接列表")
    collection_image_url: str = Field(default="", description="集合页图链接")
    home_image_url: str = Field(default="", description="首页图链接")
    mobile_image_url: str = Field(default="", description="移动端图链接")
    style_profile: Dict[str, Any] = Field(default={}, description="风格模板")
    product_name: str = Field(default="", description="商品名称")


class StyleConsistencyReviewOutput(BaseModel):
    """风格一致性质检节点的输出"""
    style_review_results: Dict[str, Any] = Field(default={}, description="风格一致性质检详细结果")
    style_score: float = Field(default=0.0, description="风格一致性评分（0-100）")


# ============================================================
# 节点 12：命名上传（对象存储）
# ============================================================
class FinalizeUploadInput(BaseModel):
    """命名上传节点的输入"""
    sku: str = Field(default="", description="商品编号 SKU")
    spec_files: List[Dict[str, Any]] = Field(default=[], description="规格图本地文件")
    extract_notes: str = Field(default="", description="提取过程说明")
    selection_notes: str = Field(default="", description="筛选过程说明")
    spec_gen_method: str = Field(default="", description="规格图生成方式")
    main_source: str = Field(default="", description="主图来源")
    banner_source: str = Field(default="", description="Banner 来源")


class FinalizeUploadOutput(BaseModel):
    """命名上传节点的输出"""
    main_image_url: str = Field(default="", description="主图链接")
    gallery_image_urls: List[str] = Field(default=[], description="画廊图链接列表")
    detail_image_urls: List[str] = Field(default=[], description="详情图链接列表")
    collection_image_url: str = Field(default="", description="集合页封面图链接")
    home_image_url: str = Field(default="", description="首页推荐图链接")
    mobile_image_url: str = Field(default="", description="移动端展示图链接")
    all_output_urls: List[str] = Field(default=[], description="全部输出图片链接")
    process_warnings: List[str] = Field(default=[], description="处理过程告警")
    process_status: str = Field(default="", description="素材状态")


# ============================================================
# 节点 13：质量终审（Agent）
# ============================================================
class QualityReviewInput(BaseModel):
    """质量终审节点的输入"""
    main_image_url: str = Field(default="", description="主图链接")
    detail_image_urls: List[str] = Field(default=[], description="详情图链接列表")
    home_image_url: str = Field(default="", description="首页推荐图链接")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")
    process_warnings: List[str] = Field(default=[], description="处理过程告警")
    quality_score: float = Field(default=0.0, description="原图质量评分")
    fidelity_score: float = Field(default=0.0, description="主体保真评分")
    style_score: float = Field(default=0.0, description="风格一致性评分")


class QualityReviewOutput(BaseModel):
    """质量终审节点的输出"""
    quality_score: float = Field(default=0.0, description="最终图片质量评分（0-100）")
    needs_review: bool = Field(default=True, description="是否建议人工复审")
    review_reasons: List[str] = Field(default=[], description="复审原因列表")
    process_status: str = Field(default="", description="最终素材状态")


# ============================================================
# 节点 14：飞书回填
# ============================================================
class FeishuBackfillInput(BaseModel):
    """飞书回填节点的输入"""
    sku: str = Field(default="", description="商品编号 SKU")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")
    note_pages: List[NotePage] = Field(default=[], description="小红书页面列表（用于溯源记录原始链接）")
    raw_image_count: int = Field(default=0, description="原始图片数量")

    @field_validator("note_pages", mode="before")
    @classmethod
    def _v_coerce_note_pages(cls, v: Any) -> Any:
        return _coerce_note_pages(v)
    kept_image_count: int = Field(default=0, description="保留图片数量")
    removed_image_count: int = Field(default=0, description="剔除图片数量")
    main_image_url: str = Field(default="", description="主图链接")
    gallery_image_urls: List[str] = Field(default=[], description="画廊图链接列表")
    detail_image_urls: List[str] = Field(default=[], description="详情图链接列表")
    collection_image_url: str = Field(default="", description="集合页封面图链接")
    home_image_url: str = Field(default="", description="首页推荐图链接")
    mobile_image_url: str = Field(default="", description="移动端展示图链接")
    all_output_urls: List[str] = Field(default=[], description="全部输出图片链接")
    quality_score: float = Field(default=0.0, description="图片质量评分")
    fidelity_score: float = Field(default=0.0, description="主体保真评分")
    style_score: float = Field(default=0.0, description="风格一致性评分")
    best_raw_score: float = Field(default=0.0, description="原图最高评分")
    main_candidate_score: float = Field(default=0.0, description="主图候选评分")
    detail_candidate_score: float = Field(default=0.0, description="详情图候选评分")
    repairable_image_count: int = Field(default=0, description="可修复图片数量")
    reference_image_count: int = Field(default=0, description="仅参考图片数量")
    output_style_summary: str = Field(default="", description="最终分配风格摘要")
    needs_review: bool = Field(default=True, description="是否建议人工复审")
    review_reasons: List[str] = Field(default=[], description="复审原因列表")
    process_status: str = Field(default="", description="素材状态")
    style_profile: Dict[str, Any] = Field(default={}, description="风格模板")
    has_retried: bool = Field(default=False, description="是否返工过")
    retry_count: int = Field(default=0, description="返工次数")
    retry_reasons: List[str] = Field(default=[], description="返工原因")
    spec_gen_method: str = Field(default="", description="规格图生成方式")
    main_source: str = Field(default="", description="主图来源")
    banner_source: str = Field(default="", description="Banner 来源")
    process_warnings: List[str] = Field(default=[], description="处理过程告警")
    feishu_app_token: Optional[str] = Field(default=None, description="飞书多维表格 app_token（可选）")
    feishu_table_id: Optional[str] = Field(default=None, description="飞书数据表 table_id（可选）")


class FeishuBackfillOutput(BaseModel):
    """飞书回填节点的输出"""
    feishu_record_id: str = Field(default="", description="飞书记录 ID")
    feishu_table_url: str = Field(default="", description="飞书数据表链接")
    feishu_status: str = Field(default="", description="飞书回填状态")
    process_status: str = Field(default="", description="最终素材状态")
    result_record: Dict[str, Any] = Field(default={}, description="结构化处理结果记录")


# ============================================================
# 循环子图：图片分析
# ============================================================
class AnalysisLoopState(BaseModel):
    """图片分析子图状态"""
    images: List[File] = Field(default=[], description="待分析图片列表")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")
    index: int = Field(default=0, description="当前处理下标")
    results: List[Dict[str, Any]] = Field(default=[], description="已完成的分析结果")


class AnalyzeOneInput(BaseModel):
    """单图分析节点的输入"""
    images: List[File] = Field(default=[], description="待分析图片列表")
    product_name: str = Field(default="", description="商品名称")
    category: str = Field(default="", description="商品分类")
    index: int = Field(default=0, description="当前处理下标")
    results: List[Dict[str, Any]] = Field(default=[], description="已完成的分析结果")


class AnalyzeOneOutput(BaseModel):
    """单图分析节点的输出"""
    results: List[Dict[str, Any]] = Field(default=[], description="追加后的分析结果")
    index: int = Field(default=0, description="下一张待处理下标")


class AnalysisMoreInput(BaseModel):
    """分析循环条件节点的输入"""
    images: List[File] = Field(default=[], description="待分析图片列表")
    index: int = Field(default=0, description="当前处理下标")


# ============================================================
# 循环子图：修图
# ============================================================
class EditLoopState(BaseModel):
    """修图子图状态"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="待修图图片列表")
    product_name: str = Field(default="", description="商品名称")
    style_profile: Dict[str, Any] = Field(default={}, description="Shopify 主题风格模板")
    index: int = Field(default=0, description="当前处理下标")
    results: List[Dict[str, Any]] = Field(default=[], description="已完成的修图结果")


class EditOneInput(BaseModel):
    """单图修图节点的输入"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="待修图图片列表")
    product_name: str = Field(default="", description="商品名称")
    style_profile: Dict[str, Any] = Field(default={}, description="Shopify 主题风格模板")
    index: int = Field(default=0, description="当前处理下标")
    results: List[Dict[str, Any]] = Field(default=[], description="已完成的修图结果")


class EditOneOutput(BaseModel):
    """单图修图节点的输出"""
    results: List[Dict[str, Any]] = Field(default=[], description="追加后的修图结果")
    index: int = Field(default=0, description="下一张待处理下标")


class EditMoreInput(BaseModel):
    """修图循环条件节点的输入"""
    kept_images: List[Dict[str, Any]] = Field(default=[], description="待修图图片列表")
    index: int = Field(default=0, description="当前处理下标")
