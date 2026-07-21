## 项目概述
- **名称**: 小红书素材 → Shopify 商品图片自动化处理工作流
- **功能**: 解析小红书页面HTML/手动上传图片 → 提取商品图 → 分层筛选 → 分用途修图(保真) → 主体保真质检 → Shopify五规格图生成(PIL裁切无二次AI创作) → 风格一致性质检 → 上传对象存储 → 飞书多维表格回填

### 节点清单
| 节点名 | 文件位置 | 类型 | 功能描述 | 分支逻辑 | 配置文件 |
|-------|---------|------|---------|---------|---------|
| extract_images | `nodes/extract_images_node.py` | task | 解析小红书页面HTML提取商品图片URL，过滤噪音图 | - | - |
| merge_images | `nodes/merge_images_node.py` | task | 合并HTML提取图+手动上传图，URL去重，候选上限10 | - | - |
| has_candidate_images | `graph.py` | condition | 判断是否有候选图片 | "有候选图片"→analysis_loop, "无候选图片"→finalize_upload | - |
| analysis_loop | `nodes/analysis_loop_node.py` | looparray | 循环调用多模态大模型分析每张候选图 | - | `config/image_analysis_llm_cfg.json` |
| select_images | `nodes/select_images_node.py` | task | 分层筛选（主图≥80/详情≥70/banner≥72/废弃<70），保留6-8张，用途分类 | - | - |
| has_kept_images | `graph.py` | condition | 判断是否有合格图片 | "有合格图片"→theme_style_profile, "无合格图片"→finalize_upload | - |
| theme_style_profile | `nodes/theme_style_profile_node.py` | task | 输出固定Shopify风格模板JSON（clean_warm_modern_shopify） | - | - |
| edit_loop | `nodes/edit_loop_node.py` | looparray | 分用途修图（主图/详情/场景/banner四套结构化prompt），Gemini风格提示词工程约束Doubao输出 | - | - |
| product_fidelity_review | `nodes/product_fidelity_review_node.py` | agent | 修图后主体保真质检（多模态对比原图与修图后图），<80返工一次 | - | `config/fidelity_review_llm_cfg.json` |
| fidelity_check | `graph.py` | condition | 判断保真是否通过 | "保真通过"→generate_specs, "保真失败"→finalize_upload | - |
| generate_specs | `nodes/generate_specs_node.py` | task | Shopify五规格图生成（纯PIL裁切/扩图/留白/尺寸统一，禁止二次AI创作） | - | - |
| finalize_upload | `nodes/finalize_upload_node.py` | task | 上传规格图到对象存储，生成签名URL，汇总process_warnings | - | - |
| style_consistency_review | `nodes/style_consistency_review_node.py` | agent | 规格图风格一致性质检（背景/光线/色温/AI塑料感等） | - | `config/style_consistency_review_llm_cfg.json` |
| quality_review | `nodes/quality_review_node.py` | agent | 终审（quality+fidelity+style三维度），<80标记人工复审 | - | `config/quality_review_llm_cfg.json` |
| feishu_backfill | `nodes/feishu_backfill_node.py` | task | 飞书多维表格回填（39字段） | - | - |

**类型说明**: task(task节点) / agent(大模型) / condition(条件分支) / looparray(列表循环) / loopcond(条件循环)

## 子图清单
| 子图名 | 文件位置 | 功能描述 | 被调用节点 |
|-------|---------|------|---------|-----------|
| analysis_loop_graph | `graphs/loop_graph.py` | 遍历候选图列表逐张多模态分析 | analysis_loop |
| edit_loop_graph | `graphs/loop_graph.py` | 遍历保留图列表逐张分用途修图（i2i + 风格模板） | edit_loop |

## 技能使用
- 节点`analysis_loop`使用大语言模型技能（多模态分析 doubao-seed-2.0-lite）
- 节点`edit_loop`使用图片生成技能（i2i修图 doubao-seedream-5-0-260128，通过 Gemini 风格结构化 Prompt 约束输出质量）
- 节点`product_fidelity_review`使用大语言模型技能（多模态保真质检 doubao-seed-2.0-pro）
- 节点`style_consistency_review`使用大语言模型技能（多模态风格质检 doubao-seed-2.0-pro）
- 节点`quality_review`使用大语言模型技能（多模态终审 doubao-seed-2.0-pro）
- 节点`finalize_upload`使用对象存储技能（S3上传 + 签名URL）
- 节点`feishu_backfill`使用飞书多维表格技能

## Prompt 工程策略
修图节点采用 Gemini 风格结构化 Prompt 约束 Doubao 生成，核心结构：
- **Role Anchor**：职业摄影师身份锚定，约束输出风格范围
- **Visual DNA**：统一视觉系统（色温/对比度/饱和度/光质/质感），确保多图风格一致
- **Editing Steps**：分步编辑指令，避免遗漏步骤
- **Output Spec**：明确输出图片属性规格
- **Negative Constraints**：显式禁止项（AI塑料感/幻觉/过度滤镜）
- **Self-check Checklist**：输出前自检，降低质量问题
