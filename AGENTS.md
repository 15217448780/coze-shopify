## 项目概述
- **名称**: 小红书素材 → Shopify 商品图片自动化处理工作流
- **功能**: 解析小红书页面HTML/手动上传图片 → 提取商品图 → 分层筛选 → 分用途分支修图 → Shopify五规格图生成(PIL裁切无二次AI创作) → 上传对象存储 → 飞书多维表格回填（人工在飞书端筛选图片质量）

### 节点清单
| 节点名 | 文件位置 | 类型 | 功能描述 | 分支逻辑 | 配置文件 |
|-------|---------|------|---------|---------|---------|
| extract_images | `nodes/extract_images_node.py` | task | 解析小红书页面HTML提取商品图片URL，过滤噪音图 | - | - |
| merge_images | `nodes/merge_images_node.py` | task | 合并HTML提取图+手动上传图，URL去重，候选上限10 | - | - |
| has_candidate_images | `graph.py` | condition | 判断是否有候选图片 | "有候选图片"→analysis_loop, "无候选图片"→finalize_upload | - |
| analysis_loop | `nodes/analysis_loop_node.py` | looparray | 循环调用多模态大模型分析每张候选图 | - | `config/image_analysis_llm_cfg.json` |
| material_reuse_classify | `nodes/material_reuse_classify_node.py` | task | 素材再利用分层（可修复/仅参考/废弃） | - | - |
| select_images | `nodes/select_images_node.py` | task | 分层筛选（主图≥78/详情≥70/banner≥72/废弃<40），保留6-10张，用途分类 | - | - |
| has_kept_images | `graph.py` | condition | 判断是否有合格图片 | "有合格图片"→style_assignment, "无合格图片"→finalize_upload | - |
| style_assignment | `nodes/style_assignment_node.py` | task | 按用途分配固定风格：main→studio_clean, detail→detail_editorial, scene→pet_lifestyle, banner→banner_whitespace | - | - |
| theme_style_profile | `nodes/theme_style_profile_node.py` | task | 输出固定Shopify风格模板JSON（clean_warm_modern_shopify） | - | - |
| edit_main_loop | `nodes/edit_branch_nodes.py` | 图像生成 | 主图修图分支：过滤 studio_clean 图片，i2i 去水印/背景替换/居中构图 | - | - |
| edit_detail_loop | `nodes/edit_branch_nodes.py` | 图像生成 | 详情图修图分支：过滤 detail_editorial 图片，i2i 增强材质纹理/细节特写 | - | - |
| edit_lifestyle_loop | `nodes/edit_branch_nodes.py` | 图像生成 | 场景图修图分支：过滤 pet_lifestyle/soft_lifestyle 图片，i2i 保留真实使用场景 | - | - |
| edit_banner_loop | `nodes/edit_branch_nodes.py` | 图像生成 | Banner修图分支：过滤 banner_whitespace 图片，i2i 三分构图/留白扩展 | - | - |
| merge_edit_results | `nodes/edit_branch_nodes.py` | task | 合并 4 个修图分支结果为统一 edited_images 列表 | - | - |
| generate_specs | `nodes/generate_specs_node.py` | task | Shopify五规格图生成（纯PIL裁切/扩图/留白/尺寸统一，禁止二次AI创作） | - | - |
| finalize_upload | `nodes/finalize_upload_node.py` | task | 上传规格图到对象存储，生成签名URL，汇总process_warnings | - | - |
| feishu_backfill | `nodes/feishu_backfill_node.py` | task | 飞书多维表格回填（人工在飞书端筛选图片质量） | - | - |

**类型说明**: task(task节点) / 图像生成(图像生成技能节点) / condition(条件分支) / looparray(列表循环) / loopcond(条件循环)

## 子图清单
| 子图名 | 文件位置 | 功能描述 | 被调用节点 |
|-------|---------|------|---------|-----------|
| analysis_loop_graph | `graphs/loop_graph.py` | 遍历候选图列表逐张多模态分析 | analysis_loop |
| edit_loop_graph | `graphs/loop_graph.py` | 遍历保留图列表逐张分用途修图（i2i + 风格模板） | edit_main_loop / edit_detail_loop / edit_lifestyle_loop / edit_banner_loop |

## 技能使用
- 节点`analysis_loop`使用大语言模型技能（多模态分析 doubao-seed-2.0-lite）
- 节点`edit_main_loop`使用图片生成技能（i2i修图 doubao-seedream-5-0-260128，studio_clean 风格 Prompt）
- 节点`edit_detail_loop`使用图片生成技能（i2i修图 doubao-seedream-5-0-260128，detail_editorial 风格 Prompt）
- 节点`edit_lifestyle_loop`使用图片生成技能（i2i修图 doubao-seedream-5-0-260128，pet_lifestyle 风格 Prompt）
- 节点`edit_banner_loop`使用图片生成技能（i2i修图 doubao-seedream-5-0-260128，banner_whitespace 风格 Prompt）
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
