# FTIR V2 论文图件汇总

**先打开 `figure_catalog.html` 浏览全部图件。**

- `01_main_figures`：12 张正文候选图。
- `02_supplementary_figures`：6 张补充图，包含独立分区、架构、特征几何和真实训练预算。
- `03_confusion_matrices`：3 个任务 × 5/10-shot × 全部 11 种方法，共 66 页；每页包含 A–F 六幅 CM。
- 每张图均有 PNG（300 dpi）、PDF、SVG；CM 的 1/5/10/20-shot 精确计数和百分比另存 CSV。
- `04_source_tables`：统计图对应的 task–seed 均值、配对差值、光谱概览、实际计数、分区与混淆源表。
- `05_manuscript_notes`：英文图注、中文协议及稿件更新提示。
- `figure_manifest.json`、`validation.json`：数据/代码哈希及检查结果。

仅汇总新的独立划分 V2 结果，无模型训练、PCA 拟合或超参数选择。旧图包和 Word 原稿不修改。该资源内探索性迁移不代表实物或仪器独立性。CM 为 query 出现次数；每个任务每个真类 9000 次出现，不等于 9000 个独立实物。

复现：在项目根目录执行 `python -B build_ftir_manuscript_figures_v2.py --output "paper draft/FTIR_Manuscript_Figures_v2_independent"`。输出目录必须不存在；源实验产物需保留在本地。
