# V2 单张混淆矩阵导出

六联图适合横向比较，单图适合正文重点展示和放大阅读。建议保留六联图用于补充材料，在正文选择有明确比较目的的单图，不按最好看的 seed 或准确率挑选。所有单图固定使用 0–100% 色标，行是真实类别，列是预测类别，星号表示该任务的两个新类。

在项目根目录运行以下 PowerShell 命令。程序只读取 V2 已保存的逐任务混淆计数，分别汇总三个 seed，不重新训练，不混合三个不同的新类任务，也不合并 5-shot 与 10-shot。

```powershell
$ftirPython = 'C:\Users\31734\anaconda3\envs\fewshotlearning\python.exe'

# 默认：3 个任务 × 11 种方法 × 2 个 shot × 6 种设置，共 396 张单图。
# 每张输出 300 dpi PNG、矢量 PDF 和计数/行百分比 CSV。
& $ftirPython -B export_single_confusion_matrices.py

# 只生成 HDPE/LDPE 任务下，EP shrinkage 的 10-shot A/C/E 三张。
& $ftirPython -B export_single_confusion_matrices.py --tasks holdout_hdpe_ldpe --methods EP_shrinkage --shots 10 --settings A C E --output 'paper draft/Single_CM_EP_10shot'

# 比较 C/D 下的三个距离头；同时标注百分比及计数，输出 SVG 和 PNG。
& $ftirPython -B export_single_confusion_matrices.py --tasks holdout_hdpe_ldpe --methods EP_euclidean EP_full EP_shrinkage --shots 10 --settings C D --annotation both --formats svg png --output 'paper draft/Single_CM_heads'

# 仅核对全部数据，不写文件。
& $ftirPython -B export_single_confusion_matrices.py --dry-run
```

默认输出目录为 `paper draft/FTIR_Single_Confusions_V2`，按任务、shot、方法分类。已有输出目录会报错，重新导出请通过 `--output` 指定新目录。其他任务名称：`holdout_pp_ps`、`holdout_pet_pvc`；可选 shot 为 1、5、10、20。

正文可先选择同一任务、同一 shot、同一方法下的 A/C/E，说明同分辨率、跨分辨率和额外目标基类参考的区别；如需论证距离头的效果，则保持任务、shot、设置固定，只切换方法。E/F 使用额外目标域基类标签，应在图注中说明。

图中的计数是重复查询出现次数，不是独立实物数量。图为某一任务/shot/设置的三个 seed 汇总，不能直接当作论文主表中跨任务、跨 5/10-shot 平均的混淆矩阵。完整导出设置记录在输出目录的 `export_manifest.json`。
