# C4/C8 独立划分 V2：完整实验结果

本报告对应新协议 independent_resolution_v2，不能与旧版 2047 个联合记录组实验混用。旧代码和结果保持不变。

## 数据与完整性

- C4 原生精确去重后完整纳入 2649 条；C8 完整纳入 2390 条。无跨文件行号/IDE 连接，无联合组代表选择。
- 三个类别任务、三个 seed，共九个 task–seed；每个 200 个评估 episode，保留 1/5/10/20-shot 和 4+1+1 注册。
- 18 个 CE-M1、18 个 EP-M1 重新训练；PCA64、PCA128 各重新拟合 18 次。
- 公共物理网格保持 1868 点；新预处理数组与历史对应缓存逐元素一致。
- 完整指标分布在九个 metrics.csv 中，位置与行数见 metric_files.csv；全部配置、哈希与代码快照已保存。

## A–F 主结果：Accuracy / Macro-F1（%）

仅取最终六类阶段。先在每个 task–seed 内平均 200 次重复和 5/10-shot，再对九个单元等权平均；不把重复 query 当成独立实物。

| method | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| raw_1nn | 93.93 / 93.78 | 95.94 / 95.86 | 83.65 / 83.33 | 79.84 / 79.34 | 95.94 / 95.86 | 93.93 / 93.78 |
| raw_svm | 93.72 / 93.54 | 96.50 / 96.43 | 88.84 / 88.55 | 78.55 / 76.72 | 96.50 / 96.43 | 93.72 / 93.54 |
| PCA64_shrinkage | 96.93 / 96.87 | 98.29 / 98.27 | 89.89 / 89.58 | 85.21 / 84.69 | 97.42 / 97.39 | 96.51 / 96.42 |
| PCA128_shrinkage | 97.25 / 97.19 | 98.08 / 98.04 | 90.61 / 90.38 | 86.39 / 86.04 | 97.46 / 97.42 | 96.79 / 96.71 |
| CE_1nn | 93.07 / 92.83 | 95.42 / 95.29 | 81.40 / 80.94 | 77.27 / 76.55 | 94.31 / 94.18 | 90.88 / 90.59 |
| CE_euclidean | 77.75 / 76.54 | 80.54 / 79.16 | 78.24 / 76.94 | 66.36 / 63.57 | 78.00 / 76.32 | 73.26 / 71.35 |
| CE_full | 90.82 / 90.15 | 92.91 / 92.56 | 82.10 / 81.97 | 79.87 / 79.20 | 92.41 / 92.07 | 90.36 / 89.64 |
| CE_shrinkage | 95.84 / 95.82 | 96.95 / 96.93 | 78.38 / 77.68 | 73.54 / 70.66 | 96.11 / 96.08 | 94.02 / 93.91 |
| EP_euclidean | 87.65 / 85.83 | 88.04 / 87.03 | 75.77 / 74.36 | 66.37 / 65.34 | 83.01 / 81.90 | 73.95 / 72.02 |
| EP_full | 92.18 / 91.59 | 92.32 / 91.97 | 82.28 / 82.07 | 79.36 / 78.84 | 91.94 / 91.62 | 90.34 / 89.62 |
| EP_shrinkage | 95.98 / 95.91 | 97.41 / 97.36 | 81.10 / 80.64 | 77.07 / 75.51 | 95.83 / 95.78 | 95.59 / 95.46 |

A/B 为各自分辨率内部评估；C/D 保留源分辨率基类参考、使用目标分辨率新类支持与查询；E/F 额外使用目标分辨率有标签基类参考。

## 同一新协议下的固定条件比较

以下总体 Accuracy 差值单位为百分点。EP−CE 是固定距离头下两种完整训练程序的比较，包含抽样和验证目标差异，不是纯粹的损失函数因果效应。

| setting | comparison | mean_pp | min_pp | max_pp | positive_units | units |
| --- | --- | --- | --- | --- | --- | --- |
| A | EP_euclidean minus CE_euclidean | 9.903 | 3.047 | 15.183 | 9 | 9 |
| A | EP_full minus CE_full | 1.365 | -1.014 | 2.350 | 8 | 9 |
| A | EP_shrinkage minus CE_shrinkage | 0.136 | -1.167 | 1.639 | 5 | 9 |
| A | EP_shrinkage minus EP_full | 3.793 | 0.653 | 6.314 | 9 | 9 |
| A | PCA128_shrinkage minus PCA64_shrinkage | 0.313 | -0.436 | 0.958 | 7 | 9 |
| B | EP_euclidean minus CE_euclidean | 7.496 | 0.222 | 15.519 | 9 | 9 |
| B | EP_full minus CE_full | -0.592 | -6.203 | 2.497 | 6 | 9 |
| B | EP_shrinkage minus CE_shrinkage | 0.458 | -0.697 | 2.539 | 6 | 9 |
| B | EP_shrinkage minus EP_full | 5.085 | 2.503 | 9.767 | 9 | 9 |
| B | PCA128_shrinkage minus PCA64_shrinkage | -0.217 | -0.819 | 0.111 | 5 | 9 |
| C | EP_euclidean minus CE_euclidean | -2.464 | -9.664 | 5.261 | 4 | 9 |
| C | EP_full minus CE_full | 0.184 | -5.769 | 8.261 | 5 | 9 |
| C | EP_shrinkage minus CE_shrinkage | 2.722 | -3.356 | 7.461 | 6 | 9 |
| C | EP_shrinkage minus EP_full | -1.181 | -5.258 | 2.769 | 3 | 9 |
| C | PCA128_shrinkage minus PCA64_shrinkage | 0.713 | -0.186 | 2.203 | 8 | 9 |
| D | EP_euclidean minus CE_euclidean | 0.015 | -12.253 | 15.697 | 4 | 9 |
| D | EP_full minus CE_full | -0.506 | -11.950 | 7.411 | 4 | 9 |
| D | EP_shrinkage minus CE_shrinkage | 3.531 | -5.736 | 9.025 | 7 | 9 |
| D | EP_shrinkage minus EP_full | -2.294 | -8.675 | 0.547 | 2 | 9 |
| D | PCA128_shrinkage minus PCA64_shrinkage | 1.185 | 0.767 | 1.856 | 9 | 9 |
| E | EP_euclidean minus CE_euclidean | 5.016 | -0.614 | 12.511 | 8 | 9 |
| E | EP_full minus CE_full | -0.468 | -3.792 | 1.592 | 4 | 9 |
| E | EP_shrinkage minus CE_shrinkage | -0.273 | -1.733 | 1.189 | 4 | 9 |
| E | EP_shrinkage minus EP_full | 3.893 | 1.833 | 8.933 | 9 | 9 |
| E | PCA128_shrinkage minus PCA64_shrinkage | 0.033 | -0.739 | 0.311 | 6 | 9 |
| F | EP_euclidean minus CE_euclidean | 0.693 | -7.433 | 6.903 | 7 | 9 |
| F | EP_full minus CE_full | -0.021 | -2.583 | 2.511 | 4 | 9 |
| F | EP_shrinkage minus CE_shrinkage | 1.569 | -0.342 | 2.800 | 8 | 9 |
| F | EP_shrinkage minus EP_full | 5.246 | 2.028 | 8.178 | 9 | 9 |
| F | PCA128_shrinkage minus PCA64_shrinkage | 0.281 | -0.581 | 0.900 | 6 | 9 |

## 实际训练预算

保留 60 个完整 epoch、batch64、Adam .001。每个源子集内 EP 与 CE 更新次数相同；C4/C8 因训练集大小不同，更新次数可能不同。下表数量在三个 seed 间相同。

| task | source | objective | training_records | validation_records | optimizer_updates |
| --- | --- | --- | --- | --- | --- |
| holdout_hdpe_ldpe | c4 | CE | 1078 | 246 | 1020 |
| holdout_hdpe_ldpe | c4 | EP | 1078 | 246 | 1020 |
| holdout_hdpe_ldpe | c8 | CE | 1040 | 237 | 1020 |
| holdout_hdpe_ldpe | c8 | EP | 1040 | 237 | 1020 |
| holdout_pet_pvc | c4 | CE | 1144 | 260 | 1080 |
| holdout_pet_pvc | c4 | EP | 1144 | 260 | 1080 |
| holdout_pet_pvc | c8 | CE | 1042 | 236 | 1020 |
| holdout_pet_pvc | c8 | EP | 1042 | 236 | 1020 |
| holdout_pp_ps | c4 | CE | 1234 | 282 | 1200 |
| holdout_pp_ps | c4 | EP | 1234 | 282 | 1200 |
| holdout_pp_ps | c8 | CE | 1038 | 237 | 1020 |
| holdout_pp_ps | c8 | EP | 1038 | 237 | 1020 |

## 新旧协议比较和限制

new_vs_old_protocol_comparison.csv 明确标记新旧总体、基类、新类和错误率差值。它反映数据总体、分区、支持/查询抽样、训练样本量和重新拟合的共同变化，不能仅归因于取消联合分组。
feature_geometry.csv 只统计源基类训练特征。同样的 .001 ridge 在不同表征中不一定意味着同样的相对正则强度；没有据此重新缩放或调参。
C4/C8 仍来自同一数据资源。分别划分不证明实物独立性，也不能排除未知跨分辨率实物重叠或增强谱系。跨分辨率结果属于该资源内的探索性迁移评估。
固定流程在原生采样点上先进行 airPLS，再插值；相同数值参数不保证相同物理平滑尺度。因此结果包含原生采样和固定预处理条件的共同影响。
E/F 消耗额外目标域基类标签；不能与 C/D 当作相同信息预算。
costs.csv 只记录局部类别注册及缓存查询推理，不含预处理/编码及 SVM 重拟合计时；并行壁钟耗时不是与历史串行实验的受控速度比较。

## 审计入口

[独立审计](independent_audit.json) · [运行配置](experiment_manifest.json) · [数据审计](data_audit.json) · [各分区数量](partition_counts.csv) · [混淆矩阵图](figures/)
