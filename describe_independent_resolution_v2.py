"""Post-run descriptive report only; never changes fitting, selection or evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from analyze_independent_resolution_v2 import markdown


def describe(out):
    out=Path(out);assert (out/'COMPLETE.json').exists()
    cfg=json.loads((out/'experiment_manifest.json').read_text(encoding='utf-8'));assert not cfg['smoke']
    preprocessing_checks={}
    for path in (out/'preprocessing_cache').glob('*.npz'):
        historical=out.parent/'research_cache'/path.name
        assert historical.exists()
        with np.load(path) as new,np.load(historical) as old:
            np.testing.assert_array_equal(new['x'],old['x'])
            preprocessing_checks[path.name]=dict(identical=True,shape=list(new['x'].shape),
                array_sha256=hashlib.sha256(new['x'].tobytes()).hexdigest())
    assert len(preprocessing_checks)==2
    (out/'preprocessing_invariance_audit.json').write_text(json.dumps(preprocessing_checks,indent=2),encoding='utf-8')
    main=pd.read_csv(out/'primary_summary.csv')
    acc=main.pivot(index='method',columns='setting',values='all_accuracy').reindex(cfg['methods'])
    f1=main.pivot(index='method',columns='setting',values='all_macro_f1').reindex(cfg['methods'])
    table=pd.DataFrame({'method':cfg['methods']})
    for case in 'ABCDEF':table[case]=[f'{100*acc.loc[m,case]:.2f} / {100*f1.loc[m,case]:.2f}' for m in cfg['methods']]
    geometry=[]
    for task in cfg['tasks']:
        for seed in cfg['seeds']:
            for s in ['c4','c8']:
                folder=out/task['name']/f'seed_{seed}'/s
                for view in ['CE','EP','PCA64','PCA128']:
                    path=folder/view/'frozen_views_v2.npz' if view in ['CE','EP'] else folder/(view+'_views.npz')
                    with np.load(path) as z:
                        cov=z['prior'];v=float(np.trace(cov)/len(cov));ix=z['fit_indices'];features=z['features_'+s][ix]
                        eigen=np.maximum(np.linalg.eigvalsh(cov),0);p=eigen/eigen.sum()
                        geometry.append(dict(task=task['name'],seed=seed,source=s,view=view,dimension=len(cov),
                            training_records=len(ix),mean_training_feature_norm=float(np.linalg.norm(features,axis=1).mean()),
                            mean_residual_variance=v,ridge=.001,ridge_over_mean_residual_variance=.001/v,
                            effective_rank=float(np.exp(-np.sum(p[p>0]*np.log(p[p>0]))))))
    pd.DataFrame(geometry).to_csv(out/'feature_geometry.csv',index=False)
    contrasts=pd.read_csv(out/'primary_method_comparisons.csv')
    training=pd.read_csv(out/'training_summary.csv')
    budgets=training.groupby(['task','source','objective'])[['training_records','validation_records','optimizer_updates']].first().reset_index()
    lines=['# C4/C8 独立划分 V2：完整实验结果','',
        '本报告对应新协议 independent_resolution_v2，不能与旧版 2047 个联合记录组实验混用。旧代码和结果保持不变。','',
        '## 数据与完整性','',
        '- C4 原生精确去重后完整纳入 2649 条；C8 完整纳入 2390 条。无跨文件行号/IDE 连接，无联合组代表选择。',
        '- 三个类别任务、三个 seed，共九个 task–seed；每个 200 个评估 episode，保留 1/5/10/20-shot 和 4+1+1 注册。',
        '- 18 个 CE-M1、18 个 EP-M1 重新训练；PCA64、PCA128 各重新拟合 18 次。',
        '- 公共物理网格保持 1868 点；新预处理数组与历史对应缓存逐元素一致。',
        '- 完整指标分布在九个 metrics.csv 中，位置与行数见 metric_files.csv；全部配置、哈希与代码快照已保存。','',
        '## A–F 主结果：Accuracy / Macro-F1（%）','',
        '仅取最终六类阶段。先在每个 task–seed 内平均 200 次重复和 5/10-shot，再对九个单元等权平均；不把重复 query 当成独立实物。','',
        markdown(table),'',
        'A/B 为各自分辨率内部评估；C/D 保留源分辨率基类参考、使用目标分辨率新类支持与查询；E/F 额外使用目标分辨率有标签基类参考。','',
        '## 同一新协议下的固定条件比较','',
        '以下总体 Accuracy 差值单位为百分点。EP−CE 是固定距离头下两种完整训练程序的比较，包含抽样和验证目标差异，不是纯粹的损失函数因果效应。','',
        markdown(contrasts),'',
        '## 实际训练预算','',
        '保留 60 个完整 epoch、batch64、Adam .001。每个源子集内 EP 与 CE 更新次数相同；C4/C8 因训练集大小不同，更新次数可能不同。下表数量在三个 seed 间相同。','',
        markdown(budgets),'',
        '## 新旧协议比较和限制','',
        'new_vs_old_protocol_comparison.csv 明确标记新旧总体、基类、新类和错误率差值。它反映数据总体、分区、支持/查询抽样、训练样本量和重新拟合的共同变化，不能仅归因于取消联合分组。',
        'feature_geometry.csv 只统计源基类训练特征。同样的 .001 ridge 在不同表征中不一定意味着同样的相对正则强度；没有据此重新缩放或调参。',
        'C4/C8 仍来自同一数据资源。分别划分不证明实物独立性，也不能排除未知跨分辨率实物重叠或增强谱系。跨分辨率结果属于该资源内的探索性迁移评估。',
        '固定流程在原生采样点上先进行 airPLS，再插值；相同数值参数不保证相同物理平滑尺度。因此结果包含原生采样和固定预处理条件的共同影响。',
        'E/F 消耗额外目标域基类标签；不能与 C/D 当作相同信息预算。',
        'costs.csv 只记录局部类别注册及缓存查询推理，不含预处理/编码及 SVM 重拟合计时；并行壁钟耗时不是与历史串行实验的受控速度比较。','',
        '## 审计入口','',
        '[独立审计](independent_audit.json) · [运行配置](experiment_manifest.json) · [数据审计](data_audit.json) · [各分区数量](partition_counts.csv) · [混淆矩阵图](figures/)','']
    (out/'RESULTS_CONCLUSIONS_zh.md').write_text('\n'.join(lines),encoding='utf-8')
    (out/'report_provenance.json').write_text(json.dumps(dict(report_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        role='post-run description only; no method changes or test-selected settings'),indent=2),encoding='utf-8')
    print(out/'RESULTS_CONCLUSIONS_zh.md')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/independent_resolution_v2'))
    with threadpool_limits(limits=1):describe(p.parse_args().output)
