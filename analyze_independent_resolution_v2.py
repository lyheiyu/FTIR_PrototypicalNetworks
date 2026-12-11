"""Summarize V2 separately from V1; comparisons are descriptive protocol changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=['all_accuracy','all_macro_f1','base_accuracy','seen_novel_accuracy',
         'base_to_novel_error_rate','novel_to_base_error_rate']


def markdown(frame):
    def fmt(x):
        return '' if pd.isna(x) else f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x)
    return '\n'.join(['| '+' | '.join(map(str,frame.columns))+' |',
        '| '+' | '.join(['---']*len(frame.columns))+' |']+
        ['| '+' | '.join(fmt(x) for x in row)+' |' for row in frame.itertuples(index=False,name=None)])


def old_reference(root):
    frames=[]
    p=root/'protonet_bidirectional_final/task_seed_metrics.csv'
    if p.exists():
        df=pd.read_csv(p);df=df[(df.session==2)&df.shot.isin([5,10])]
        df=df.groupby(['task','seed','setting','method'])[METRICS].mean().reset_index()
        frames.append(df)
    p=root/'bidirectional_c4_c8_final/summary_metrics.csv'
    if p.exists():
        df=pd.read_csv(p)
        # Read the authoritative per-trial aggregates below if this file has a different schema.
    for p in (root/'bidirectional_c4_c8_final').glob('holdout_*/seed_*/metrics.csv'):
        chunks=[]
        for ch in pd.read_csv(p,chunksize=25000):
            ch=ch[(ch.session==2)&ch.shot.isin([5,10])]
            chunks.append(ch)
        df=pd.concat(chunks,ignore_index=True)
        if len(df):
            df=df.groupby(['task','seed','setting','method'])[METRICS].mean().reset_index()
            df['method']=df.method.replace({'M1_1nn':'CE_1nn','M1_full':'CE_full','M1_shrinkage':'CE_shrinkage'})
            frames.append(df)
    for p in (root/'pca128_shrinkage_bidirectional_v1').glob('holdout_*/seed_*/metrics.csv'):
        df=pd.read_csv(p);df=df[(df.session==2)&df.shot.isin([5,10])]
        df=df.groupby(['task','seed','setting','method'])[METRICS].mean().reset_index()
        df['method']='PCA128_shrinkage';frames.append(df)
    if not frames:return pd.DataFrame()
    df=pd.concat(frames,ignore_index=True).drop_duplicates(['task','seed','setting','method'],keep='first')
    return df.groupby(['setting','method'])[METRICS].mean().reset_index()


def summarize(out):
    out=Path(out);config=json.loads((out/'experiment_manifest.json').read_text(encoding='utf-8'))
    units=[];perclass=[];partitions=[];training=[];locations=[];cm_pool={}
    for task in config['tasks']:
        for seed in config['seeds']:
            folder=out/task['name']/f'seed_{seed}'
            df=pd.read_csv(folder/'metrics.csv')
            assert not df.duplicated(['setting','method','shot','repeat','session']).any()
            assert len(df)==len(config['methods'])*6*4*3*config['repeats']
            units.append(df.groupby(['task','seed','setting','shot','session','method'])[METRICS].mean().reset_index())
            locations.append(dict(task=task['name'],seed=seed,path=str((folder/'metrics.csv').relative_to(out)),rows=len(df)))
            perclass.append(pd.read_csv(folder/'per_class_metrics.csv'))
            training.append(pd.read_csv(folder/'training_summary.csv'))
            for source in ['c4','c8']:
                sp=pd.read_csv(folder/source/'sample_manifest.csv')
                cc=sp.groupby(['label','role']).size().reset_index(name='records')
                cc['task']=task['name'];cc['seed']=seed;cc['source']=source;partitions.append(cc)
            idx=json.loads((folder/'confusion_index.json').read_text())
            with np.load(folder/'confusions.npz') as zz:
                for token,m in idx.items():
                    if m['session']!=2:continue
                    key=(m['setting'],m['shot'],m['method'],tuple(m['classes']))
                    cm_pool[key]=cm_pool.get(key,np.zeros_like(zz[token]))+zz[token]
    units=pd.concat(units,ignore_index=True);units.to_csv(out/'task_seed_metrics.csv',index=False)
    pd.concat(partitions).to_csv(out/'partition_counts.csv',index=False)
    pd.concat(training).to_csv(out/'training_summary.csv',index=False)
    pd.concat(perclass).to_csv(out/'per_class_metrics.csv',index=False)
    pd.DataFrame(locations).to_csv(out/'metric_files.csv',index=False)
    summary=units.groupby(['setting','shot','session','method'])[METRICS].mean().reset_index()
    summary.to_csv(out/'summary_by_shot_session.csv',index=False)
    primary=units[(units.session==2)&units.shot.isin([5,10])].groupby(['task','seed','setting','method'])[METRICS].mean().reset_index()
    primary.to_csv(out/'primary_task_seed_metrics.csv',index=False)
    main=primary.groupby(['setting','method'])[METRICS].mean().reset_index();main.to_csv(out/'primary_summary.csv',index=False)
    std=primary.groupby(['setting','method'])[METRICS].std().reset_index();std.to_csv(out/'primary_unit_std.csv',index=False)
    old=old_reference(out.parent)
    if len(old):
        old.to_csv(out/'old_joint_group_protocol_reference.csv',index=False)
        comparison=main.merge(old,on=['setting','method'],suffixes=('_new','_old'))
        for m in METRICS:comparison[m+'_delta_pp']=100*(comparison[m+'_new']-comparison[m+'_old'])
        comparison.to_csv(out/'new_vs_old_protocol_comparison.csv',index=False)
    comparisons=[]
    for setting,g in primary.groupby('setting'):
        pivot=g.pivot(index=['task','seed'],columns='method',values='all_accuracy')
        for a,b in [('EP_euclidean','CE_euclidean'),('EP_full','CE_full'),('EP_shrinkage','CE_shrinkage'),
                    ('EP_shrinkage','EP_full'),('PCA128_shrinkage','PCA64_shrinkage')]:
            d=100*(pivot[a]-pivot[b])
            comparisons.append(dict(setting=setting,comparison=a+' minus '+b,mean_pp=d.mean(),
                min_pp=d.min(),max_pp=d.max(),positive_units=int((d>0).sum()),units=len(d)))
    pd.DataFrame(comparisons).to_csv(out/'primary_method_comparisons.csv',index=False)
    figures=out/'figures';figures.mkdir(exist_ok=True)
    for shot in [5,10]:
        for method in config['methods']:
            fig,axes=plt.subplots(2,3,figsize=(12,8))
            for ax,case in zip(axes.flat,'ABCDEF'):
                matches=[(cs,cm) for (c,k,m,cs),cm in cm_pool.items() if c==case and k==shot and m==method]
                assert len(matches)==1;cs,cm=matches[0];norm=cm/cm.sum(1,keepdims=True)
                ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(6),cs,rotation=45)
                ax.set_yticks(range(6),cs);ax.set_title(case+' | '+method)
                for i in range(6):
                    for j in range(6):ax.text(j,i,f'{100*norm[i,j]:.0f}',ha='center',va='center',fontsize=7,color='white' if norm[i,j]>.5 else 'black')
            fig.suptitle(f'Independent subset protocol V2 | {shot}-shot | final session | pooled query occurrences (%)')
            fig.tight_layout();fig.savefig(figures/f'V2_{method}_{shot}shot_CM.png',dpi=150);plt.close(fig)
    arrays={};index={}
    for i,(key,cm) in enumerate(cm_pool.items()):
        case,shot,method,cs=key;token='cm_'+str(i);arrays[token]=cm
        index[token]=dict(setting=case,shot=shot,method=method,session=2,classes=list(cs))
    np.savez_compressed(out/'pooled_confusions.npz',**arrays)
    (out/'pooled_confusion_index.json').write_text(json.dumps(index,indent=2),encoding='utf-8')
    table=main.pivot(index='method',columns='setting',values='all_accuracy').reindex(config['methods'])*100
    table=table.reset_index()
    counts=pd.read_csv(out/'included_counts.csv')
    text=['# Independent-resolution protocol V2 / C4、C8 分别划分新协议','',
        '**SMOKE ONLY: execution checks, not scientific results.**' if config['smoke'] else '**Full run: three tasks × three seeds; 200 episodes; no test-based method changes.**','',
        'C4/C8 are one data resource. These are exploratory within-resource transfer evaluations; separate partitions do not establish physical specimen independence or rule out unknown cross-resolution physical overlap.','',
        'No cross-file row/IDE joins; no joint-group representative selection. Every native-unique spectrum is assigned a role in its own subset. Original row-local preprocessing and the complete locked 1868-point physical grid are unchanged.','',
        '## Included native-unique spectra / 实际纳入数量','',markdown(counts),'',
        '## A–F primary final-session Accuracy (%) / 5、10-shot 主指标','',
        'Mean repeats and 5/10 shots within each task–seed first, then average the nine units equally. These units and repeated queries are not independent physical specimens.','',markdown(table),'',
        'A: C4/C4/C4/C4; B: C8/C8/C8/C8; C: C4/C4/C8/C8; D: C8/C8/C4/C4; E: C4/C8/C8/C8; F: C8/C4/C4/C4. Order: encoder, base reference, novel support, query.','',
        'E/F use additional labeled target-base references, drawn only from that target subset base-training pool. All query pools remain disjoint from same-subset training, validation and support. Source encoder/PCA/prior fitting never receives target or novel-class fitting data.','',
        '## Fixed budget / 训练预算','',
        '60 full-data epochs, batch64, Adam .001. EP matches the CE optimizer-update count within each source. C4/C8 sample sizes differ, so cross-source update counts differ. CE selects minimum source-base validation CE; EP selects minimum CE on 20 fixed source-only validation episodes. No test-selected parameters.','',
        '## Old versus new / 新旧协议区分','',
        'Historical V1 used 2047 jointly connected record groups and one representative per resolution. V2 uses 2649 C4 and 2390 C8 spectra with separate roles and independent draws. new_vs_old_protocol_comparison.csv contains descriptive changes, not a paired-query causal effect: populations, partitions, training sample counts and fitted representations changed. Old results remain untouched.','',
        '## Files','',
        '- primary_summary.csv: A–F primary Accuracy, Macro-F1, base/novel Accuracy and decision errors.','- primary_method_comparisons.csv: fixed-head CE/EP and fixed-encoder head contrasts.','- summary_by_shot_session.csv: all shots and sessions.','- task_seed_metrics.csv: per-unit means; metric_files.csv locates every detailed metric file.','- partition_counts.csv, data/*_records.csv, data/*_native_dedup_mapping.csv: actual records and roles.','- Per-trial subset folders: saved numeric and namespaced-ID episode lists, CE/EP training histories and frozen feature audits.','- pooled_confusions.npz / pooled_confusion_index.json and figures/: counts and final-session row-normalized figures. Counts are query appearances.','- data_audit.json, experiment_manifest.json, environment.json and source/: configuration, hashes and code snapshots.','']
    (out/'summary_zh_en.md').write_text('\n'.join(text),encoding='utf-8')
    print('SUMMARY '+str(out/'summary_zh_en.md'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/independent_resolution_v2'))
    summarize(p.parse_args().output)
