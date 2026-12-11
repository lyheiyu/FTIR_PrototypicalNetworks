"""Independent-resolution V2 manuscript figure collection; saved results only."""
import argparse
import hashlib
import html
import json
import shutil
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from build_ftir_manuscript_figures_v1 import Pack, box, arrow, cm_plot

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'results/independent_resolution_v2'
CLASSES=['PET','HDPE','PVC','LDPE','PP','PS']
CASES=list('ABCDEF')
LABEL={'raw_1nn':'Spectrum 1-NN','raw_svm':'Spectrum SVM','CE_1nn':'CE-M1 + 1-NN',
       'PCA64_shrinkage':'PCA64 + shrinkage','PCA128_shrinkage':'PCA128 + shrinkage',
       'CE_euclidean':'CE-M1 + Euclidean','CE_full':'CE-M1 + full Mahalanobis',
       'CE_shrinkage':'CE-M1 + shrinkage','EP_euclidean':'EP-M1 + Euclidean',
       'EP_full':'EP-M1 + full Mahalanobis','EP_shrinkage':'EP-M1 + shrinkage'}
COLOR=dict(zip(LABEL,['#777777','#222222','#8C564B','#56B4E9','#009E73','#A6CEE3',
                      '#1F78B4','#0072B2','#CC79A7','#8064A2','#D55E00']))
TASKLABEL={'holdout_hdpe_ldpe':'HDPE / LDPE held out','holdout_pp_ps':'PP / PS held out',
           'holdout_pet_pvc':'PET / PVC held out'}
METRICS=['all_accuracy','all_macro_f1','base_accuracy','seen_novel_accuracy',
         'current_novel_accuracy','previous_novel_accuracy','base_to_novel_error_rate',
         'novel_to_base_error_rate','previous_novel_change_pp']


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8')


def save(pack,fig,section,stem,title,caption,placement):
    fig.text(.995,.002,'Independent-resolution V2',ha='right',fontsize=6,color='#65758B')
    pack.save(fig,section,stem,title,caption,placement)


def load_results(pack,cfg):
    rows=[];cms={}
    for task in cfg['tasks']:
        for seed in cfg['seeds']:
            folder=DATA/task['name']/f'seed_{seed}'
            cols=['task','seed','setting','shot','session','method']+METRICS
            df=pd.read_csv(pack.source(folder/'metrics.csv'),usecols=cols)
            rows.append(df.groupby(cols[:6],as_index=False)[METRICS].mean())
            idx=read(pack.source(folder/'confusion_index.json'))
            with np.load(pack.source(folder/'confusions.npz')) as zz:
                for token,m in idx.items():
                    if m['session']!=2:continue
                    key=(task['name'],m['method'],m['shot'],m['setting'])
                    cm=zz[token];assert np.all(cm.sum(1)==cfg['repeats']*15)
                    if key not in cms:cms[key]=(m['classes'],cm.copy())
                    else:
                        assert cms[key][0]==m['classes'];cms[key][1][:]+=cm
    units=pd.concat(rows,ignore_index=True)
    assert not units.duplicated(['task','seed','setting','shot','session','method']).any()
    primary=units[(units.session==2)&units.shot.isin([5,10])].groupby(['task','seed','setting','method'],as_index=False)[METRICS].mean()
    expected=pack.frame(DATA/'primary_summary.csv').set_index(['setting','method']).sort_index()
    means=primary.groupby(['setting','method'])[METRICS].mean().sort_index()
    np.testing.assert_allclose(means[expected.columns],expected,atol=1e-12)
    pack.data(units,'all_shots_sessions_task_seed.csv');pack.data(primary,'primary_task_seed.csv')
    pack.data(means.reset_index(),'primary_means.csv')
    return units,primary,cms


def datasets(pack,cfg):
    counts=pack.frame(DATA/'included_counts.csv');pack.data(counts,'included_native_unique_counts.csv')
    fig=plt.figure(figsize=(13,8));gs=fig.add_gridspec(2,1,hspace=.35)
    ax=fig.add_subplot(gs[0]);ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    for y,s,n,native,color in [(.61,'C4',2649,3736,'#E8F1FA'),(.08,'C8',2390,1869,'#FBEDE4')]:
        box(ax,.01,y,.23,.29,f'{s}: 3,000 native records\n{native:,} native coordinates',color,10)
        box(ax,.32,y,.26,.29,f'Exact numeric deduplication\n{n:,} records included\n{s}:<original sequence>',color,10)
        box(ax,.67,y,.31,.29,'Separate train / validation / query\nNovel support / query pools\nFull locked 1,868-point grid',color,9)
        arrow(ax,.245,y+.145,.31,y+.145);arrow(ax,.585,y+.145,.66,y+.145)
    ax.text(.5,.48,'No cross-file row/IDE connections. No joint-group representatives.',ha='center',weight='bold',fontsize=10)
    ax.set_title('(a) Independent analysis populations',loc='left')
    ax=fig.add_subplot(gs[1]);x=np.arange(6)
    for offset,s,color in [(-.19,'c4','#0072B2'),(.19,'c8','#D55E00')]:
        y=counts[counts.subset==s].set_index('label').loc[CLASSES,'included']
        bars=ax.bar(x+offset,y,.35,color=color,label=s.upper());ax.bar_label(bars,fontsize=8,padding=3)
    ax.axhline(500,color='#777',ls='--',lw=1);ax.set_ylim(0,560);ax.set_xticks(x,CLASSES)
    ax.set_ylabel('Included native-unique spectra');ax.legend(ncol=2);ax.set_title('(b) Every retained spectrum is included',loc='left')
    fig.tight_layout()
    save(pack,fig,'01_main_figures','Fig01_dataset_audit','Independent native deduplication and actual analysis counts',
         'C4/C8 retain 2649/2390 spectra. All native-unique records enter independent subset-specific partitions. No 2047-group population or 61-group PS selection is used. Sequence identifiers are namespaced records, not verified specimen identities.','Methods: datasets and duplicate handling.')
    grid=np.load(pack.source(DATA/'data/common_grid.npy'));signals={};labels={}
    for s in ['c4','c8']:
        paths=list((DATA/'preprocessing_cache').glob(s+'_*.npz'));assert len(paths)==1
        with np.load(pack.source(paths[0])) as z:signals[s]=z['x']
        labels[s]=pack.frame(DATA/'data'/f'{s}_records.csv').label.to_numpy()
        assert len(signals[s])==len(labels[s])
    fig,axes=plt.subplots(2,3,figsize=(13,7),sharex=True,sharey=True);rows=[]
    for ax,c in zip(axes.flat,CLASSES):
        ns=[]
        for s,color in [('c4','#0072B2'),('c8','#D55E00')]:
            mask=labels[s]==c;ns.append(mask.sum());q=np.quantile(signals[s][mask],[.1,.5,.9],axis=0)
            ax.plot(grid,q[1],color=color,label=s.upper(),lw=1);ax.fill_between(grid,q[0],q[2],color=color,alpha=.13,lw=0)
            rows.extend(dict(polymer=c,subset=s,wavenumber=w,p10=a,median=b,p90=d) for w,a,b,d in zip(grid,*q))
        ax.set_title(f'{c} | C4 n={ns[0]}, C8 n={ns[1]}');ax.set_xlim(grid.max(),grid.min());ax.set_ylim(-.08,1.12);ax.grid(alpha=.15)
    axes[0,0].legend();fig.supxlabel('Wavenumber (cm⁻¹)');fig.supylabel('Preprocessed numerical signal (a.u.)');fig.tight_layout()
    pack.data(pd.DataFrame(rows),'spectral_medians_and_p10_p90.csv')
    save(pack,fig,'01_main_figures','Fig02_polymer_spectra','Full-population preprocessed spectra',
         'Medians and 10th–90th percentile bands use all native-unique records separately in each subset, not paired representatives. Descriptive display only; no fitted preprocessing or classifier.','Methods: preprocessing; optionally supplementary.')


def diagrams(pack,cfg):
    fig,ax=plt.subplots(figsize=(13,6.5));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    box(ax,.02,.74,.43,.20,'Source base training / source validation only\nFit CE-M1, EP-M1, PCA64/128 and covariance prior','#E8F1FA',10)
    box(ax,.55,.74,.42,.20,'Freeze representation and source prior\nApply to C4 or C8 without parameter updates','#E8F5ED',10);arrow(ax,.46,.84,.54,.84)
    for x,title,n in [(.02,'0: four base classes',4),(.355,'1: add novel class 1',5),(.69,'2: add novel class 2',6)]:
        box(ax,x,.37,.29,.24,title+'\n20 references / base class' if n==4 else title+'\nK = 1 / 5 / 10 / 20 supports',size=10)
        box(ax,x,.08,.29,.16,f'{n} seen classes × 15 queries\nSame-subset roles are disjoint','#F6F6F6',9);arrow(ax,x+.145,.36,x+.145,.25)
    arrow(ax,.315,.49,.345,.49);arrow(ax,.65,.49,.68,.49);arrow(ax,.76,.73,.165,.62)
    ax.text(.5,.015,'Three tasks × three seeds × 200 episodes per subset; methods share saved draws within each subset.',ha='center',fontsize=9)
    save(pack,fig,'01_main_figures','Fig03_frozen_incremental_workflow','Independent-subset frozen 4+1+1 workflow',
         'Each subset has its own base train/validation/query and novel support/query pools. Base references come from the chosen reference subset training pool. No cross-resolution sample correspondence is assumed. Primary results average 5/10 shots.','Methods: protocol.')
    fig,ax=plt.subplots(figsize=(14,4.5));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    blocks=[(.01,.13,'Input\n1,868 × 1'),(.18,.18,'Parallel Conv1D\nk=9 / 25 / 49\n16 filters each'),(.40,.18,'Concatenate 48\n[Pool2 + Conv32 k5]\nrepeated twice'),(.62,.16,'Conv8 k1\n32 ordered bins\nFlatten 256'),(.82,.17,'Dense128 / ReLU\nFrozen embedding')]
    for x,w,t in blocks:box(ax,x,.33,w,.42,t,size=10)
    for (x,w,_),(xx,_,_) in zip(blocks,blocks[1:]):arrow(ax,x+w+.005,.54,xx-.005,.54)
    ax.text(.5,.12,'47,400 encoder parameters. CE: temporary four-class head; EP: Euclidean prototype query CE.',ha='center',fontsize=10)
    save(pack,fig,'02_supplementary_figures','FigS01_M1_architecture','Unchanged M1 encoder',
         'Same locked M1 architecture for both objectives and both subsets. No architecture or loss redesign in V2.','Methods: representation learning.')
    fig,ax=plt.subplots(figsize=(11,4.5))
    from matplotlib.colors import ListedColormap
    keys=['encoder','base_references','novel_support','query']
    a=np.array([[0 if cfg['cases'][c][k]=='c4' else 1 for k in keys] for c in CASES])
    ax.imshow(a,cmap=ListedColormap(['#D2E5F6','#F9D8BC']),vmin=0,vmax=1,aspect='auto')
    ax.set_xticks(range(4),['Representation fit','Base references','Novel support','Query']);ax.xaxis.tick_top();ax.set_yticks(range(6),CASES)
    for i in range(6):
        for j in range(4):ax.text(j,i,'C4' if a[i,j]==0 else 'C8',ha='center',va='center',fontsize=13)
    fig.tight_layout()
    save(pack,fig,'02_supplementary_figures','FigS02_six_settings','A–F data access conditions',
         'E/F use additional labeled target-base references. Representation and prior fitting always remain source-base-training only. Different subsets have independent partitions, not paired row roles.','Methods: transfer settings.')
    fig,ax=plt.subplots(figsize=(13,7));ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
    for x,y,w,h,t in [(.02,.61,.28,.28,'Native CSV / per subset\nExact numeric dedup mapping\nC4:2649 / C8:2390 records'),(.37,.61,.26,.28,'data/*_records.csv\nindex | record_id | label\nC4:2506 ≠ C8:2506'),(.70,.61,.28,.28,'Per-task / seed / subset\nsample_manifest.csv\nEach retained row has one role'),(.02,.12,.28,.28,'data/common_grid.npy\nFull 1868 physical coordinates\nNo new grid or extrapolation'),(.37,.12,.26,.28,'split.json\nBase train / validation / query\nNovel support / query pools'),(.70,.12,.28,.28,'episodes.json + record-ID view\n20 base refs / class\nNested K≤20; 15 queries / class')]:box(ax,x,y,w,h,t,size=9)
    arrow(ax,.31,.75,.36,.75);arrow(ax,.64,.75,.69,.75);arrow(ax,.83,.60,.50,.41);arrow(ax,.64,.26,.69,.26)
    ax.text(.5,.025,'No cross-file ID union, shared component table or representative selection.',ha='center',weight='bold')
    save(pack,fig,'02_supplementary_figures','FigS06_database_file_schema','V2 records and manifest schema',
         'Sequence numbers are local to a subset; namespaced identifiers distinguish files. Numeric array indices are not source CSV row numbers and do not imply physical correspondence.','Reproducibility appendix.')


def bars(ax,primary,methods,metric,title):
    w=.78/len(methods);x=np.arange(6)
    for j,m in enumerate(methods):
        g=primary[primary.method==m].groupby('setting')[metric].agg(['mean','std']).reindex(CASES)
        ax.bar(x+(j-(len(methods)-1)/2)*w,100*g['mean'],w*.92,color=COLOR[m],label=LABEL[m],
               yerr=100*g['std'],error_kw={'lw':.7,'capsize':2,'alpha':.6})
    ax.set_xticks(x,CASES);ax.set_ylim(0,104);ax.set_ylabel(title+' (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)


def comparison_page(pack,primary,methods,metrics,stem,title,caption):
    fig,axes=plt.subplots(1,2,figsize=(13,4.8))
    for ax,(metric,label) in zip(axes,metrics):bars(ax,primary,methods,metric,label)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=len(methods),loc='lower center');fig.tight_layout(rect=[0,.10,1,1])
    save(pack,fig,'01_main_figures',stem,title,caption+' Error bars: descriptive SD across nine dependent task–seed means; not confidence intervals.','Results; primary 5/10-shot final session.')


def result_figures(pack,units,primary):
    comparison_page(pack,primary,['raw_1nn','raw_svm','PCA128_shrinkage','EP_shrinkage'],
        [('all_accuracy','Accuracy'),('all_macro_f1','Macro-F1')],'Fig04_conventional_baselines','Conventional baselines',
        'Spectrum 1-NN/SVM and fixed PCA128/EP shrinkage references. All native-unique records use V2 independent partitions. SVM fits all retained permitted exemplars.')
    comparison_page(pack,primary,['PCA64_shrinkage','PCA128_shrinkage','CE_shrinkage','EP_shrinkage'],
        [('all_accuracy','Accuracy'),('all_macro_f1','Macro-F1')],'Fig05_frozen_representations','Fixed-shrinkage representation comparison',
        'The same numerical shrinkage rule does not equalize feature scales or relative regularization. PCA and covariance priors fit source base-training records only.')
    pairs=[]
    for head in ['euclidean','full','shrinkage']:
        a=primary[primary.method=='EP_'+head].set_index(['task','seed','setting'])
        b=primary[primary.method=='CE_'+head].set_index(['task','seed','setting'])
        d=(a[METRICS]-b[METRICS])*100;d=d.reset_index();d['head']=head;pairs.append(d)
    paired=pd.concat(pairs);pack.data(paired,'episodic_minus_CE_fixed_head_pp.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for ax,metric,title in zip(axes,['all_accuracy','seen_novel_accuracy'],['Overall accuracy change','Combined novel accuracy change']):
        for j,head in enumerate(['euclidean','full','shrinkage']):
            g=paired[paired['head']==head].groupby('setting')[metric].agg(['mean','std']).reindex(CASES)
            ax.errorbar(np.arange(6)+(j-1)*.18,g['mean'],yerr=g['std'],fmt='o',capsize=3,color=COLOR['EP_'+head],label=head)
        ax.axhline(0,color='#444',lw=1);ax.set_xticks(range(6),CASES);ax.set_title(title);ax.set_ylabel('EP minus CE (percentage points)');ax.grid(axis='y',alpha=.2)
    axes[0].legend(title='Fixed head');fig.tight_layout()
    save(pack,fig,'01_main_figures','Fig06_episodic_training_ablation','EP versus CE at fixed inference head',
         'Within each V2 task–seed, compare matching source-specific draws and the fixed head. Descriptive SD over nine units. Training also changes sampling roles and validation objective; this is not a pure-loss causal contrast.','Results: objective comparison.')
    comparison_page(pack,primary,['EP_euclidean','EP_full','EP_shrinkage'],
        [('all_accuracy','Overall accuracy'),('seen_novel_accuracy','Combined novel accuracy')],
        'Fig07_EP_distance_head_ablation','Inference heads on the same EP encoder',
        'Euclidean, full class covariance and shrinkage change only the inference head. Full/shrinkage use ridge .001; shrinkage tau5 and a frozen source prior. Novel recall and overall accuracy can move differently.')
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
    for ax,case in zip(axes.flat,CASES):
        for m in ['EP_euclidean','EP_full','EP_shrinkage','PCA64_shrinkage','PCA128_shrinkage']:
            g=units[(units.setting==case)&(units.method==m)&(units.session==2)].groupby('shot').all_accuracy.mean()
            ax.plot(g.index,100*g,'o-',color=COLOR[m],label=LABEL[m],ms=4)
        ax.set_title(case);ax.set_xticks([1,5,10,20]);ax.set_ylim(0,104);ax.grid(alpha=.2)
    fig.supxlabel('Support spectra per arriving novel class');fig.supylabel('Final-session accuracy (%)')
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center');fig.tight_layout(rect=[.02,.08,1,1])
    save(pack,fig,'01_main_figures','Fig08_shot_sensitivity','All prespecified support sizes',
         'Fixed 1/5/10/20-shot nested supports; same queries across shots within a subset/trial. Lines connect observed means and are not fitted curves. Primary reporting remains 5/10-shot.','Results or supplementary.')
    trajectory=units[(units.method=='EP_shrinkage')&units.shot.isin([5,10])].groupby(['task','seed','setting','session'],as_index=False)[METRICS].mean()
    pack.data(trajectory,'EP_shrinkage_incremental_trajectories.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),sharex=True,sharey=True)
    for ax,case in zip(axes.flat,CASES):
        g=trajectory[trajectory.setting==case].groupby('session')[METRICS].mean()
        for field,color,label,style in [('all_accuracy','#333','All seen','o-'),('base_accuracy','#0072B2','Base','s-'),('seen_novel_accuracy','#D55E00','Combined novel','^-')]:ax.plot(g.index,100*g[field],style,color=color,label=label)
        ax.plot([1,2],[100*g.loc[1,'current_novel_accuracy'],100*g.loc[2,'previous_novel_accuracy']],'D--',color='#8064A2',label='First novel only')
        ax.set_title(case);ax.set_xticks([0,1,2],['0: four base','1: + novel 1','2: + novel 2'],rotation=15,fontsize=8);ax.set_ylim(0,104);ax.grid(alpha=.2)
    h,l=axes.flat[0].get_legend_handles_labels();fig.legend(h,l,ncol=4,loc='lower center');fig.supylabel('Accuracy (%)');fig.tight_layout(rect=[.02,.07,1,1])
    save(pack,fig,'01_main_figures','Fig09_incremental_retention','Base and novel accuracy across registration sessions',
         'EP shrinkage, primary-shot averages. First-novel accuracy follows the same class from session 1 to 2. Class states and encoder remain unchanged; changes reflect decision competition. Session 0 has no novel-class accuracy.','Results: retention.')
    fig,axes=plt.subplots(1,2,figsize=(12,5));rows=[]
    for ax,(a,b,title) in zip(axes,[('C','E','C4 fit → C8 query'),('D','F','C8 fit → C4 query')]):
        for j,m in enumerate(['CE_shrinkage','EP_shrinkage','PCA128_shrinkage']):
            d=primary[primary.method==m].pivot(index=['task','seed'],columns='setting',values='all_accuracy')*100
            xx=np.array([0,1])+(j-1)*.04
            for ix,r in d.iterrows():
                ax.plot(xx,r[[a,b]],color=COLOR[m],alpha=.17,lw=.7)
                rows.append(dict(task=ix[0],seed=ix[1],method=m,direction=a+'→'+b,gain_pp=r[b]-r[a]))
            ax.plot(xx,d[[a,b]].mean(),'o-',color=COLOR[m],label=LABEL[m],lw=2)
        ax.set_xticks([0,1],[a+': source base bank',b+': target base bank']);ax.set_title(title);ax.set_ylabel('Overall accuracy (%)');ax.set_ylim(0,104);ax.grid(axis='y',alpha=.2)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,ncol=3,loc='lower center');fig.tight_layout(rect=[0,.10,1,1])
    pack.data(pd.DataFrame(rows),'target_reference_alignment_gains.csv')
    save(pack,fig,'01_main_figures','Fig10_reference_alignment','Additional target-base references',
         'C→E and D→F keep representations, source priors, novel supports and target queries fixed within each V2 unit. E/F additionally use 20 labeled target-base references per class; source/target banks are independent samples, not specimen-matched replacements. Thin lines show units.','Results: target-base reference condition.')


def confusions(pack,cfg,cms):
    rows=[]
    for task in cfg['tasks']:
        name=task['name'];novel=[c for session in task['novel_sessions'] for c in session]
        for method in cfg['methods']:
            for shot in [1,5,10,20]:
                for case in CASES:
                    cs,cm=cms[name,method,shot,case];assert np.all(cm.sum(1)==9000)
                    for i,c in enumerate(cs):
                        for j,p in enumerate(cs):rows.append(dict(task=name,method=method,shot=shot,setting=case,
                            true=c,predicted=p,count=int(cm[i,j]),row_percentage=100*cm[i,j]/cm[i].sum()))
                if shot not in [5,10]:continue
                fig,axes=plt.subplots(2,3,figsize=(12,8))
                for ax,case in zip(axes.flat,CASES):
                    cs,cm=cms[name,method,shot,case];cm_plot(ax,cm,cs,novel,case)
                fig.suptitle(TASKLABEL[name]+f' | {LABEL[method]} | {shot}-shot | V2',fontsize=12)
                fig.text(.5,.012,'Row percentages; * held-out class. Repeated query appearances are not independent specimens.',ha='center',fontsize=8)
                fig.tight_layout(rect=[0,.04,1,.96])
                save(pack,fig,'03_confusion_matrices/'+name+f'/{shot}shot',method+f'_{shot}shot',
                     TASKLABEL[name]+': '+LABEL[method]+f', {shot}-shot',
                     'Final six-class confusion, pooled across three seeds and 200 episodes per seed. Each row has 9000 query appearances. All A–F panels use only V2 results; counts and percentages for every shot are exported.','Complete task-specific confusion supplement.')
    pack.data(pd.DataFrame(rows),'confusion_counts_all_shots.csv')
    for n,name in enumerate(['holdout_hdpe_ldpe','holdout_pp_ps'],11):
        task=next(t for t in cfg['tasks'] if t['name']==name);novel=sum(task['novel_sessions'],[])
        fig,axes=plt.subplots(2,3,figsize=(9,7.5))
        for i,case in enumerate('CD'):
            for j,m in enumerate(['EP_full','EP_shrinkage','PCA128_shrinkage']):
                cs,cm=cms[name,m,10,case];cm_plot(axes[i,j],cm,cs,novel,case+' | '+LABEL[m],large=True)
        fig.suptitle(TASKLABEL[name]+' | fixed 10-shot final session | V2',fontsize=11)
        fig.text(.5,.012,'C: C4 → C8; D: C8 → C4. * held-out class. All seeds pooled; no best-seed selection.',ha='center',fontsize=8)
        fig.tight_layout(rect=[0,.05,1,.96])
        save(pack,fig,'01_main_figures',f'Fig{n:02d}_CM_'+name,TASKLABEL[name]+': cross-resolution confusion',
             'Prespecified 10-shot C/D panels compare EP full, EP shrinkage and PCA128 shrinkage. Row-normalized percentages pool three seeds. Complete A–F and all eleven methods are available in the confusion supplement.','Results: polymer confusion; optionally supplementary.')


def supplements(pack,cfg):
    p=pack.frame(DATA/'partition_counts.csv');pack.data(p,'independent_subset_partition_counts.csv')
    roles=['base_train','base_validation','base_query','novel_support_pool','novel_query_pool']
    colors=['#0072B2','#56B4E9','#999999','#E69F00','#D55E00']
    fig,axes=plt.subplots(2,3,figsize=(14,8),sharey=True)
    for row,s in enumerate(['c4','c8']):
        for col,task in enumerate(cfg['tasks']):
            ax=axes[row,col];g=p[(p.source==s)&(p.task==task['name'])&(p.seed==0)]
            table=g.pivot(index='label',columns='role',values='records').reindex(CLASSES).reindex(columns=roles).fillna(0)
            bottom=np.zeros(6)
            for role,color in zip(roles,colors):ax.bar(range(6),table[role],bottom=bottom,color=color,label=role);bottom+=table[role].to_numpy()
            ax.set_xticks(range(6),CLASSES,rotation=35);ax.set_ylim(0,525);ax.set_title(s.upper()+' | '+TASKLABEL[task['name']],fontsize=9)
            if col==0:ax.set_ylabel('Native-unique records')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,ncol=5,loc='lower center');fig.tight_layout(rect=[0,.07,1,1])
    save(pack,fig,'02_supplementary_figures','FigS03_independent_partitions','Independent per-subset partition counts',
         'Seed 0 counts; counts are the same for other seeds, identities differ. C4/C8 do not inherit shared roles. Base references are drawn from base_train, not an extra disjoint partition. Every retained record receives one role.','Methods: data splits.')
    g=pack.frame(DATA/'feature_geometry.csv');pack.data(g,'source_training_feature_geometry.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,metric,title in zip(axes,['mean_training_feature_norm','effective_rank','ridge_over_mean_residual_variance'],
                               ['Training feature norm','Covariance effective rank','Ridge / residual variance']):
        for j,view in enumerate(['CE','EP','PCA64','PCA128']):
            a=g[g['view']==view].groupby('source')[metric].mean().reindex(['c4','c8'])
            ax.bar(np.arange(2)+(j-1.5)*.18,a,.17,color=COLOR[view+'_shrinkage'],label=view)
        ax.set_xticks([0,1],['C4','C8']);ax.set_title(title,fontsize=10)
        if metric=='ridge_over_mean_residual_variance':ax.set_yscale('log')
    axes[0].legend(ncol=2);fig.tight_layout()
    save(pack,fig,'02_supplementary_figures','FigS04_feature_geometry','Source-only feature geometry',
         'Only source base-training features are summarized. A fixed .001 ridge is not the same relative regularization across representations. No rescaling or test-based parameter changes were made.','Discussion: scale and regularization.')
    training=pack.frame(DATA/'training_summary.csv');pack.data(training,'actual_training_budgets.csv')
    fig,axes=plt.subplots(1,2,figsize=(13,4.6));keys=[(t['name'],s) for t in cfg['tasks'] for s in ['c4','c8']]
    tick=[TASKLABEL[t].replace(' held out','')+'\n'+s.upper() for t,s in keys]
    for ax,metric,title in zip(axes,['training_records','optimizer_updates'],['Source training records','Optimizer updates over 60 epochs']):
        for j,obj in enumerate(['CE','EP']):
            g=training[training.objective==obj].groupby(['task','source'])[metric].mean()
            ax.bar(np.arange(6)+(j-.5)*.33,[g.loc[k] for k in keys],.3,color=COLOR[obj+'_shrinkage'],label=obj)
        ax.set_xticks(range(6),tick,rotation=20,ha='right',fontsize=8);ax.set_title(title);ax.set_ylim(bottom=0);ax.legend()
    fig.tight_layout()
    save(pack,fig,'02_supplementary_figures','FigS05_training_budgets','Actual per-source training budgets',
         'Sixty full-data epochs and batch64 are retained. EP matches CE update counts within each source, not necessarily across resolutions with unequal training sizes. This replaces the old timing panel: concurrent V2 timings are not a controlled speed comparison and SVM refit time was not measured.','Methods and computational context.')


def finish(pack,cfg,old_hashes,manuscript):
    pack.entries.sort(key=lambda e:e['png'])
    assert len(pack.entries)==84
    captions=['# Figure captions — independent-resolution V2','',
              'Saved V2 results only. No new fitting, training or method selection. Error bars are descriptive SD, not independent-specimen confidence intervals.','']
    catalog=['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>FTIR V2 论文图件汇总</title>',
        '<style>body{font:16px/1.6 Arial,sans-serif;max-width:1200px;margin:30px auto;padding:0 20px;color:#253443}img{max-width:100%;height:auto}article{padding:20px 0;border-bottom:1px solid #ddd}nav{background:#edf4fa;padding:15px}a{margin-right:14px}small{color:#65758b}</style></head><body>',
        '<h1>FTIR V2 新协议论文图件汇总</h1><p>12 张正文候选图、6 张补充图、66 页混淆矩阵。每图提供 300 dpi PNG、矢量 PDF/SVG。旧图件保留。</p>',
        '<p>C4=2649、C8=2390；分别划分，无跨文件 ID 联合分组。只汇总已审计 V2 结果，不重新训练。</p>',
        '<nav><a href="README_ZH.md">使用说明</a><a href="05_manuscript_notes/Figure_captions_EN.md">英文图注</a><a href="05_manuscript_notes/Protocol_and_manuscript_notes_ZH.md">协议与稿件更新提示</a><a href="figure_index.csv">图件索引</a></nav>']
    for e in pack.entries:
        captions.extend(['## '+e['id']+': '+e['title'],'',e['caption'],'','Suggested placement: '+e['placement'],''])
        catalog.append('<article id="'+html.escape(e['id'])+'"><h2>'+html.escape(e['id']+' — '+e['title'])+'</h2><p>'+html.escape(e['placement'])+'</p><p>'+''.join('<a href="'+e[f]+'">'+f.upper()+'</a>' for f in ['png','pdf','svg'])+'</p><img loading="lazy" src="'+e['png']+'" alt="'+html.escape(e['title'])+'"><p>'+html.escape(e['caption'])+'</p></article>')
    catalog.append('</body></html>');(pack.out/'figure_catalog.html').write_text('\n'.join(catalog),encoding='utf-8')
    (pack.out/'05_manuscript_notes/Figure_captions_EN.md').write_text('\n'.join(captions),encoding='utf-8')
    pd.DataFrame(pack.entries).to_csv(pack.out/'figure_index.csv',index=False)
    notes='''# V2 协议与稿件更新提示

本包仅使用 results/independent_resolution_v2 的已审计结果，不能将旧联合分组结果的图注或数值直接移用。

- C4/C8 分别精确去重后完整纳入 2649/2390 条；PS 为 259/299 条。没有 2047 联合组或 61 个 PS 代表组。
- 相同行号/同名 IDE 不用于跨文件连接；C4:2506 与 C8:2506 是不同记录标识。分别划分不证明实物独立。
- 三任务 × 三 seed；每个子集每个 task–seed 200 个 episode；4+1+1 注册，15 queries/class。方法共用各子集保存的清单。
- 主结果为最终阶段、5/10-shot 平均，先在 task–seed 内平均，再对九个单元等权平均。误差棒是描述性 SD。
- E/F 额外使用有标签目标基类参考；源模型、PCA 与协方差先验均不在目标数据上重新拟合。
- 保留 60 完整 epochs；各源内 EP 与 CE 更新次数相同，C4/C8 步数可能不同。FigS05 展示真实预算，不作不完整的 SVM 速度对比。
- 跨分辨率结果是同一数据资源内的探索性迁移评估；预处理、原生采样与未知实物关联共同限制解释。
- 旧稿中的计数、角色说明、A–F 数值、摘要和结论都应按新结果核对。此脚本不修改 Word 稿件。

正文建议优先选择 Fig01、03、05、06、07、09、10，并从 Fig11/12 选择核心混淆图；其余按期刊篇幅安排。图号保留与旧包的主题对应关系，不代表最终投稿编号。
'''
    if manuscript.exists():
        root=ET.fromstring(zipfile.ZipFile(pack.source(manuscript)).read('word/document.xml'))
        ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
        paras=[''.join(p.itertext()) for p in root.findall('.//w:p',ns)]
        flagged=[dict(paragraph=i+1,text=t,reason='Legacy grouping/count wording: verify against V2') for i,t in enumerate(paras)
                 if any(x in t.lower() for x in ['2,047','2047','paired record group','61 ps','61 groups'])]
        pack.data(pd.DataFrame(flagged,columns=['paragraph','text','reason']),'manuscript_legacy_grouping_flags.csv')
        notes+='\n旧稿中检测到 '+str(len(flagged))+' 段含旧分组/计数关键词，详见 manuscript_legacy_grouping_flags.csv。这只是关键词提示，不是完整稿件审核。\n'
    (pack.out/'05_manuscript_notes/Protocol_and_manuscript_notes_ZH.md').write_text(notes,encoding='utf-8')
    readme='''# FTIR V2 论文图件汇总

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
'''
    (pack.out/'README_ZH.md').write_text(readme,encoding='utf-8')
    script=Path(__file__).resolve()
    for source in [script,ROOT/'build_ftir_manuscript_figures_v1.py']:
        shutil.copy2(source,pack.out/'source'/source.name)
    for p,h in pack.sources.items():assert digest(ROOT/p)==h
    for p,h in old_hashes.items():assert digest(ROOT/p)==h
    for e in pack.entries:
        for fmt in ['png','pdf','svg']:assert (pack.out/e[fmt]).stat().st_size>0
    assert sum(e['png'].startswith('01_main_figures/') for e in pack.entries)==12
    assert sum(e['png'].startswith('02_supplementary_figures/') for e in pack.entries)==6
    write(pack.out/'validation.json',dict(status='passed',figures=84,main=12,supplementary=6,confusion_pages=66,
        exports=252,all_exports_present=True,primary_aggregation_matches_audited_V2=True,
        task_confusion_row_occurrences=9000,old_pack_and_results_unchanged=True,new_training_runs=0))
    write(pack.out/'figure_manifest.json',dict(protocol='independent_resolution_v2',generator_sha256=digest(script),
        shared_rendering_helpers_sha256=digest(ROOT/'build_ftir_manuscript_figures_v1.py'),
        source_hashes=pack.sources,preserved_old_pack_hashes=old_hashes,figures=84,
        new_training_runs=0,new_PCA_fits=0,formats=['300-dpi PNG','PDF','SVG'],
        aggregation='Within task/seed average episodes and 5/10 shots, then equally average nine dependent units. SD is descriptive.',
        scope='Exploratory transfer within one resource; physical specimen independence unverified.'))
    archive=pack.out.with_suffix('.zip');assert not archive.exists()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pack.out.rglob('*')):
            if p.is_file():z.write(p,arcname=str(Path(pack.out.name)/p.relative_to(pack.out)))
    print('COMPLETE',pack.out,'ZIP',archive,flush=True)


def run(out,manuscript):
    out=out.resolve();assert out.parent==ROOT/'paper draft' and out.name.startswith('FTIR_Manuscript_Figures_v2')
    if (out.exists() and any(p.is_file() for p in out.rglob('*'))) or out.with_suffix('.zip').exists():
        raise ValueError('Use a new output directory; existing figure packs are preserved')
    old=ROOT/'paper draft/FTIR_Manuscript_Figures_v1'
    old_hashes={str(p.relative_to(ROOT)):digest(p) for p in old.rglob('*') if p.is_file()}
    for p in [ROOT/'build_ftir_manuscript_figures_v1.py',ROOT/'paper draft/FTIR_Manuscript_Figures_v1.zip']:
        if p.exists():old_hashes[str(p.relative_to(ROOT))]=digest(p)
    pack=Pack(out)
    pack.source(Path(__file__).resolve());pack.source(ROOT/'build_ftir_manuscript_figures_v1.py')
    cfg=read(pack.source(DATA/'experiment_manifest.json'));assert cfg['protocol']=='independent_resolution_v2' and not cfg['smoke']
    assert read(pack.source(DATA/'independent_audit.json'))['status']=='passed'
    assert read(pack.source(DATA/'COMPLETE.json'))['trials']==9
    pack.source(DATA/'preprocessing_invariance_audit.json')
    datasets(pack,cfg);diagrams(pack,cfg)
    units,primary,cms=load_results(pack,cfg);result_figures(pack,units,primary)
    supplements(pack,cfg);confusions(pack,cfg,cms);finish(pack,cfg,old_hashes,manuscript)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'paper draft/FTIR_Manuscript_Figures_v2_independent')
    parser.add_argument('--manuscript',type=Path,default=ROOT/'paper draft/FTIR_Manuscript.docx')
    args=parser.parse_args()
    with threadpool_limits(limits=1):run(args.output,args.manuscript)
