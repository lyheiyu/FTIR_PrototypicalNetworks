"""V2: full native-unique C4/C8, independent partitions, fixed V1 models/heads."""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import platform
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits
from deduplicate_plastics500 import spectrum_key
from independent_resolution_protocol_v2 import (SOURCES, prefixed_ids, split_records,
    evaluation_episodes, audit_partition)
from ftir_research_data import ROOT, load_dataset, preprocess
from ftir_research_core import Head, base_covariance
from encoder_architecture_models import build_encoder
from run_encoder_architecture_v1 import train_model, weight_hash
from run_protonet_bidirectional_final import train as train_ep
from protonet_training_final import episode_indices
from run_bidirectional_c4_c8_final import CASES, encoder_features
from frozen_prototype_heads_v1 import FrozenPrototype
from run_full_mahalanobis_ablation_v1 import FullClassMahalanobis
from heterogeneous_ftir_adapter_v1 import fast_metrics

VERSION = 'independent_resolution_v2'
OLD = ROOT / 'results/bidirectional_c4_c8_final'
METHODS = ['raw_1nn', 'raw_svm', 'PCA64_shrinkage', 'PCA128_shrinkage',
           'CE_1nn', 'CE_euclidean', 'CE_full', 'CE_shrinkage',
           'EP_euclidean', 'EP_full', 'EP_shrinkage']
CODE = ['run_independent_resolution_v2.py', 'independent_resolution_protocol_v2.py',
        'analyze_independent_resolution_v2.py', 'tests/test_independent_resolution_v2.py',
        'deduplicate_plastics500.py', 'ftir_research_data.py', 'ftir_research_core.py',
        'encoder_architecture_models.py', 'run_encoder_architecture_v1.py',
        'run_protonet_bidirectional_final.py', 'protonet_training_final.py',
        'run_bidirectional_c4_c8_final.py', 'frozen_prototype_heads_v1.py',
        'run_full_mahalanobis_ablation_v1.py', 'heterogeneous_ftir_adapter_v1.py',
        'utils.py', 'PLS.py', 'research_configs/c4_4plus1plus1.json']


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')


def protected_hashes():
    paths = list(OLD.rglob('encoder.keras')) + list((ROOT/'results/protonet_bidirectional_final').rglob('encoder.keras'))
    paths += [OLD/'experiment_manifest.json', OLD/'paired_group_representatives.csv', OLD/'common_grid.npy']
    paths += [ROOT/f'dataset/FTIR_PLastics500_{s}.csv' for s in SOURCES]
    paths += [ROOT/f'dataset/deduplicated/FTIR_PLastics500_{s}_{suffix}.csv'
              for s in SOURCES for suffix in ['deduplicated', 'row_mapping']]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def prepare(out):
    """Recompute decimal-exact native dedup, verify existing adapter and save V2 mapping."""
    folder = out/'data'; folder.mkdir(exist_ok=True)
    all_data, inputs, counts, hashes = {}, {}, [], {}
    grid = np.load(OLD/'common_grid.npy')
    assert grid.shape == (1868,) and np.all(np.diff(grid) > 0)
    np.save(folder/'common_grid.npy', grid)
    for source, expected in [('c4',2649), ('c8',2390)]:
        path = ROOT/f'dataset/FTIR_PLastics500_{source}.csv'
        hashes[source] = dict(raw_sha256=digest(path))
        with path.open(encoding='latin-1', newline='') as f:
            reader = csv.reader(f); next(reader); wave_row = next(reader)
            seen, retained, mapping = {}, [], []
            for line, row in enumerate(reader, 3):
                key = spectrum_key(row[3:])
                if key not in seen:
                    seen[key] = (row[0], row[1]); retained.append(row)
                first, label = seen[key]
                assert label == row[1]
                mapping.append(dict(source_csv_row=line, original_sequence=row[0],
                    record_id=source.upper()+':'+row[0], label=row[1],
                    retained_record_id=source.upper()+':'+first,
                    status='retained' if first==row[0] else 'duplicate'))
        assert len(retained) == expected and len(mapping) == 3000
        data = load_dataset(source)
        assert list(data.ids.astype(str)) == [r[0] for r in retained]
        assert len(data.x) == expected
        order = np.argsort(np.asarray(wave_row[3:], float))
        np.testing.assert_array_equal(data.x, np.asarray([r[3:] for r in retained], float)[:,order])
        assert data.wave.min() <= grid.min() and data.wave.max() >= grid.max()
        identifiers = prefixed_ids(source, data.ids)
        pd.DataFrame(mapping).to_csv(folder/f'{source}_native_dedup_mapping.csv', index=False)
        pd.DataFrame(dict(index=np.arange(expected), record_id=identifiers,
                          original_sequence=data.ids, label=data.labels)).to_csv(folder/f'{source}_records.csv', index=False)
        np.save(folder/f'{source}_native_grid.npy', data.wave)
        for c in sorted(set(data.labels)):
            counts.append(dict(subset=source, label=c, included=int(np.sum(data.labels==c))))
        hashes[source].update(deduplicated_sha256=data.report['source_sha256'],
            v2_record_manifest_sha256=digest(folder/f'{source}_records.csv'),
            v2_mapping_sha256=digest(folder/f'{source}_native_dedup_mapping.csv'))
        inputs[source] = preprocess(data, grid, out/'preprocessing_cache', baseline=True, flip=True)
        assert inputs[source].shape == (expected,1868) and np.isfinite(inputs[source]).all()
        hashes[source]['processed_array_sha256'] = hashlib.sha256(inputs[source].tobytes()).hexdigest()
        all_data[source] = data
    pd.DataFrame(counts).to_csv(out/'included_counts.csv', index=False)
    write(out/'data_audit.json', dict(native_counts={'c4':2649,'c8':2390}, hashes=hashes,
        grid_sha256=digest(folder/'common_grid.npy'), grid_points=1868,
        grid_min=float(grid.min()), grid_max=float(grid.max()), extrapolated_coordinates=0,
        cross_file_identity_connections=0, joint_group_representative_selection=False,
        preprocessing='native max(y)-y -> native airPLS -> native maxabs -> bounded cubic to unchanged full grid'))
    return all_data, inputs


def save_partitions(folder, data, task, seed, repeats):
    splits, episodes = {}, {}
    for source in SOURCES:
        target=folder/source; target.mkdir(parents=True,exist_ok=True)
        y=data[source].labels; ids=prefixed_ids(source,data[source].ids)
        sp=split_records(y,task,seed,source); eps=evaluation_episodes(y,task,sp,seed,source,repeats)
        audit=audit_partition(y,task,sp,eps)
        write(target/'split.json',sp); write(target/'episodes.json',eps)
        named=[dict(repeat=e['repeat'], **{key:{c:[ids[i] for i in ix] for c,ix in e[key].items()}
                 for key in ['base_support','novel_support_order','query']}) for e in eps]
        write(target/'episode_record_ids.json',named)
        pd.DataFrame(dict(index=np.arange(len(y)),record_id=ids,label=y,role=sp['roles'])).to_csv(target/'sample_manifest.csv',index=False)
        write(target/'partition_audit.json',audit)
        splits[source],episodes[source]=sp,eps
    return splits,episodes


def fit_views(folder, task, seed, epochs, data, x, splits):
    features, priors, stats_rows = {}, {}, []
    for source in SOURCES:
        sp=splits[source]; y=data[source].labels; tr=np.array(sp['train']); val=np.array(sp['validation'])
        ce=folder/source/'CE'; ep=folder/source/'EP'; ce.mkdir(exist_ok=True); ep.mkdir(exist_ok=True)
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(seed)
        initial=weight_hash(build_encoder('M1'))
        # V1 uses a single sequential RNG for epoch orders.
        rng=np.random.default_rng(56000+seed); orders=np.array([rng.permutation(tr) for _ in range(epochs)])
        np.save(ce/'training_orders.npy',orders)
        if not (ce/'MODEL_COMPLETE.json').exists():
            print(f'TRAIN CE {task["name"]} seed={seed} source={source} ntrain={len(tr)}',flush=True)
            _,stats=train_model('M1',x[source],y,task,tr,val,seed,
                SimpleNamespace(epochs=epochs,batch_size=64,learning_rate=.001),ce,orders)
        stats=json.loads((ce/'training_costs.json').read_text())
        write(ce/'PAIRED_TRAINING_COMPLETE.json',dict(initial_encoder_hash=initial,
            source=source,split_sha256=digest(folder/source/'split.json')))
        rng=np.random.default_rng(82000+seed); steps=int(np.ceil(len(tr)/64))
        draws=[[episode_indices(y,tr,task['base'],rng) for _ in range(steps)] for _ in range(epochs)]
        vrng=np.random.default_rng(92000+seed)
        vd=[episode_indices(y,val,task['base'],vrng,5,4) for _ in range(20)]
        np.savez_compressed(ep/'training_episodes.npz',support=np.array([[d[0] for d in e] for e in draws]),
            query=np.array([[d[1] for d in e] for e in draws]),validation_support=np.array([d[0] for d in vd]),
            validation_query=np.array([d[1] for d in vd]))
        print(f'TRAIN/REUSE EP {task["name"]} seed={seed} source={source}',flush=True)
        epstats=train_ep(ep,x[source],y,task,sp,seed,source,epochs,ce,draws,vd)
        assert stats['optimizer_updates']==epstats['optimizer_updates']==epochs*steps
        assert epstats['initial_encoder_hash']==initial
        for obj,model_folder,st in [('CE',ce,stats),('EP',ep,epstats)]:
            artifact=model_folder/'frozen_views_v2.npz'
            if not artifact.exists():
                model=tf.keras.models.load_model(str(model_folder/'encoder.keras'),compile=False)
                model.trainable=False; before=weight_hash(model); file_before=digest(model_folder/'encoder.keras')
                zz={target:encoder_features(model,x[target]) for target in SOURCES}
                prior=base_covariance(zz[source][tr],y[tr])
                np.savez_compressed(artifact,**{'features_'+s:zz[s] for s in SOURCES},prior=prior,fit_indices=tr)
                assert before==weight_hash(model) and file_before==digest(model_folder/'encoder.keras')
                write(model_folder/'frozen_audit.json',dict(encoder_sha256=file_before,weights_sha256=before,
                    source_training_only=True,novel_classes_excluded=True,incremental_encoder_updates=0,
                    fit_record_ids=[prefixed_ids(source,data[source].ids)[i] for i in tr]))
                tf.keras.backend.clear_session()
            with np.load(artifact) as z:
                np.testing.assert_array_equal(z['fit_indices'],tr)
                for target in SOURCES: features[obj,source,target]=z['features_'+target]
                priors[obj,source]=z['prior']
            stats_rows.append({**st, 'task':task['name'],'seed':seed,'source':source,'objective':obj,
                'training_records':len(tr),'validation_records':len(val)})
        for dim in [64,128]:
            name='PCA'+str(dim); path=folder/source/(name+'_views.npz')
            if not path.exists():
                begin=time.perf_counter()
                pca=PCA(n_components=dim,svd_solver='randomized',random_state=seed,whiten=False).fit(x[source][tr].astype(float))
                zz={s:pca.transform(x[s].astype(float)) for s in SOURCES}
                prior=base_covariance(zz[source][tr],y[tr])
                np.savez_compressed(path,**{'features_'+s:zz[s] for s in SOURCES},prior=prior,fit_indices=tr,
                    mean=pca.mean_,components=pca.components_)
                write(folder/source/(name+'_fit.json'),dict(source=source,dimension=dim,
                    fit_indices=tr.tolist(),seconds=time.perf_counter()-begin,source_training_only=True,
                    whiten=False,solver='randomized',random_state=seed))
            with np.load(path) as z:
                np.testing.assert_array_equal(z['fit_indices'],tr)
                for target in SOURCES:features[name,source,target]=z['features_'+target]
                priors[name,source]=z['prior']
        for target in SOURCES:features['raw',source,target]=x[target].astype(float)
    pd.DataFrame(stats_rows).to_csv(folder/'training_summary.csv',index=False)
    return features,priors


def head_for(method, source, features, priors, target):
    view=method.split('_')[0]
    kind=method.split('_',1)[1]
    z=features[view,source,target]
    if kind in ['1nn','svm']: return None,view,kind
    return (FullClassMahalanobis(z.shape[1],reg=.001) if kind=='full' else
        FrozenPrototype(kind,z.shape[1],priors.get((view,source)),reg=.001,tau=5.)),view,kind


def evaluate(folder,task,seed,data,splits,episodes,features,priors,repeats):
    metric_path=folder/'metrics.csv'
    if (folder/'EVALUATION_COMPLETE.json').exists():
        print('REUSE EVALUATION '+str(folder),flush=True);return
    rows=[];cms={};costs=[];checks=0;dense_checks=0
    templates={}
    for case,(source,bs,ns,qs) in CASES.items():
        for method in METHODS:
            head,view,kind=head_for(method,source,features,priors,bs)
            bank={c:features[view,source,bs][episodes[bs][0]['base_support'][c]] for c in sorted(task['base'])}
            if head:
                for c,z in bank.items():head.register(c,z)
            templates[case,method]=(head,bank,view,kind)
    start=time.perf_counter()
    for k in [1,5,10,20]:
        for repeat in range(repeats):
            if repeat%50==0:print(f'EVAL {task["name"]} seed={seed} shot={k} repeat={repeat}/{repeats} elapsed={time.perf_counter()-start:.1f}s',flush=True)
            heads={key:(h.clone() if h else None,b.copy(),v,kind) for key,(h,b,v,kind) in templates.items()}
            seen=list(task['base']); first={}; base0={}
            for stage in range(3):
                current=[] if stage==0 else task['novel_sessions'][stage-1]
                previous=seen[4:].copy();seen+=current
                for case,(source,bs,ns,qs) in CASES.items():
                    query=np.array([i for c in sorted(seen) for i in episodes[qs][repeat]['query'][c]],int)
                    truth=data[qs].labels[query]
                    # Same-target separation is checked in namespaced identifiers, never bare cross-file indices.
                    support_ids=set()
                    for c in task['base']:
                        support_ids.update(prefixed_ids(bs,data[bs].ids[episodes[bs][repeat]['base_support'][c]]))
                    for c in seen[4:]:
                        support_ids.update(prefixed_ids(ns,data[ns].ids[episodes[ns][repeat]['novel_support_order'][c][:k]]))
                    query_ids=set(prefixed_ids(qs,data[qs].ids[query]))
                    assert not support_ids & query_ids
                    if qs==source:assert not set(query)&(set(splits[source]['train'])|set(splits[source]['validation']))
                    for method in METHODS:
                        h,bank,view,kind=heads[case,method]
                        before={c:(z.copy(),h.precisions[c].copy() if c in h.precisions else None)
                                for c,z in h.centers.items()} if h and repeat==0 else {}
                        begin=time.perf_counter()
                        if current:
                            c=current[0]; ix=episodes[ns][repeat]['novel_support_order'][c][:k]
                            z=features[view,source,ns][ix];bank[c]=z
                            if h:h.register(c,z)
                        for c,(z,p) in before.items():
                            np.testing.assert_array_equal(h.centers[c],z)
                            if p is not None:np.testing.assert_array_equal(h.precisions[c],p)
                            checks+=1
                        register_ms=1000*(time.perf_counter()-begin)
                        if h is None:
                            cs=sorted(bank); bx=np.concatenate([bank[c] for c in cs]);by=np.concatenate([np.repeat(c,len(bank[c])) for c in cs])
                            h_eval=Head('svm' if kind=='svm' else '1nn',c=1.).fit(bx,by)
                        else:h_eval=h
                        begin=time.perf_counter();pred=h_eval.predict(features[view,source,qs][query]);prediction_ms=1000*(time.perf_counter()-begin)
                        if h and kind in ['full','shrinkage'] and repeat==0 and stage==2:
                            # Independently retain off-diagonal effects using solve, not the implementation's inverse.
                            cs=sorted(bank); distances=[];qq=features[view,source,qs][query]
                            for c in cs:
                                zz=bank[c];r=zz-zz.mean(0);cov=r.T@r/len(r)
                                if kind=='shrinkage':
                                    a=(len(r)-1)/(len(r)-1+5);cov=a*cov+(1-a)*priors[view,source]
                                d=qq-zz.mean(0); distances.append(np.sum(d*np.linalg.solve(cov+.001*np.eye(qq.shape[1]),d.T).T,axis=1))
                            np.testing.assert_array_equal(pred,np.array(cs)[np.argmin(distances,axis=0)]);dense_checks+=1
                        met,_,cm=fast_metrics(truth,pred,seen,task['base'],previous,current)
                        tb=np.isin(truth,task['base']); tn=~tb
                        met['base_to_novel_error_rate']=float(np.mean(np.isin(pred[tb],seen[4:])))
                        met['novel_to_base_error_rate']=float(np.mean(np.isin(pred[tn],task['base']))) if tn.any() else np.nan
                        if stage==0:base0[case,method]=met['base_accuracy']
                        if stage==1:first[case,method]=met['current_novel_accuracy']
                        met['base_change_from_session0_pp']=100*(met['base_accuracy']-base0[case,method])
                        met['previous_novel_change_pp']=100*(met['previous_novel_accuracy']-first[case,method]) if stage==2 else np.nan
                        meta=dict(protocol=VERSION,task=task['name'],seed=seed,setting=case,encoder_source=source,
                            base_source=bs,novel_source=ns,query_source=qs,shot=k,repeat=repeat,session=stage,method=method)
                        rows.append(dict(meta,**met,query_count=len(query)))
                        key=(case,k,stage,method,tuple(sorted(seen)));cms[key]=cms.get(key,np.zeros_like(cm))+cm
                        if repeat<20:costs.append(dict(meta,head_registration_ms=register_ms,cached_prediction_ms=prediction_ms))
    pd.DataFrame(rows).to_csv(metric_path,index=False);pd.DataFrame(costs).to_csv(folder/'costs.csv',index=False)
    arrays,index,perclass={}, {}, []
    for i,(key,cm) in enumerate(cms.items()):
        case,k,stage,method,cs=key;token='cm_'+str(i);arrays[token]=cm
        meta=dict(task=task['name'],seed=seed,setting=case,shot=k,session=stage,method=method)
        index[token]=dict(meta,classes=list(cs))
        assert cm.sum()==repeats*len(cs)*15
        for j,c in enumerate(cs):
            n,p,tp=cm[j].sum(),cm[:,j].sum(),cm[j,j]
            perclass.append(dict(meta,label=c,recall=tp/n if n else 0,precision=tp/p if p else 0,
                f1=2*tp/(n+p) if n+p else 0,query_occurrences=int(n)))
    np.savez_compressed(folder/'confusions.npz',**arrays);write(folder/'confusion_index.json',index)
    pd.DataFrame(perclass).to_csv(folder/'per_class_metrics.csv',index=False)
    expected=4*repeats*3*6*len(METHODS);assert len(rows)==expected
    write(folder/'EVALUATION_COMPLETE.json',dict(metric_rows=len(rows),old_class_state_checks=checks,
        dense_solve_prediction_checks=dense_checks,metrics_sha256=digest(metric_path),
        seconds=time.perf_counter()-start,incremental_encoder_updates=0))


def run(args):
    out=args.output.resolve()
    if not out.name.startswith(VERSION):raise ValueError('Use a new independent_resolution_v2* output directory')
    assert out.parent==ROOT/'results'
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    source_hashes={p:digest(ROOT/p) for p in CODE}
    if not args.smoke:
        if args.validated_smoke is None:raise ValueError('--validated-smoke required')
        smoke=json.loads((args.validated_smoke/'COMPLETE.json').read_text())
        assert smoke['smoke'] and smoke['source_hashes']==source_hashes
    tasks=json.loads((ROOT/'research_configs/c4_4plus1plus1.json').read_text())['tasks']
    if args.smoke:tasks=tasks[:1]
    seeds=[0] if args.smoke else [0,1,2];epochs=2 if args.smoke else 60;repeats=2 if args.smoke else 200
    protection=protected_hashes()
    config=dict(protocol=VERSION,smoke=args.smoke,tasks=tasks,seeds=seeds,epochs=epochs,repeats=repeats,
        shots=[1,5,10,20],primary_shots=[5,10],primary_session=2,methods=METHODS,
        cases={k:dict(zip(['encoder','base_references','novel_support','query'],v)) for k,v in CASES.items()},
        expected_native_unique={'c4':2649,'c8':2390},cross_file_ID_join=False,representative_selection=False,
        split='each subset separately: base query max(15,floor(.20n)), validation max(5,floor(.15n)), remainder train; novel 50/50 support/query',
        base_references='20 per class from that reference subset base_train; disjoint from its query pool',
        random_streams='V1 class-wise seeds; independent C8 split/evaluation stream offset +100000; no cross-file pairing',
        training=dict(batch_size=64,learning_rate=.001,encoder='unchanged M1 47400 parameters',
            CE_selection='minimum source base validation cross entropy; all 60 epochs; no early stop',
            EP_selection='minimum CE on 20 fixed source-only 4-way 5-support 4-query validation episodes',
            EP_updates='60 * ceil(source base_train count / 64), matched to CE in the same source',
            EP_training='4-way 5-support 10-query, Euclidean prototype CE',
            budget_note='60 full-data epochs retained; independent source sizes imply unequal C4/C8 update counts'),
        classifier=dict(svm='linear C=1',PCA=[64,128],PCA_solver='randomized',PCA_whiten=False,
            covariance_divisor='n',ridge=.001,tau=5.,prior='source base_train only, frozen for A-F'),
        preprocessing='unchanged native max-y / native airPLS / native maxabs / bounded cubic / full locked1868 grid',
        grid_sha256=digest(OLD/'common_grid.npy'),source_hashes=source_hashes,protected_history_hashes=protection,
        scope='Exploratory transfer within one FTIR resource. Independent subset splits do not verify physical specimen independence; unknown cross-resolution physical overlap is not excluded.')
    out.mkdir(parents=True,exist_ok=True)
    mp=out/'experiment_manifest.json'
    if mp.exists():assert json.loads(mp.read_text(encoding='utf-8'))==config,'Output/config mismatch'
    else:
        write(mp,config)
        for p in CODE:
            target=out/'source'/p;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/p).read_bytes())
        import scipy,sklearn
        write(out/'environment.json',dict(python=platform.python_version(),tensorflow=tf.__version__,numpy=np.__version__,
            pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform()))
    data,x=prepare(out);folders=[]
    for task in tasks:
        for seed in seeds:
            folder=out/task['name']/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);folders.append(folder)
            splits,episodes=save_partitions(folder,data,task,seed,repeats)
            features,priors=fit_views(folder,task,seed,epochs,data,x,splits)
            evaluate(folder,task,seed,data,splits,episodes,features,priors,repeats)
            write(folder/'COMPLETE.json',dict(protocol=VERSION,source_hashes=source_hashes,
                partition_hashes={s:digest(folder/s/'split.json') for s in SOURCES},
                episode_hashes={s:digest(folder/s/'episodes.json') for s in SOURCES}))
    from analyze_independent_resolution_v2 import summarize
    summarize(out)
    assert protected_hashes()==protection,'Historical artifacts changed'
    write(out/'protocol_audit.json',dict(status='passed',native_counts={'c4':2649,'c8':2390},
        task_seed_trials=len(folders),CE_encoders=2*len(folders),EP_encoders=2*len(folders),
        cross_file_identity_connections=0,source_only_fitting=True,old_files_hash_unchanged=True,
        all_within_subset_partitions_and_episodes_checked=True,physical_specimen_independence_verified=False))
    write(out/'COMPLETE.json',dict(protocol=VERSION,smoke=args.smoke,source_hashes=source_hashes,trials=len(folders)))
    print('COMPLETE '+str(out),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--validated-smoke',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'results/independent_resolution_v2')
    args=parser.parse_args()
    with threadpool_limits(limits=1):run(args)
