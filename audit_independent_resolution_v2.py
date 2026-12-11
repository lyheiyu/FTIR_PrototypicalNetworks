"""Independent read/verify pass over V2 artifacts; writes only a new V2 audit report."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from independent_resolution_protocol_v2 import split_records,evaluation_episodes,audit_partition
from ftir_research_core import base_covariance


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(out):
    out=Path(out).resolve();root=Path(__file__).resolve().parent
    assert out.parent==root/'results' and out.name.startswith('independent_resolution_v2')
    cfg=json.loads((out/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert (out/'COMPLETE.json').exists()
    for name,value in cfg['source_hashes'].items():
        assert digest(root/name)==value
        assert digest(out/'source'/name)==value
    for name,value in cfg['protected_history_hashes'].items():assert digest(root/name)==value
    assert digest(out/'data/common_grid.npy')==cfg['grid_sha256']
    grid=np.load(out/'data/common_grid.npy');assert grid.shape==(1868,)
    records={s:pd.read_csv(out/'data'/f'{s}_records.csv',dtype={'record_id':str,'original_sequence':str}) for s in ['c4','c8']}
    assert [len(records[s]) for s in ['c4','c8']]==[2649,2390]
    assert not set(records['c4'].record_id)&set(records['c8'].record_id)
    data_audit=json.loads((out/'data_audit.json').read_text())
    x={};processed_unique={}
    for s in records:
        assert records[s].record_id.is_unique
        assert all(records[s].record_id==s.upper()+':'+records[s].original_sequence)
        assert digest(root/f'dataset/FTIR_PLastics500_{s}.csv')==data_audit['hashes'][s]['raw_sha256']
        assert digest(out/'data'/f'{s}_records.csv')==data_audit['hashes'][s]['v2_record_manifest_sha256']
        assert digest(out/'data'/f'{s}_native_dedup_mapping.csv')==data_audit['hashes'][s]['v2_mapping_sha256']
        wave=np.load(out/'data'/f'{s}_native_grid.npy');assert wave.min()<=grid.min() and wave.max()>=grid.max()
        matches=[]
        for p in (out/'preprocessing_cache').glob(s+'_*.npz'):
            with np.load(p) as z:
                if hashlib.sha256(z['x'].tobytes()).hexdigest()==data_audit['hashes'][s]['processed_array_sha256']:
                    matches.append(z['x'].copy())
        assert len(matches)==1;x[s]=matches[0]
        processed_unique[s]=len({hashlib.sha256(row.tobytes()).hexdigest() for row in x[s]})
        assert processed_unique[s]==len(records[s]),'Unexpected within-subset preprocessing collision'
    training_checks=0;episode_checks=0;confusion_checks=0;invariance_checks=0;worker_checks=0
    for task in cfg['tasks']:
        for seed in cfg['seeds']:
            folder=out/task['name']/f'seed_{seed}'
            if (folder/'reserved_worker.json').exists():
                worker=json.loads((folder/'reserved_worker.json').read_text())
                assert worker['configuration_sha256']==digest(out/'experiment_manifest.json')
                assert worker['worker_source_sha256']==digest(root/'run_independent_resolution_v2_worker.py')
                assert worker['worker_source_sha256']==digest(out/'source/run_independent_resolution_v2_worker.py')
                assert worker['task']==task['name'] and worker['seed']==seed;worker_checks+=1
            for s in records:
                r=records[s];y=r.label.to_numpy();sf=folder/s
                split=json.loads((sf/'split.json').read_text());eps=json.loads((sf/'episodes.json').read_text())
                assert split==split_records(y,task,seed,s)
                assert eps==evaluation_episodes(y,task,split,seed,s,cfg['repeats'])
                audit_partition(y,task,split,eps)
                named=json.loads((sf/'episode_record_ids.json').read_text());ids=r.record_id.to_numpy()
                for ep,named_ep in zip(eps,named):
                    for k in ['base_support','novel_support_order','query']:
                        assert named_ep[k]=={c:ids[ix].tolist() for c,ix in ep[k].items()}
                    episode_checks+=1
                rows=pd.read_csv(sf/'sample_manifest.csv');assert rows.record_id.tolist()==r.record_id.tolist()
                assert rows.role.tolist()==split['roles'];tr=split['train']
                for obj in ['CE','EP']:
                    model=sf/obj;hist=pd.read_csv(model/'training_history.csv')
                    stats=json.loads((model/'training_costs.json').read_text())
                    assert len(hist)==cfg['epochs']
                    assert stats['optimizer_updates']==cfg['epochs']*int(np.ceil(len(tr)/64))
                    assert stats['best_epoch']==int(hist.loc[hist.val_loss.idxmin(),'epoch'])
                    assert stats['parameters']==47400
                    frozen=json.loads((model/'frozen_audit.json').read_text())
                    assert digest(model/'encoder.keras')==frozen['encoder_sha256']
                    assert frozen['fit_record_ids']==ids[tr].tolist()
                    if obj=='CE':
                        assert stats['weight_hash_after']==frozen['weights_sha256']
                    else:
                        expected=json.loads((sf/'CE/PAIRED_TRAINING_COMPLETE.json').read_text())['initial_encoder_hash']
                        assert stats['initial_encoder_hash']==expected
                        assert stats['weight_hash']==frozen['weights_sha256']
                    if obj=='CE':
                        orders=np.load(model/'training_orders.npy')
                        assert orders.shape==(cfg['epochs'],len(tr))
                        for order in orders:np.testing.assert_array_equal(np.sort(order),tr)
                    else:
                        with np.load(model/'training_episodes.npz') as draw:
                            assert draw['support'].shape==(cfg['epochs'],int(np.ceil(len(tr)/64)),20)
                            assert draw['query'].shape==(cfg['epochs'],int(np.ceil(len(tr)/64)),40)
                            for ss,qq in zip(draw['support'].reshape(-1,20),draw['query'].reshape(-1,40)):
                                assert set(ss)<=set(tr) and set(qq)<=set(tr) and not set(ss)&set(qq)
                                assert all(np.sum(y[ss]==c)==5 and np.sum(y[qq]==c)==10 for c in task['base'])
                            assert draw['validation_support'].shape==(20,20)
                            assert draw['validation_query'].shape==(20,16)
                            for ss,qq in zip(draw['validation_support'],draw['validation_query']):
                                assert set(ss)<=set(split['validation']) and set(qq)<=set(split['validation'])
                                assert not set(ss)&set(qq)
                    with np.load(model/'frozen_views_v2.npz') as z:
                        np.testing.assert_array_equal(z['fit_indices'],tr)
                        np.testing.assert_allclose(z['prior'],base_covariance(z['features_'+s][tr],y[tr]),rtol=1e-12,atol=1e-12)
                        for target in records:assert z['features_'+target].shape==(len(records[target]),128)
                    training_checks+=1
                for dim in [64,128]:
                    with np.load(sf/f'PCA{dim}_views.npz') as z:
                        np.testing.assert_array_equal(z['fit_indices'],tr)
                        np.testing.assert_allclose(z['mean'],x[s][tr].astype(float).mean(0),rtol=1e-12,atol=1e-12)
                        np.testing.assert_allclose(z['prior'],base_covariance(z['features_'+s][tr],y[tr]),rtol=1e-12,atol=1e-12)
                        for target in records:
                            np.testing.assert_allclose(z['features_'+target],(x[target].astype(float)-z['mean'])@z['components'].T,rtol=1e-8,atol=1e-10)
            df=pd.read_csv(folder/'metrics.csv')
            assert len(df)==len(cfg['methods'])*6*4*3*cfg['repeats']
            assert not df.duplicated(['setting','shot','repeat','session','method']).any()
            assert df.all_accuracy.between(0,1).all()
            for method in ['raw_1nn','raw_svm']:
                for a,b in [('A','F'),('B','E')]:
                    left=df[(df.method==method)&(df.setting==a)].set_index(['shot','repeat','session'])
                    right=df[(df.method==method)&(df.setting==b)].set_index(['shot','repeat','session'])
                    np.testing.assert_array_equal(left.all_accuracy,right.all_accuracy)
                    np.testing.assert_array_equal(left.all_macro_f1,right.all_macro_f1);invariance_checks+=1
            mean=df.groupby(['setting','shot','session','method']).all_accuracy.mean()
            index=json.loads((folder/'confusion_index.json').read_text())
            with np.load(folder/'confusions.npz') as z:
                for token,m in index.items():
                    cm=z[token];assert cm.sum()==cfg['repeats']*15*len(m['classes'])
                    np.testing.assert_allclose(np.trace(cm)/cm.sum(),mean.loc[(m['setting'],m['shot'],m['session'],m['method'])],atol=1e-12)
                    confusion_checks+=1
    units=pd.read_csv(out/'primary_task_seed_metrics.csv')
    assert set(units.groupby(['setting','method']).size())=={len(cfg['tasks'])*len(cfg['seeds'])}
    primary=pd.read_csv(out/'primary_summary.csv').set_index(['setting','method']).sort_index()
    recomputed=units.groupby(['setting','method'])[['all_accuracy','all_macro_f1','base_accuracy','seen_novel_accuracy']].mean().sort_index()
    np.testing.assert_allclose(primary[recomputed.columns],recomputed,atol=1e-12)
    report=dict(status='passed',protocol=cfg['protocol'],smoke=cfg['smoke'],auditor_sha256=digest(__file__),
        included={'c4':2649,'c8':2390},processed_unique_counts=processed_unique,
        source_code_and_snapshot_hashes_match=True,historical_hashes_unchanged=True,
        cross_file_identity_connections=0,source_only_fitting_verified=True,training_models_checked=training_checks,
        namespaced_episodes_checked=episode_checks,confusion_matrices_checked=confusion_checks,
        raw_baseline_cross_encoder_invariance_checks=invariance_checks,disjoint_worker_trial_provenance_checks=worker_checks,
        equal_unit_primary_aggregation_verified=True,
        physical_specimen_independence_verified=False)
    (out/'independent_audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/independent_resolution_v2'))
    audit(p.parse_args().output)
