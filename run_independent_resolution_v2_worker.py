"""Execute reserved, disjoint future V2 trials with the already validated functions.

Only use for task/seed directories not yet entered by the main runner. The main
runner later reuses completed model/evaluation markers and produces the full report.
No algorithm or configuration is changed here.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import tensorflow as tf
from threadpoolctl import threadpool_limits
from run_independent_resolution_v2 import (ROOT, CODE, digest, write, protected_hashes,
    save_partitions, fit_views, evaluate)
from ftir_research_data import load_dataset


def run(args):
    out=args.output.resolve();assert out.parent==ROOT/'results' and out.name=='independent_resolution_v2'
    config=json.loads((out/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert not config['smoke']
    assert config['source_hashes']=={p:digest(ROOT/p) for p in CODE}
    assert protected_hashes()==config['protected_history_hashes']
    assert args.task in [t['name'] for t in config['tasks']]
    task=next(t for t in config['tasks'] if t['name']==args.task)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    audit=json.loads((out/'data_audit.json').read_text())
    data={s:load_dataset(s) for s in ['c4','c8']};x={}
    for s in data:
        assert data[s].report['source_sha256']==audit['hashes'][s]['deduplicated_sha256']
        for p in (out/'preprocessing_cache').glob(s+'_*.npz'):
            import hashlib
            with np.load(p) as z:
                if hashlib.sha256(z['x'].tobytes()).hexdigest()==audit['hashes'][s]['processed_array_sha256']:
                    assert s not in x;x[s]=z['x'].copy()
        assert s in x
    for seed in args.seeds:
        assert seed in config['seeds']
        folder=out/task['name']/f'seed_{seed}'
        # Fail rather than overwrite a trial another runner has entered.
        folder.mkdir(parents=True,exist_ok=False)
        write(folder/'reserved_worker.json',dict(worker_source_sha256=digest(__file__),
            task=task['name'],seed=seed,configuration_sha256=digest(out/'experiment_manifest.json')))
        splits,episodes=save_partitions(folder,data,task,seed,config['repeats'])
        features,priors=fit_views(folder,task,seed,config['epochs'],data,x,splits)
        evaluate(folder,task,seed,data,splits,episodes,features,priors,config['repeats'])
        write(folder/'COMPLETE.json',dict(protocol=config['protocol'],source_hashes=config['source_hashes'],
            partition_hashes={s:digest(folder/s/'split.json') for s in ['c4','c8']},
            episode_hashes={s:digest(folder/s/'episodes.json') for s in ['c4','c8']}))
        assert protected_hashes()==config['protected_history_hashes']
        print('WORKER TRIAL COMPLETE '+str(folder),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'results/independent_resolution_v2')
    p.add_argument('--task',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True)
    with threadpool_limits(limits=1):run(p.parse_args())
