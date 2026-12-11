"""Independent per-resolution records/splits; no cross-file identity assumptions."""
import numpy as np

SOURCES = ('c4', 'c8')


def prefixed_ids(source, ids):
    return [source.upper() + ':' + str(i) for i in ids]


def split_records(labels, task, seed, source):
    """Same class-wise fractions as final V1, on each entire native-unique subset."""
    if source not in SOURCES:
        raise ValueError(source)
    roles = np.full(len(labels), 'unused', object)
    train, val, bq, ns, nq = [], [], {}, {}, {}
    for ci, c in enumerate(sorted(set(labels))):
        rng = np.random.default_rng(26000 + 1000 * seed + ci + 100000 * SOURCES.index(source))
        order = rng.permutation(np.flatnonzero(labels == c))
        if c in task['base']:
            nquery, nval = max(15, int(.20 * len(order))), max(5, int(.15 * len(order)))
            q, v, t = order[:nquery], order[nquery:nquery + nval], order[nquery + nval:]
            if len(t) < 20 or len(v) < 9:
                raise ValueError('Insufficient base train/validation records: ' + c)
            roles[q], roles[v], roles[t] = 'base_query', 'base_validation', 'base_train'
            bq[c] = q.tolist(); train.extend(t); val.extend(v)
        else:
            n = len(order) // 2
            s, q = order[:n], order[n:]
            if len(s) < 20 or len(q) < 15:
                raise ValueError('Insufficient novel support/query: ' + c)
            roles[s], roles[q] = 'novel_support_pool', 'novel_query_pool'
            ns[c], nq[c] = s.tolist(), q.tolist()
    if 'unused' in roles:
        raise ValueError('Unassigned record')
    return dict(train=sorted(map(int, train)), validation=sorted(map(int, val)),
                roles=roles.tolist(), base_query=bq, novel_support=ns, novel_query=nq)


def evaluation_episodes(labels, task, split, seed, source, repeats):
    offset = 100000 * SOURCES.index(source)
    rng = np.random.default_rng(36000 + seed + offset)
    train = np.asarray(split['train'])
    base = {c: rng.choice(train[labels[train] == c], 20, replace=False).tolist()
            for c in sorted(task['base'])}
    episodes = []
    for repeat in range(repeats):
        rng = np.random.default_rng(46000 + 1000 * seed + repeat + offset)
        query = {c: rng.choice(pool, 15, replace=False).tolist()
                 for c, pool in sorted({**split['base_query'], **split['novel_query']}.items())}
        support = {c: rng.permutation(pool)[:20].tolist() for c, pool in sorted(split['novel_support'].items())}
        episodes.append(dict(repeat=repeat, base_support=base,
                             novel_support_order=support, query=query))
    return episodes


def audit_partition(labels, task, split, episodes):
    parts = [set(split['train']), set(split['validation'])]
    parts += [set(sum(split[key].values(), [])) for key in ['base_query', 'novel_support', 'novel_query']]
    assert set.union(*parts) == set(range(len(labels)))
    assert sum(map(len, parts)) == len(labels)
    assert set(labels[split['train']]) == set(task['base'])
    assert set(labels[split['validation']]) == set(task['base'])
    for ep in episodes:
        b = set(sum(ep['base_support'].values(), []))
        n = set(sum(ep['novel_support_order'].values(), []))
        q = set(sum(ep['query'].values(), []))
        assert b <= parts[0] and n <= parts[3] and q <= (parts[2] | parts[4])
        assert not q & (b | n | parts[0] | parts[1])
        assert all(len(v) == 20 for v in ep['base_support'].values())
        assert all(len(v) == 20 for v in ep['novel_support_order'].values())
        assert all(len(v) == 15 for v in ep['query'].values())
    return dict(records=len(labels), partition_overlap=0, evaluation_episodes=len(episodes))
