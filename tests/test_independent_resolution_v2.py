import unittest
import numpy as np
from independent_resolution_protocol_v2 import (prefixed_ids, split_records,
    evaluation_episodes, audit_partition)


class IndependentProtocolTests(unittest.TestCase):
    def test_unequal_subsets_and_no_cross_file_identity(self):
        task = dict(base=['PET', 'PVC', 'PP', 'PS'], novel_sessions=[['HDPE'], ['LDPE']])
        labels = {'c4': np.repeat(['PET','HDPE','PVC','LDPE','PP','PS'], [497,497,400,499,497,259]),
                  'c8': np.repeat(['PET','HDPE','PVC','LDPE','PP','PS'], [496,497,300,299,499,299])}
        for source, y in labels.items():
            split = split_records(y, task, 0, source)
            eps = evaluation_episodes(y, task, split, 0, source, 3)
            audit_partition(y, task, split, eps)
            self.assertEqual(len(split['roles']), len(y))
            self.assertEqual(eps, evaluation_episodes(y, task, split, 0, source, 3))
            # Every shot uses a prefix of one saved 20-record support order.
            for ep in eps:
                for support in ep['novel_support_order'].values():
                    for k in [1,5,10,20]: self.assertEqual(len(set(support[:k])), k)
        self.assertFalse(set(prefixed_ids('c4', ['2506'])) & set(prefixed_ids('c8', ['2506'])))
        self.assertEqual(len(labels['c4']), 2649); self.assertEqual(len(labels['c8']), 2390)

    def test_target_reference_query_separation_in_every_setting(self):
        task = dict(base=['A','B','C','D'], novel_sessions=[['E'],['F']])
        for source, n in [('c4', 100), ('c8', 91)]:
            labels = np.repeat(list('ABCDEF'), n)
            sp = split_records(labels, task, 2, source)
            eps = evaluation_episodes(labels, task, sp, 2, source, 5)
            for ep in eps:
                audit_partition(labels, task, sp, [ep])
                self.assertFalse(set(sum(ep['base_support'].values(), [])) & set(sum(ep['query'].values(), [])))


if __name__ == '__main__': unittest.main()
