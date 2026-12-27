import unittest
import pandas as pd
from analysis import validate_interactions, build_graph, node_features

class ResearchFixes(unittest.TestCase):
    def test_repeated_labelled_edges_count_all_labels(self):
        frame = pd.DataFrame({
            'source_user': ['A'] * 4,
            'target_user': ['B'] * 4,
            'is_abusive': [1, 1, 0, None],
        })
        interactions = validate_interactions(frame)
        graph, nodes = build_graph(interactions)
        edge = graph['A']['B']
        self.assertEqual(edge['weight'], 4)
        self.assertEqual(edge['labelled_count'], 3)
        self.assertEqual(edge['abusive_count'], 2)
        table, _, _ = node_features(graph, interactions, nodes)
        self.assertAlmostEqual(table.loc['A', 'abuse_sent_rate'], 2/3)
        self.assertAlmostEqual(table.loc['B', 'abuse_received_rate'], 2/3)
