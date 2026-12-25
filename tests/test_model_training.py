import unittest
from pathlib import Path

import pandas as pd

from analysis import build_graph, node_features, train_models, validate_interactions


class BundledSampleTrainingTests(unittest.TestCase):
    def test_sample_dataset_trains_all_four_models(self):
        sample_path = Path(__file__).resolve().parents[1] / "sample_harassment_network.csv"
        frame = pd.read_csv(sample_path)
        interactions = validate_interactions(frame)
        graph, nodes = build_graph(interactions)
        table, features, _ = node_features(graph, interactions, nodes)

        self.assertEqual(len(frame), 104)
        self.assertEqual(graph.number_of_nodes(), 24)
        self.assertEqual(int(table.label.notna().sum()), 24)
        self.assertEqual(set(table.label.dropna().astype(int)), {0, 1})

        results = train_models(graph, table, features, epochs=5)
        self.assertEqual(
            {name for name in results if name != "_split"},
            {"GCN", "GAT", "GraphSAGE", "Random Forest"},
        )
        self.assertEqual(results["_split"]["labelled_users"], 24)
        for name in ("GCN", "GAT", "GraphSAGE", "Random Forest"):
            self.assertIn("accuracy", results[name])
            self.assertIn("confusion_matrix", results[name])


class UnlabelledGraphTrainingTests(unittest.TestCase):
    def test_source_target_only_dataset_uses_self_supervised_gnn_mode(self):
        sample_path = Path(__file__).resolve().parents[1] / "sample_harassment_network.csv"
        frame = pd.read_csv(sample_path)[["source_user", "target_user"]]
        interactions = validate_interactions(frame)
        graph, nodes = build_graph(interactions)
        table, features, _ = node_features(graph, interactions, nodes)

        self.assertEqual(int(table.label.notna().sum()), 0)
        results = train_models(graph, table, features, epochs=5)
        self.assertEqual(results["_split"]["mode"], "unlabelled")
        self.assertEqual(
            {name for name in results if not name.startswith("_")},
            {"GCN", "GAT", "GraphSAGE"},
        )
        self.assertTrue(results["_structural_candidates"])
        for name in ("GCN", "GAT", "GraphSAGE"):
            self.assertIn("roc_auc", results[name])
            self.assertIn("confusion_matrix", results[name])
            self.assertEqual(results[name]["task"], "held-out directed-link prediction")


if __name__ == "__main__":
    unittest.main()
