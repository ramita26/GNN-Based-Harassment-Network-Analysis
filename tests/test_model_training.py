import unittest
import pandas as pd

from analysis import build_graph, node_features, train_models, validate_interactions


def sample_interaction_frame():
    rows = []
    users = [f"user_{i:02d}" for i in range(1, 21)]
    victims = [f"victim_{i:02d}" for i in range(1, 5)]
    for i, user in enumerate(users):
        for j, victim in enumerate(victims):
            rows.append({
                "source_user": user,
                "target_user": victim,
                "text": f"Example interaction {i} {j}",
                "is_abusive": int((i + j) % 2 == 0),
                "user_label": int(i % 2 == 0),
                "timestamp": f"2026-01-{(i % 20) + 1:02d} 09:00:00",
                "interaction_type": "comment",
            })
    return pd.DataFrame(rows)


class InteractionTrainingTests(unittest.TestCase):
    def test_sample_interaction_data_trains_all_four_models(self):
        frame = sample_interaction_frame()
        interactions = validate_interactions(frame)
        graph, nodes = build_graph(interactions)
        table, features, _ = node_features(graph, interactions, nodes)

        self.assertEqual(len(frame), 80)
        self.assertEqual(graph.number_of_nodes(), 24)
        self.assertEqual(int(table.label.notna().sum()), 20)
        self.assertEqual(set(table.label.dropna().astype(int)), {0, 1})

        results = train_models(graph, table, features, epochs=5)
        self.assertEqual(
            {name for name in results if name != "_split"},
            {"GCN", "GAT", "GraphSAGE", "Random Forest"},
        )
        for name in ("GCN", "GAT", "GraphSAGE", "Random Forest"):
            self.assertIn("accuracy", results[name])
            self.assertIn("confusion_matrix", results[name])


class UnlabelledGraphTrainingTests(unittest.TestCase):
    def test_source_target_only_dataset_uses_self_supervised_gnn_mode(self):
        frame = sample_interaction_frame()[["source_user", "target_user"]]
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
