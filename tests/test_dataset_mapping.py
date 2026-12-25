import unittest
import pandas as pd
from analysis import infer_columns, validate_interactions, build_feature_similarity_graph

class DatasetMappingTests(unittest.TestCase):
    def test_infers_common_alternative_column_names(self):
        frame = pd.DataFrame({
            "actor": ["a", "b"], "recipient": ["b", "c"],
            "body": ["message one", "message two"],
            "label": ["abusive", "normal"], "created_at": ["2026-01-01", "2026-01-02"]
        })
        mapping = infer_columns(frame)
        self.assertEqual(mapping["source_user"], "actor")
        self.assertEqual(mapping["target_user"], "recipient")
        self.assertEqual(mapping["text"], "body")
        prepared = validate_interactions(frame, mapping)
        self.assertEqual(len(prepared), 2)
        self.assertEqual(prepared.iloc[0]["is_abusive"], 1)
        self.assertEqual(prepared.iloc[1]["is_abusive"], 0)


    def test_maps_common_account_label_values(self):
        frame = pd.DataFrame({
            "source_user": ["a", "b"],
            "target_user": ["b", "a"],
            "user_label": ["flagged", "safe"],
            "is_abusive": ["yes", "no"],
        })
        prepared = validate_interactions(frame, infer_columns(frame))
        self.assertEqual(prepared["user_label"].tolist(), [1, 0])
        self.assertEqual(prepared["is_abusive"].tolist(), [1, 0])

    def test_content_only_data_builds_an_explicit_similarity_graph(self):
        frame = pd.DataFrame({
            "text": ["normal message about class", "abusive comment here", "another safe message", "toxic comment and insult", "friendly discussion", "bullying words"],
            "label": ["normal", "abusive", "normal", "abusive", "normal", "abusive"]
        })
        mapping = infer_columns(frame)
        self.assertIsNone(mapping["source_user"])
        self.assertIsNone(mapping["target_user"])
        interactions, graph, table, features, names, metadata = build_feature_similarity_graph(frame, mapping, max_nodes=100, neighbors=2)
        self.assertEqual(metadata["graph_type"], "feature_similarity_graph")
        self.assertEqual(graph.number_of_nodes(), len(frame))
        self.assertGreater(graph.number_of_edges(), 0)
        self.assertEqual(int(table.label.notna().sum()), len(frame))


    def test_source_target_only_mapping_keeps_other_detected_columns_available(self):
        frame = pd.DataFrame({
            "source_user": ["a", "b"], "target_user": ["b", "a"],
            "text": ["one", "two"], "timestamp": ["2026-01-01", "2026-01-02"],
            "user_label": [1, 0]
        })
        suggested = infer_columns(frame)
        submitted = {"source_user": "source_user", "target_user": "target_user"}
        merged = dict(suggested)
        merged.update({k: v for k, v in submitted.items() if k in merged and v not in (None, "")})
        self.assertEqual(merged["source_user"], "source_user")
        self.assertEqual(merged["target_user"], "target_user")
        self.assertEqual(merged["text"], "text")
        self.assertEqual(merged["timestamp"], "timestamp")
        self.assertEqual(merged["user_label"], "user_label")

    def test_general_mixed_tabular_dataset_builds_graph_without_text_or_labels(self):
        frame = pd.DataFrame({
            "age": [20, 21, 22, 45, 46, 47, 20, 22, 45, 46],
            "team": ["A", "A", "A", "B", "B", "B", "A", "A", "B", "B"],
            "score": [0.1, 0.2, 0.15, 0.8, 0.9, 0.85, 0.12, 0.22, 0.82, 0.92],
        })
        interactions, graph, table, features, names, metadata = build_feature_similarity_graph(frame, infer_columns(frame), max_nodes=100, neighbors=3)
        self.assertEqual(graph.number_of_nodes(), len(frame))
        self.assertGreater(graph.number_of_edges(), 0)
        self.assertEqual(metadata["labelled_nodes"], 0)
        self.assertEqual(features.shape[0], len(frame))

if __name__ == "__main__":
    unittest.main()
