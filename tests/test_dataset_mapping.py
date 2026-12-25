import unittest
import pandas as pd
from analysis import infer_columns, validate_interactions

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

    def test_content_only_data_is_not_fabricated_into_graph(self):
        frame = pd.DataFrame({"text": ["one", "two"], "label": ["normal", "abusive"]})
        mapping = infer_columns(frame)
        self.assertIsNone(mapping["source_user"])
        self.assertIsNone(mapping["target_user"])
        with self.assertRaises(ValueError):
            validate_interactions(frame, mapping)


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

if __name__ == "__main__":
    unittest.main()
