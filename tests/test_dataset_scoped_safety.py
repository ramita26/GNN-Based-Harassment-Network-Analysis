import unittest
import pandas as pd
import app as project_app
import safety_store


class DatasetScopedSafetyTests(unittest.TestCase):
    def setUp(self):
        self.client = project_app.app.test_client()
        self.old_state = dict(project_app.STATE)
        self.old_store = safety_store.STORE
        import tempfile
        from pathlib import Path
        self.tmp = tempfile.TemporaryDirectory()
        safety_store.STORE = Path(self.tmp.name) / "safety.json"

    def tearDown(self):
        project_app.STATE.clear()
        project_app.STATE.update(self.old_state)
        safety_store.STORE = self.old_store
        self.tmp.cleanup()

    def test_incidents_are_scoped_to_active_dataset(self):
        project_app.STATE.update({"dataset_key": "dataset-A", "dataset_name": "A.csv", "dataset_mode": "interaction_graph"})
        a = self.client.post("/api/safety/incidents", json={"target_user": "victim-A", "summary": "case A"})
        self.assertEqual(a.status_code, 201)
        project_app.STATE.update({"dataset_key": "dataset-B", "dataset_name": "B.csv", "dataset_mode": "feature_similarity_graph"})
        b = self.client.post("/api/safety/incidents", json={"target_user": "record-B", "summary": "case B"})
        self.assertEqual(b.status_code, 201)
        items = self.client.get("/api/safety/incidents").get_json()
        self.assertEqual([x["target_user"] for x in items], ["record-B"])
        project_app.STATE["dataset_key"] = "dataset-A"
        items = self.client.get("/api/safety/incidents").get_json()
        self.assertEqual([x["target_user"] for x in items], ["victim-A"])

    def test_text_dataset_safety_returns_labelled_records_not_fake_accounts(self):
        frame = pd.DataFrame({
            "index": [10, 11, 12, 13],
            "Text": ["safe text", "abusive text", "another safe", "flagged text"],
            "oh_label": [0, 1, 0, 1],
        })
        project_app.STATE.update({
            "df": frame,
            "dataset_mode": "feature_similarity_graph",
            "dataset_profile": {"suggested_mapping": {"is_abusive": "oh_label", "user_label": "oh_label", "text": "Text"}},
        })
        result = self.client.get("/api/safety/content-review").get_json()
        self.assertTrue(result["available"])
        self.assertEqual(result["flagged_count"], 2)
        self.assertEqual({x["record_id"] for x in result["flagged_records"]}, {"11", "13"})
        self.assertIn("not identified user accounts", result["note"])


if __name__ == "__main__":
    unittest.main()
