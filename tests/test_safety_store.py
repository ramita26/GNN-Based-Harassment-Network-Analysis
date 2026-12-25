import tempfile
import unittest
from pathlib import Path
import safety_store

class SafetyStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_store, self.old_uploads = safety_store.STORE, safety_store.UPLOADS
        root = Path(self.temp.name)
        safety_store.STORE = root / "records.json"
        safety_store.UPLOADS = root / "evidence"

    def tearDown(self):
        safety_store.STORE, safety_store.UPLOADS = self.old_store, self.old_uploads
        self.temp.cleanup()

    def test_incident_evidence_and_appeal_lifecycle(self):
        incident = safety_store.create_incident({
            "campaign_id": "CMP-TEST", "target_user": "target-1",
            "participating_users": ["user-1", "user-2"]
        })
        self.assertTrue(incident["incident_id"].startswith("INC-"))
        evidence = safety_store.add_evidence(
            incident["incident_id"], "sample.txt", b"evidence bytes", "test file"
        )
        self.assertEqual(len(evidence["sha256"]), 64)
        appeal = safety_store.create_appeal({
            "incident_id": incident["incident_id"], "reason": "Please review this decision."
        })
        reviewed = safety_store.review_appeal(
            appeal["appeal_id"], "Overturned", "The evidence did not support the original flag."
        )
        self.assertEqual(reviewed["status"], "Overturned")
        snapshot = safety_store.snapshot()
        self.assertEqual(len(snapshot["incidents"]), 1)
        self.assertEqual(len(snapshot["evidence"]), 1)
        self.assertEqual(len(snapshot["appeals"]), 1)
        self.assertGreaterEqual(len(snapshot["audit"]), 4)

    def test_invalid_appeal_status_is_rejected(self):
        incident = safety_store.create_incident({"target_user": "target-2"})
        appeal = safety_store.create_appeal({
            "incident_id": incident["incident_id"], "reason": "Review requested."
        })
        with self.assertRaises(ValueError):
            safety_store.review_appeal(appeal["appeal_id"], "Ban", "invalid")

if __name__ == "__main__":
    unittest.main()
