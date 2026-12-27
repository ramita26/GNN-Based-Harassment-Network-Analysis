"""Local prototype safety workflow storage and evidence utilities.

This module stores incident workflow records separately from model ground-truth labels.
For production, replace JSON persistence with authenticated database-backed storage.
"""
from __future__ import annotations
import hashlib, json, os, threading, uuid
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
STORE = BASE / "data" / "safety_records.json"
UPLOADS = BASE / "data" / "evidence"
_LOCK = threading.Lock()

def now():
    return datetime.now(timezone.utc).isoformat()

def _read():
    STORE.parent.mkdir(parents=True, exist_ok=True)
    if not STORE.exists():
        return {"incidents": [], "evidence": [], "appeals": [], "audit": []}
    try:
        data = json.loads(STORE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        data = {}
    for key in ("incidents", "evidence", "appeals", "audit"):
        data.setdefault(key, [])
    return data

def _write(data):
    STORE.parent.mkdir(parents=True, exist_ok=True)
    tmp = STORE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STORE)

def snapshot():
    with _LOCK:
        return _read()

def audit(data, action, entity_id, actor="local-reviewer", detail=""):
    data["audit"].append({"audit_id": str(uuid.uuid4()), "action": action,
                          "entity_id": entity_id, "actor": actor,
                          "detail": detail, "created_at": now()})

def create_incident(payload):
    with _LOCK:
        data = _read()
        incident_id = "INC-" + uuid.uuid4().hex[:8].upper()
        item = {
            "incident_id": incident_id,
            "campaign_id": str(payload.get("campaign_id", ""))[:80],
            "dataset_key": str(payload.get("dataset_key", ""))[:160],
            "dataset_name": str(payload.get("dataset_name", ""))[:255],
            "dataset_mode": str(payload.get("dataset_mode", ""))[:60],
            "target_user": str(payload.get("target_user", ""))[:191],
            "participating_users": list(dict.fromkeys(map(str, payload.get("participating_users", []))))[:500],
            "source_details": payload.get("source_details", [])[:500],
            "summary": str(payload.get("summary", "Potential coordinated interaction pattern requires review."))[:2000],
            "indicators": payload.get("indicators", [])[:30],
            "status": "Newly detected",
            "priority": payload.get("priority", "Review"),
            "created_at": now(), "updated_at": now(),
            "protection_actions": [], "moderation_actions": [], "review_notes": [],
        }
        data["incidents"].insert(0, item)
        audit(data, "incident_created", incident_id)
        _write(data)
        return item

def update_incident(incident_id, payload):
    allowed_status = {"Newly detected", "Under investigation", "Action recommended",
                      "Resolved", "Appealed"}
    with _LOCK:
        data = _read()
        item = next((x for x in data["incidents"] if x["incident_id"] == incident_id), None)
        if not item:
            return None
        if "status" in payload:
            if payload["status"] not in allowed_status:
                raise ValueError("Unsupported incident status.")
            item["status"] = payload["status"]
        if "review_note" in payload and str(payload["review_note"]).strip():
            item["review_notes"].append({"note": str(payload["review_note"])[:2000], "created_at": now()})
        if "protection_action" in payload:
            action = str(payload["protection_action"])[:180]
            item["protection_actions"].append({"action": action, "state": "Recommended",
                                               "created_at": now()})
        if "moderation_action" in payload:
            action = str(payload["moderation_action"])[:180]
            reason = str(payload.get("reason", ""))[:2000]
            item["moderation_actions"].append({"action": action, "reason": reason,
                "decision_state": "Pending human review", "created_at": now()})
        if "review_decision" in payload:
            decision = str(payload.get("review_decision", "")).strip()
            allowed_decisions = {"Further investigation", "Recommend platform report",
                                 "No further action", "Resolved"}
            if decision not in allowed_decisions:
                raise ValueError("Choose a valid human review decision.")
            note = str(payload.get("review_note", "")).strip()[:2000]
            if not note:
                raise ValueError("A reviewer note is required to record a decision.")
            item["review_decision"] = decision
            item["reviewer"] = str(payload.get("reviewer", "Internal reviewer"))[:120]
            item["review_notes"].append({"note": note, "reviewer": item["reviewer"],
                                         "decision": decision, "created_at": now()})
            item["moderation_actions"].append({
                "action": decision, "reason": note,
                "decision_state": "Recorded by human reviewer", "created_at": now()
            })
            if decision == "Further investigation":
                item["status"] = "Under investigation"
            elif decision == "Recommend platform report":
                item["status"] = "Action recommended"
            else:
                item["status"] = "Resolved"
        item["updated_at"] = now()
        audit(data, "incident_updated", incident_id, detail="; ".join(payload.keys()))
        _write(data)
        return item

def add_evidence(incident_id, filename, content, description=""):
    with _LOCK:
        data = _read()
        incident = next((x for x in data["incidents"] if x["incident_id"] == incident_id), None)
        if not incident:
            raise ValueError("Incident not found.")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        evidence_id = "EVD-" + uuid.uuid4().hex[:10].upper()
        safe_name = Path(filename).name.replace("\x00", "")[:120] or "evidence.bin"
        digest = hashlib.sha256(content).hexdigest()
        stored_name = evidence_id + "_" + safe_name
        (UPLOADS / stored_name).write_bytes(content)
        item = {"evidence_id": evidence_id, "incident_id": incident_id,
                "filename": safe_name, "stored_name": stored_name,
                "description": str(description)[:1000], "sha256": digest,
                "size_bytes": len(content), "uploaded_at": now(),
                "integrity_note": "SHA-256 recorded at upload; this is an integrity reference, not proof of source authenticity."}
        data["evidence"].insert(0, item)
        audit(data, "evidence_added", evidence_id, detail=incident_id)
        _write(data)
        return item

def create_appeal(payload):
    with _LOCK:
        data = _read()
        incident_id = str(payload.get("incident_id", ""))
        if not any(x["incident_id"] == incident_id for x in data["incidents"]):
            raise ValueError("Incident not found.")
        item = {"appeal_id": "APL-" + uuid.uuid4().hex[:8].upper(),
                "incident_id": incident_id, "submitted_by": str(payload.get("submitted_by", "account-holder"))[:120],
                "reason": str(payload.get("reason", ""))[:3000],
                "status": "Submitted", "review_note": "",
                "created_at": now(), "updated_at": now()}
        if not item["reason"].strip():
            raise ValueError("An appeal reason is required.")
        data["appeals"].insert(0, item)
        incident = next(x for x in data["incidents"] if x["incident_id"] == incident_id)
        incident["status"] = "Appealed"
        incident["updated_at"] = now()
        audit(data, "appeal_submitted", item["appeal_id"])
        _write(data)
        return item

def review_appeal(appeal_id, status, note):
    if status not in {"Upheld", "Overturned", "More information requested"}:
        raise ValueError("Invalid appeal decision.")
    with _LOCK:
        data = _read()
        item = next((x for x in data["appeals"] if x["appeal_id"] == appeal_id), None)
        if not item:
            return None
        item.update({"status": status, "review_note": str(note)[:2000], "updated_at": now()})
        incident = next((x for x in data["incidents"] if x["incident_id"] == item["incident_id"]), None)
        if incident:
            if status == "Upheld":
                incident["status"] = "Resolved"
            elif status in {"Overturned", "More information requested"}:
                incident["status"] = "Under investigation"
            incident["updated_at"] = now()
            incident.setdefault("review_notes", []).append({
                "note": str(note)[:2000], "decision": "Appeal " + status,
                "reviewer": "Internal reviewer", "created_at": now()
            })
        audit(data, "appeal_reviewed", appeal_id, detail=status)
        _write(data)
        return item
