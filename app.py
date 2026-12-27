from __future__ import annotations

import io
import json
import os
import hashlib
import re
import ipaddress
import socket
import tempfile 
import zipfile
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from pathlib import Path

import pandas as pd
import safety_store
from dotenv import load_dotenv
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from analysis import (
    infer_columns, validate_interactions, build_graph, node_features, build_feature_similarity_graph,
    community_analysis, repeated_targeting, temporal_bursts, train_models,
    explain_user, _binary_target
)
from database import (
    init_database, save_dataset, load_latest_dataset, save_model_run,
    get_db_status
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson", ".xlsx", ".xls", ".parquet", ".pq", ".zip"}
PENDING_DATASETS = {}

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
app.config["JSON_SORT_KEYS"] = False

STATE = {
    "df": None, "interactions": None, "G": None, "table": None, "X": None, "dataset_mode": None, "dataset_profile": None,
    "features": None, "communities": None, "repeated": None, "bursts": None,
    "models": None, "dataset_name": None, "is_demo": False, "dataset_id": None, "dataset_key": None,
}

def json_safe(value):
    """Convert numpy/pandas values and timestamps to JSON-safe primitives."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if pd.isna(value) if not isinstance(value, (dict, list, tuple)) else False:
        return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return value


def _safe_read_dataframe(filename: str, raw: bytes) -> pd.DataFrame:
    """Read common public dataset formats without executing uploaded content."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported format. Use CSV, TSV, TXT, JSON, JSONL, XLSX, XLS or Parquet.")
    if ext == ".zip":
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            files = [item for item in archive.infolist()
                     if not item.is_dir() and Path(item.filename).suffix.lower() in SUPPORTED_EXTENSIONS - {".zip"}]
            if not files:
                raise ValueError("ZIP archive contains no supported CSV, JSON, Excel or Parquet file.")
            chosen = sorted(files, key=lambda item: item.file_size, reverse=True)[0]
            if chosen.file_size > MAX_UPLOAD_BYTES:
                raise ValueError("The uncompressed dataset inside the ZIP exceeds the 100 MB limit.")
            raw = archive.read(chosen)
            filename = chosen.filename
        return _safe_read_dataframe(filename, raw)
    stream = io.BytesIO(raw)
    if ext == ".csv":
        try: return pd.read_csv(stream, low_memory=False)
        except UnicodeDecodeError: return pd.read_csv(io.BytesIO(raw), encoding="latin-1", low_memory=False)
    if ext in {".tsv", ".txt"}:
        try: return pd.read_csv(stream, sep="\t", low_memory=False)
        except Exception: return pd.read_csv(io.BytesIO(raw), sep=None, engine="python", low_memory=False)
    if ext in {".jsonl", ".ndjson"}:
        return pd.read_json(stream, lines=True)
    if ext == ".json":
        try:
            data = json.loads(raw.decode("utf-8-sig"))
            if isinstance(data, dict):
                for key in ("data", "records", "items", "rows"):
                    if isinstance(data.get(key), list):
                        data = data[key]; break
            if isinstance(data, dict): data = [data]
            return pd.json_normalize(data)
        except Exception:
            stream.seek(0)
            return pd.read_json(stream, lines=True)
    if ext in {".xlsx", ".xls"}:
        return pd.read_excel(stream)
    if ext in {".parquet", ".pq"}:
        return pd.read_parquet(stream)
    raise ValueError("Could not identify the dataset format.")

def _dataset_profile(df: pd.DataFrame, mapping=None):
    mapping = mapping or infer_columns(df)
    label_col = mapping.get("is_abusive") or mapping.get("user_label")
    labels = {}
    if label_col and label_col in df.columns:
        labels = {str(k): int(v) for k, v in df[label_col].fillna("Missing").astype(str).value_counts().head(30).items()}
    return {
        "row_count": int(len(df)), "column_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "missing_values": {str(k): int(v) for k, v in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "label_column": str(label_col) if label_col else None,
        "label_distribution": labels,
        "suggested_mapping": mapping,
        "graph_ready": bool(len(df) >= 3 and len(df.columns) >= 1),
        "interaction_graph_ready": bool(mapping.get("source_user") and mapping.get("target_user") and mapping.get("source_user") != mapping.get("target_user")),
        "content_available": bool(mapping.get("text")),
        "timestamp_available": bool(mapping.get("timestamp")),
        "note": "The application uses observed source/target columns when available. Otherwise it can build a clearly labelled feature-similarity graph from the available row content and fields. Similarity edges are inferred relationships, not observed user interactions."
    }

def _read_remote_dataset(url: str):
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Enter a valid public http(s) dataset download URL.")
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Local URLs are not allowed.")
    try:
        for info in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError("Private or local network URLs are not allowed.")
    except socket.gaierror as exc:
        raise ValueError("The dataset host could not be resolved.") from exc

    # Kaggle dataset pages require Kaggle credentials; use kagglehub when installed.
    if "kaggle.com" in host and "/datasets/" in parsed.path:
        parts = [p for p in parsed.path.split("/") if p]
        try:
            idx = parts.index("datasets")
            slug = "/".join(parts[idx + 1:idx + 3])
        except (ValueError, IndexError):
            slug = ""
        if not slug:
            raise ValueError("Could not read the Kaggle dataset owner/name from this URL.")
        try:
            import kagglehub
            folder = Path(kagglehub.dataset_download(slug))
            candidates = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS]
            if not candidates:
                raise ValueError("The Kaggle dataset downloaded, but it contains no supported tabular file.")
            chosen = sorted(candidates, key=lambda p: p.stat().st_size, reverse=True)[0]
            if chosen.stat().st_size > MAX_UPLOAD_BYTES:
                raise ValueError("The selected Kaggle file exceeds the 100 MB limit.")
            return chosen.name, chosen.read_bytes()
        except ImportError as exc:
            raise ValueError("For Kaggle dataset pages, install kagglehub (`pip install kagglehub`) and configure Kaggle access. Alternatively paste a direct public file-download URL.") from exc
    request_obj = Request(url, headers={"User-Agent": "GNN-Harassment-Research/1.0"})
    with urlopen(request_obj, timeout=25) as response:
        final_host = urlparse(response.geturl()).hostname or ""
        if final_host != host:
            # Redirects are permitted only after rechecking destination host.
            for info in socket.getaddrinfo(final_host, None):
                ip = ipaddress.ip_address(info[4][0])
                if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                    raise ValueError("The download redirected to a private network address.")
        raw = response.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise ValueError("Dataset exceeds the 100 MB limit.")
        disposition = response.headers.get("Content-Disposition", "")
        match = re.search(r'filename=[\"\']?([^\"\';]+)', disposition, re.I)
        name = match.group(1) if match else Path(urlparse(response.geturl()).path).name
        if not Path(name).suffix:
            content_type = response.headers.get_content_type()
            ext = { "text/csv": ".csv", "application/json": ".json",
                    "application/vnd.apache.parquet": ".parquet" }.get(content_type, "")
            name += ext
        return name or "remote_dataset.csv", raw

def _make_dataset_key(df: pd.DataFrame, name: str, dataset_id=None) -> str:
    """Stable key that keeps local safety cases attached to their source dataset."""
    if dataset_id is not None:
        return f"db:{dataset_id}"
    digest = hashlib.sha256()
    digest.update(str(name).encode("utf-8", errors="replace"))
    try:
        hashed = pd.util.hash_pandas_object(df.astype("string").fillna("<NA>"), index=True)
        digest.update(hashed.values.tobytes())
    except Exception:
        digest.update(df.to_csv(index=True).encode("utf-8", errors="replace"))
    return "file:" + digest.hexdigest()


def _active_safety_records(records, key=None):
    """Return only safety records linked to the currently active dataset."""
    key = key if key is not None else STATE.get("dataset_key")
    if not key:
        return records
    incidents = [x for x in records.get("incidents", []) if x.get("dataset_key") == key]
    ids = {x.get("incident_id") for x in incidents}
    return {
        **records,
        "incidents": incidents,
        "evidence": [x for x in records.get("evidence", []) if x.get("incident_id") in ids],
        "appeals": [x for x in records.get("appeals", []) if x.get("incident_id") in ids],
    }


def _content_review_summary(limit=25):
    """Content-level labelled records for datasets without observed account endpoints."""
    df = STATE.get("df")
    if df is None or STATE.get("dataset_mode") != "feature_similarity_graph":
        return None
    mapping = (STATE.get("dataset_profile") or {}).get("suggested_mapping") or infer_columns(df)
    label_col = mapping.get("is_abusive") or mapping.get("user_label")
    text_col = mapping.get("text")
    if not label_col or label_col not in df.columns:
        return {"available": False, "reason": "No usable classification label column was detected. Content-level safety review is unavailable for this dataset."}
    labels = _binary_target(df[label_col])
    if labels is None:
        return {"available": False, "reason": "The detected label column is not a supported binary classification label."}
    labels = pd.to_numeric(labels, errors="coerce")
    valid = labels.isin([0, 1])
    positive = valid & (labels == 1)
    negative = valid & (labels == 0)
    flagged = []
    for idx in df.index[positive][:limit]:
        row = df.loc[idx]
        record_id = row.get("index", idx + 1)
        body = str(row.get(text_col, "")) if text_col and text_col in df.columns else ""
        flagged.append({"record_id": str(record_id), "label": 1, "text": body[:500]})
    return {
        "available": True, "mode": "content_classification",
        "label_column": str(label_col), "text_column": str(text_col) if text_col else None,
        "total_rows": int(len(df)), "labelled_rows": int(valid.sum()),
        "flagged_count": int(positive.sum()), "non_flagged_count": int(negative.sum()),
        "flagged_records": flagged, "returned_records": len(flagged),
        "note": "These are dataset-labelled content records, not identified user accounts or verified incidents. Similarity-graph links are inferred and do not represent real communication."
    }


def _load_dataframe(df: pd.DataFrame, name: str, is_demo: bool = False, persist: bool = True, mapping=None):
    interactions = validate_interactions(df, mapping=mapping)
    G, nodes = build_graph(interactions)
    table, X, features = node_features(G, interactions, nodes)
    communities = community_analysis(G)
    repeated = repeated_targeting(interactions)
    bursts = temporal_bursts(interactions)
    dataset_id = None
    if persist:
        try:
            dataset_id = save_dataset(name, interactions, is_demo)
        except Exception as exc:
            # Database history is optional for an in-session research prototype.
            app.logger.warning("Dataset loaded in memory; MySQL persistence unavailable: %s", exc)
    dataset_key = _make_dataset_key(df, name, dataset_id)
    STATE.update({
        "df": df, "interactions": interactions, "G": G, "table": table, "X": X,
        "features": features, "communities": communities, "repeated": repeated,
        "bursts": bursts, "models": None, "dataset_name": name,
        "is_demo": is_demo, "dataset_id": dataset_id, "dataset_key": dataset_key, "dataset_mode": "interaction_graph", "graph_metadata": {
            "graph_type": "observed_interaction_graph",
            "graph_description": "Edges represent source-to-target interactions recorded in the uploaded dataset.",
            "note": "Observed account interactions. Interpret labels and graph patterns in the context of the dataset documentation."
        }, "dataset_profile": None,
    })
    return _summary()

def _summary():
    if STATE["G"] is None:
        if STATE.get("df") is not None:
            profile = STATE.get("dataset_profile") or {}
            return {"loaded": True, "dataset_mode": STATE.get("dataset_mode", "profile_only"),
                    "dataset_name": STATE.get("dataset_name"), "dataset_key": STATE.get("dataset_key"), "is_demo": bool(STATE.get("is_demo")),
                    "rows": int(len(STATE["df"])), "users": 0, "directed_edges": 0,
                    "communities": 0, "labelled_interactions": 0, "abusive_interactions": 0,
                    "labelled_users": 0, "repeated_targets": 0, "temporal_bursts": 0,
                    "feature_names": [], "profile": profile,
                    "graph_type": None, "graph_note": profile.get("note")}
        return {"loaded": False}
    G, I, T = STATE["G"], STATE["interactions"], STATE["table"]
    return {
        "loaded": True,
        "dataset_mode": STATE.get("dataset_mode", "interaction_graph"),
        "graph_type": (STATE.get("graph_metadata") or {}).get("graph_type", "observed_interaction_graph"),
        "graph_note": (STATE.get("graph_metadata") or {}).get("note", ""),
        "graph_metadata": (STATE.get("graph_metadata") or {}),
        "graph_sampled": bool((STATE.get("graph_metadata") or {}).get("sampled", False)),
        "dataset_id": STATE["dataset_id"],
        "dataset_key": STATE.get("dataset_key"),
        "dataset_name": STATE["dataset_name"],
        "is_demo": STATE["is_demo"],
        "rows": int(len(STATE.get("df") if STATE.get("df") is not None else I)),
        "users": int(G.number_of_nodes()),
        "directed_edges": int(G.number_of_edges()),
        "communities": int(len(set(STATE["communities"].values()))),
        "labelled_interactions": int(I.is_abusive.notna().sum()),
        "abusive_interactions": int((I.is_abusive == 1).sum()),
        "labelled_users": int(T.label.notna().sum()),
        "repeated_targets": len(STATE["repeated"]),
        "temporal_bursts": len(STATE["bursts"]),
        "feature_names": STATE["features"],
    }

def _require_graph():
    if STATE["G"] is None:
        return jsonify({"error": "Load a dataset first."}), 409
    return None

@app.before_request
def ensure_schema():
    # Attempt database setup once. A MySQL credential/service issue must not
    # turn every page and safety API into a server error.
    if not app.config.get("_db_checked"):
        try:
            init_database()
            app.config["_db_available"] = True
        except Exception as exc:
            app.config["_db_available"] = False
            app.config["_db_error"] = str(exc)
            app.logger.warning("MySQL unavailable; continuing with in-session analysis and local safety storage: %s", exc)
        finally:
            app.config["_db_checked"] = True

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/health")
def health():
    try:
        db = get_db_status()
        return jsonify({"status": "ok", "service": "GNN Harassment Network Analysis", "database": db})
    except Exception as exc:
        return jsonify({
            "status": "degraded",
            "service": "GNN Harassment Network Analysis",
            "database": "unavailable",
            "database_note": "MySQL is unavailable. Current-session graph analysis and local safety records remain available; dataset history will not persist across restarts.",
            "detail": str(exc)
        }), 200


def _inspect_dataframe(df, filename):
    mapping = infer_columns(df)
    token = os.urandom(16).hex()
    PENDING_DATASETS[token] = {"df": df, "filename": filename}
    # Bound in-memory inspection cache.
    while len(PENDING_DATASETS) > 12:
        PENDING_DATASETS.pop(next(iter(PENDING_DATASETS)))
    return {"inspection_id": token, "columns": [str(c) for c in df.columns],
            "preview": df.head(8).fillna("").astype(str).to_dict("records"),
            "profile": _dataset_profile(df, mapping),
            "supported_graph_fields": list(mapping.keys())}

@app.post("/api/dataset/inspect")
def inspect_dataset():
    if "file" not in request.files:
        return jsonify({"error": "Choose a dataset file."}), 400
    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file was selected."}), 400
    raw = file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        return jsonify({"error": "File exceeds the 100 MB upload limit."}), 413
    try:
        df = _safe_read_dataframe(file.filename, raw)
        return jsonify(json_safe(_inspect_dataframe(df, secure_filename(file.filename))))
    except Exception as exc:
        return jsonify({"error": f"Could not inspect dataset: {exc}"}), 400

@app.post("/api/dataset/inspect-url")
def inspect_dataset_url():
    payload = request.get_json(silent=True) or {}
    url = str(payload.get("url", "")).strip()
    if not url:
        return jsonify({"error": "Enter a public dataset URL."}), 400
    try:
        filename, raw = _read_remote_dataset(url)
        df = _safe_read_dataframe(filename, raw)
        result = _inspect_dataframe(df, secure_filename(filename))
        result["source_url"] = url
        return jsonify(json_safe(result))
    except Exception as exc:
        return jsonify({"error": f"Could not import URL: {exc}"}), 400

@app.post("/api/upload")
def upload_dataset():
    payload = request.get_json(silent=True) if request.is_json else None
    payload = payload or request.form
    inspection_id = str(payload.get("inspection_id", "")).strip()
    mapping_raw = payload.get("mapping", "{}")
    try:
        mapping = json.loads(mapping_raw) if isinstance(mapping_raw, str) else mapping_raw
    except Exception:
        mapping = {}
    pending = PENDING_DATASETS.get(inspection_id)
    if pending:
        df, filename = pending["df"], pending["filename"]
    elif "file" in request.files:
        file = request.files["file"]
        raw = file.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            return jsonify({"error": "File exceeds the 100 MB upload limit."}), 413
        filename = secure_filename(file.filename or "dataset.csv")
        try: df = _safe_read_dataframe(filename, raw)
        except Exception as exc: return jsonify({"error": f"Could not read dataset: {exc}"}), 400
    else:
        return jsonify({"error": "Inspect a dataset or upload a file first."}), 400

    suggested = infer_columns(df)
    # Keep automatic mappings for optional columns while allowing the user to
    # explicitly choose only the two graph-defining columns in the UI.
    merged_mapping = dict(suggested)
    if isinstance(mapping, dict):
        for key, value in mapping.items():
            if key in merged_mapping and value not in (None, ""):
                merged_mapping[key] = value
    mapping = {k: (v if v in df.columns else None) for k, v in merged_mapping.items()}
    if (mapping.get("source_user") and mapping.get("target_user")
            and mapping.get("source_user") != mapping.get("target_user")):
        try:
            result = _load_dataframe(df, filename, False, True, mapping=mapping)
            result.update({"column_mapping": mapping, "columns": list(df.columns),
                           "preview": df.head(8).fillna("").astype(str).to_dict("records"),
                           "dataset_mode": "interaction_graph",
                           "profile": _dataset_profile(df, mapping)})
            PENDING_DATASETS.pop(inspection_id, None)
            return jsonify(json_safe(result))
        except Exception as exc:
            # A guessed or incomplete endpoint mapping should not block analysis.
            app.logger.info("Observed interaction mapping was unusable; falling back to feature similarity: %s", exc)

    # No observed account endpoints: construct a row-level feature-similarity graph.
    # The graph is explicitly labelled as inferred similarity, never as real user contact.
    try:
        interactions, G, table, X, features, graph_metadata = build_feature_similarity_graph(df, mapping)
        communities = community_analysis(G)
        profile = _dataset_profile(df, mapping)
        profile["graph_ready"] = True
        profile["graph_type"] = "feature_similarity_graph"
        profile["note"] = graph_metadata["note"]
        STATE.update({
            "df": df, "interactions": interactions, "G": G, "table": table, "X": X,
            "features": features, "communities": communities, "repeated": [], "bursts": [],
            "models": None, "dataset_name": filename, "is_demo": False,
            "dataset_id": None, "dataset_key": _make_dataset_key(df, filename), "dataset_mode": "feature_similarity_graph",
            "graph_metadata": graph_metadata, "dataset_profile": profile
        })
        PENDING_DATASETS.pop(inspection_id, None)
        result = _summary()
        result.update({"column_mapping": mapping, "columns": list(df.columns),
                       "preview": df.head(8).fillna("").astype(str).to_dict("records"),
                       "profile": profile, "graph_metadata": graph_metadata,
                       "message": graph_metadata["note"]})
        return jsonify(json_safe(result))
    except Exception as exc:
        return jsonify({"error": f"Could not construct a graph from this dataset: {exc}. Check that it has at least 3 rows and at least one usable column."}), 400

@app.get("/api/summary")
def summary():
    return jsonify(_summary())

@app.get("/api/graph")
def graph():
    error = _require_graph()
    if error:
        return error
    try:
        limit = max(1, min(int(request.args.get("limit", 500)), 1000))
    except ValueError:
        return jsonify({"error": "limit must be an integer."}), 400
    G, T, C = STATE["G"], STATE["table"], STATE["communities"]
    ordered = sorted(G.nodes(), key=lambda n: T.loc[n, "interaction_volume"], reverse=True)[:limit]
    nodes = []
    for node in ordered:
        row = T.loc[node]
        is_similarity = STATE.get("dataset_mode") == "feature_similarity_graph"
        node_label = None if pd.isna(row.label) else int(row.label)
        nodes.append({
            "id": str(node), "label": str(node), "community": C.get(node, 0),
            "in_degree": int(row.in_degree), "out_degree": int(row.out_degree),
            "abuse_received_rate": (float(node_label) if is_similarity and node_label is not None else (0.0 if is_similarity else float(row.abuse_received_rate))),
            "abuse_sent_rate": (float(node_label) if is_similarity and node_label is not None else (0.0 if is_similarity else float(row.abuse_sent_rate))),
            "pagerank": float(row.pagerank), "volume": float(row.interaction_volume),
            "label_value": node_label,
        })
    allowed = set(ordered)
    edges = [
        {"from": str(u), "to": str(v), "value": (max(1.0, round(float(d["weight"]) * 6, 2)) if STATE.get("dataset_mode") == "feature_similarity_graph" else round(float(d["weight"]), 3)),
         "abusive": int(d["abusive_count"]),
         "label": (f'{float(d["weight"]):.2f} similarity' if STATE.get("dataset_mode") == "feature_similarity_graph" else f'{d["weight"]} interactions')}
        for u, v, d in G.edges(data=True) if u in allowed and v in allowed
    ]
    return jsonify({"nodes": nodes, "edges": edges, "truncated": G.number_of_nodes() > len(ordered)})

@app.get("/api/users")
def users():
    error = _require_graph()
    if error:
        return error
    q = request.args.get("q", "").strip().lower()
    try:
        limit = max(1, min(int(request.args.get("limit", 100)), 500))
    except ValueError:
        return jsonify({"error": "limit must be an integer."}), 400
    table = STATE["table"].copy()
    if q:
        table = table[table.index.to_series().str.lower().str.contains(q, regex=False)]
    table = table.sort_values("interaction_volume", ascending=False).head(limit)
    result = []
    for user_id, row in table.iterrows():
        item = {"user_id": str(user_id), "community": STATE["communities"].get(user_id)}
        item.update({k: (None if pd.isna(v) else float(v)) for k, v in row.items()})
        result.append(item)
    return jsonify(result)

@app.get("/api/communities")
def communities():
    error = _require_graph()
    if error:
        return error
    G, C, T = STATE["G"], STATE["communities"], STATE["table"]
    result = []
    for cid in sorted(set(C.values())):
        members = [node for node, community in C.items() if community == cid]
        subgraph = G.subgraph(members)
        result.append({
            "community": int(cid), "members": len(members),
            "internal_interactions": int(sum(d["weight"] for _, _, d in subgraph.edges(data=True))),
            "top_users": sorted(members, key=lambda n: T.loc[n, "interaction_volume"], reverse=True)[:6],
            "mean_abuse_received": float(T.loc[members, "abuse_received_rate"].mean()),
        })
    return jsonify(result)

@app.get("/api/targets")
def targets():
    error = _require_graph()
    if error:
        return error
    return jsonify({
        "repeated_targeting": json_safe(STATE["repeated"]),
        "temporal_bursts": json_safe(STATE["bursts"]),
        "interpretation": "Flags are evidence-based review candidates, not proof of coordinated abuse.",
    })

@app.post("/api/train")
def train():
    error = _require_graph()
    if error:
        return error
    try:
        epochs = int(request.args.get("epochs", 60))
        if epochs < 5 or epochs > 200:
            return jsonify({"error": "Choose between 5 and 200 epochs."}), 400
        results = train_models(STATE["G"], STATE["table"], STATE["X"], epochs)
        STATE["models"] = results
        if STATE.get("dataset_id") is not None:
            try:
                save_model_run(STATE["dataset_id"], results)
            except Exception as exc:
                app.logger.warning("Model results are available for this session but could not be saved to MySQL: %s", exc)
        return jsonify(json_safe(results))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400

@app.get("/api/explain/<path:user_id>")
def explain(user_id):
    error = _require_graph()
    if error:
        return error
    if STATE.get("dataset_mode") == "feature_similarity_graph":
        G, table = STATE["G"], STATE["table"]
        if user_id not in G:
            return jsonify({"error": "Record not found in the current graph."}), 404
        row = table.loc[user_id]
        incoming = sorted(G.in_edges(user_id, data=True), key=lambda x: x[2]["weight"], reverse=True)[:5]
        outgoing = sorted(G.out_edges(user_id, data=True), key=lambda x: x[2]["weight"], reverse=True)[:5]
        label_value = None if pd.isna(row.label) else int(row.label)
        return jsonify({"user_id": user_id, "community": STATE["communities"].get(user_id),
                        "features": {"in_degree": int(row.in_degree), "out_degree": int(row.out_degree), "pagerank": float(row.pagerank)},
                        "evidence": [f"Record label: {label_value if label_value is not None else 'not available'}.",
                                     "Connections represent feature similarity, not observed contact or coordinated behaviour."],
                        "incoming": [{"user": str(u), "weight": round(float(d["weight"]), 3), "abusive_count": 0} for u, _, d in incoming],
                        "outgoing": [{"user": str(v), "weight": round(float(d["weight"]), 3), "abusive_count": 0} for _, v, d in outgoing],
                        "disclaimer": (STATE.get("graph_metadata") or {}).get("note", "Similarity edges are inferred."),
                        "graph_type": "feature_similarity_graph"})
    return jsonify(json_safe(explain_user(
        user_id, STATE["G"], STATE["table"], STATE["communities"], STATE["repeated"]
    )))

@app.get("/api/report")
def report():
    error = _require_graph()
    if error:
        return error
    payload = {
        "project": "GNN-Based Harassment Network Analysis",
        "dataset": _summary(),
        "models": STATE["models"],
        "communities": communities().get_json() if STATE["G"] is not None else [],
        "targets": targets().get_json() if STATE["G"] is not None else {},
        "limitations": [
            "Dataset schema, labels and licence must be validated against source documentation.",
            "Community density and centrality do not establish abusive intent.",
            "Human review is required before moderation decisions.",
            "Random node split is a prototype protocol; graph-aware and temporal leakage checks are required.",
        ],
    }
    return Response(
        json.dumps(json_safe(payload), indent=2),
        mimetype="application/json",
        headers={"Content-Disposition": "attachment; filename=gnn_analysis_report.json"},
    )



# ---------------- Safety, protection and incident-response workflow ----------------

def _campaign_candidates():
    """Create review candidates only from observed account-interaction data."""
    if STATE["G"] is None or STATE.get("dataset_mode") != "interaction_graph":
        return []
    interactions = STATE["interactions"]
    table = STATE["table"]
    candidates = []
    repeated = STATE.get("repeated") or []
    for item in repeated:
        target = str(item.get("target_user"))
        abusive_rows = interactions.loc[
            (interactions["target_user"].astype(str) == target) &
            (interactions["is_abusive"] == 1)
        ].copy()
        sources = sorted(set(abusive_rows["source_user"].astype(str).tolist()))
        if len(sources) < 2:
            continue
        campaign_key = target + "|" + "|".join(sources[:30])
        import hashlib
        campaign_id = "CMP-" + hashlib.sha256(campaign_key.encode("utf-8")).hexdigest()[:8].upper()
        abusive_count = int(item.get("abusive_interactions", 0))
        distinct_sources = int(item.get("distinct_sources", len(sources)))
        total = int(item.get("all_interactions", abusive_count) or abusive_count)
        rate = float(item.get("abuse_rate", 0) or 0)
        indicators = [
            {"name": "Distinct accounts with labelled abusive interactions", "value": distinct_sources},
            {"name": "Labelled abusive interactions", "value": abusive_count},
            {"name": "Abusive share of labelled interactions", "value": round(rate * 100, 1), "unit": "%"},
        ]
        timestamps = interactions.loc[
            (interactions["target_user"].astype(str) == target) &
            (interactions["is_abusive"] == 1), "timestamp"
        ].dropna()
        if len(timestamps):
            first_seen, last_seen = timestamps.min(), timestamps.max()
        else:
            first_seen = last_seen = None
        source_details = []
        all_incoming = interactions.loc[interactions["target_user"].astype(str) == target]
        for source, group in abusive_rows.groupby(abusive_rows["source_user"].astype(str)):
            source_details.append({
                "account_id": str(source),
                "abusive_interactions": int(len(group)),
                "total_interactions": int((all_incoming["source_user"].astype(str) == str(source)).sum()),
            })
        source_details.sort(key=lambda x: (-x["abusive_interactions"], x["account_id"]))
        candidates.append({
            "campaign_id": campaign_id, "target_user": target,
            "participating_users": sources[:100], "source_details": source_details[:100],
            "participants": distinct_sources,
            "abusive_interactions": abusive_count, "total_labelled_interactions": total,
            "abuse_rate": rate, "first_seen": first_seen.isoformat() if first_seen is not None else None,
            "last_seen": last_seen.isoformat() if last_seen is not None else None,
            "indicators": indicators,
            "summary": "Multiple accounts have labelled abusive interactions with the same target. This is a review candidate, not proof of coordination or intent."
        })
    return sorted(candidates, key=lambda x: (x["participants"], x["abusive_interactions"]), reverse=True)

def _protection_plan(target):
    if STATE["G"] is None or STATE.get("dataset_mode") != "interaction_graph" or target not in STATE["G"]:
        return None
    interactions = STATE["interactions"]
    incoming = interactions[interactions["target_user"].astype(str) == str(target)].copy()
    labelled = incoming[incoming["is_abusive"].isin([0, 1])]
    abusive = labelled[labelled["is_abusive"] == 1]
    total_labelled = int(len(labelled))
    abusive_total = int(len(abusive))
    source_rows = []
    if not abusive.empty:
        counts = abusive.groupby(abusive["source_user"].astype(str)).size().sort_values(ascending=False)
        for source, count in counts.items():
            total_from_source = int((incoming["source_user"].astype(str) == str(source)).sum())
            if int(count) >= 3:
                recommendation = "Review evidence; consider block or platform report"
                priority = "High"
            elif int(count) == 2:
                recommendation = "Review and consider muting or restricting"
                priority = "Medium"
            else:
                recommendation = "Preserve evidence and monitor for repetition"
                priority = "Review"
            source_rows.append({
                "account_id": str(source),
                "abusive_interactions": int(count),
                "total_interactions": total_from_source,
                "recommendation": recommendation,
                "priority": priority,
            })
    source_rows.sort(key=lambda x: (-x["abusive_interactions"], x["account_id"]))
    actions = [
        {"category": "Evidence", "action": "Preserve the relevant posts, message links and timestamps.",
         "reason": f"{abusive_total} labelled abusive incoming interactions are present in the uploaded data."},
        {"category": "Privacy", "action": "Review who can comment, send messages or contact this account.",
         "reason": "Restricting unknown contacts may reduce unwanted interactions while the case is reviewed."},
        {"category": "Account security", "action": "Use a unique password, enable two-factor authentication and review active sessions.",
         "reason": "These are general account-security precautions, not evidence that the account was compromised."},
    ]
    if source_rows:
        actions.insert(0, {"category": "Accounts", "action": "Review the listed accounts individually before deciding whether to block, mute or report.",
            "reason": f"{len(source_rows)} distinct accounts have at least one labelled abusive interaction with this target."})
    return {
        "target_user": str(target),
        "incoming_accounts": int(incoming["source_user"].nunique()),
        "abusive_interactions": abusive_total,
        "labelled_incoming_interactions": total_labelled,
        "abuse_received_rate": float(abusive_total / total_labelled) if total_labelled else 0.0,
        "repeated_targeting": bool(len(source_rows) >= 2),
        "suspicious_accounts": source_rows,
        "actions": actions,
        "disclaimer": "These are dataset-based review indicators, not proof of intent or a finding of guilt. This prototype cannot change settings on external social-media accounts.",
    }

@app.get("/api/safety/overview")
def safety_overview():
    records = _active_safety_records(safety_store.snapshot())
    campaigns = _campaign_candidates()
    return jsonify({
        "campaign_candidates": len(campaigns),
        "incidents": len(records["incidents"]),
        "open_incidents": sum(x["status"] != "Resolved" for x in records["incidents"]),
        "evidence_items": len(records["evidence"]),
        "appeals": len(records["appeals"]),
        "overturned_appeals": sum(x["status"] == "Overturned" for x in records["appeals"]),
        "dataset_loaded": STATE["G"] is not None,
        "dataset_is_synthetic": bool(STATE.get("is_demo")),
        "notice": "Counts describe this local prototype's loaded dataset and workflow records. They are not live social-platform enforcement statistics."
    })

@app.get("/api/safety/content-review")
def safety_content_review():
    result = _content_review_summary()
    if result is None:
        return jsonify({"available": False, "reason": "The active dataset is an observed interaction dataset. Use account-level Safety & Protection analysis."})
    return jsonify(json_safe(result))


@app.get("/api/safety/campaigns")
def safety_campaigns():
    return jsonify(_campaign_candidates())

@app.get("/api/safety/protection/<path:target_user>")
def safety_protection(target_user):
    result = _protection_plan(target_user)
    if result is None:
        return jsonify({"error": "Load a dataset and select an account present in its graph."}), 404
    return jsonify(result)


@app.get("/api/safety/timeline/<path:target_user>")
def safety_timeline(target_user):
    if STATE["interactions"] is None:
        return jsonify({"error": "Load an interaction dataset first."}), 409
    frame = STATE["interactions"]
    frame = frame[(frame["target_user"].astype(str) == str(target_user))].copy()
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    if frame.empty:
        return jsonify({"target_user": target_user, "events": [],
                         "message": "No usable timestamps are available for this target."})
    frame["period"] = frame["timestamp"].dt.strftime("%Y-%m-%d")
    grouped = frame.groupby("period").agg(
        interactions=("source_user", "size"),
        distinct_accounts=("source_user", "nunique"),
        labelled=("is_abusive", "count"),
        labelled_abusive=("is_abusive", lambda x: int((x == 1).sum()))
    ).reset_index()
    return jsonify({"target_user": target_user, "events": json_safe(grouped.to_dict("records")),
                    "note": "Timeline groups observed records by UTC calendar date; it is descriptive, not causal."})

@app.post("/api/safety/simulate")
def safety_simulate():
    payload = request.get_json(silent=True) or {}
    try:
        added_sources = max(0, min(int(payload.get("added_sources", 3)), 100))
        interactions_each = max(1, min(int(payload.get("interactions_each", 2)), 1000))
    except (TypeError, ValueError):
        return jsonify({"error": "Simulation values must be integers."}), 400
    target = str(payload.get("target_user", "SIMULATED_TARGET"))[:191]
    current = _campaign_candidates()
    existing = next((x for x in current if x["target_user"] == target), None)
    baseline_sources = existing["participants"] if existing else 0
    baseline_abusive = existing["abusive_interactions"] if existing else 0
    # Transparent scenario arithmetic; these are not model predictions.
    simulated_sources = baseline_sources + added_sources
    simulated_interactions = baseline_abusive + added_sources * interactions_each
    return jsonify({
        "scenario_only": True, "target_user": target,
        "baseline": {"distinct_sources": baseline_sources, "labelled_abusive_interactions": baseline_abusive},
        "scenario": {"distinct_sources": simulated_sources, "labelled_abusive_interactions": simulated_interactions},
        "change": {"additional_sources": added_sources,
                   "additional_interactions": added_sources * interactions_each},
        "method": "Scenario arithmetic adds the specified number of synthetic sources and interactions to the selected target's observed campaign counts. It does not rerun a GNN or predict real-world outcomes.",
    })

@app.get("/api/safety/evidence/<path:stored_name>/download")
def safety_download_evidence(stored_name):
    records = safety_store.snapshot()["evidence"]
    if not any(x["stored_name"] == stored_name for x in records):
        return jsonify({"error": "Evidence file not found."}), 404
    return send_from_directory(str(safety_store.UPLOADS), stored_name, as_attachment=True)

@app.get("/api/safety/incidents")
def safety_incidents():
    return jsonify(_active_safety_records(safety_store.snapshot())["incidents"])

@app.post("/api/safety/incidents")
def safety_create_incident():
    payload = request.get_json(silent=True) or {}
    target = str(payload.get("target_user", "")).strip()
    if not target:
        return jsonify({"error": "target_user is required."}), 400
    payload = dict(payload)
    payload["dataset_key"] = STATE.get("dataset_key")
    payload["dataset_name"] = STATE.get("dataset_name")
    payload["dataset_mode"] = STATE.get("dataset_mode")
    incident = safety_store.create_incident(payload)
    return jsonify(incident), 201

@app.patch("/api/safety/incidents/<incident_id>")
def safety_update_incident(incident_id):
    payload = request.get_json(silent=True) or {}
    try:
        item = safety_store.update_incident(incident_id, payload)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if item is None:
        return jsonify({"error": "Incident not found."}), 404
    return jsonify(item)

@app.get("/api/safety/evidence")
def safety_evidence():
    return jsonify(_active_safety_records(safety_store.snapshot())["evidence"])

@app.post("/api/safety/evidence")
def safety_add_evidence():
    incident_id = request.form.get("incident_id", "").strip()
    file = request.files.get("file")
    if not incident_id or file is None or not file.filename:
        return jsonify({"error": "incident_id and an evidence file are required."}), 400
    content = file.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        return jsonify({"error": "Evidence file exceeds the 10 MB limit."}), 413
    try:
        item = safety_store.add_evidence(incident_id, file.filename, content,
                                         request.form.get("description", ""))
        return jsonify(item), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

@app.get("/api/safety/appeals")
def safety_appeals():
    return jsonify(_active_safety_records(safety_store.snapshot())["appeals"])

@app.post("/api/safety/appeals")
def safety_submit_appeal():
    try:
        item = safety_store.create_appeal(request.get_json(silent=True) or {})
        return jsonify(item), 201
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

@app.patch("/api/safety/appeals/<appeal_id>")
def safety_review_appeal(appeal_id):
    payload = request.get_json(silent=True) or {}
    try:
        item = safety_store.review_appeal(appeal_id, payload.get("status", ""),
                                          payload.get("review_note", ""))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    if item is None:
        return jsonify({"error": "Appeal not found."}), 404
    return jsonify(item)

@app.get("/api/safety/audit")
def safety_audit():
    return jsonify(safety_store.snapshot()["audit"])


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "Upload exceeds the configured 30 MB limit."}), 413

@app.errorhandler(500)
def internal_error(error):
    # Keep the browser message concise; preserve the full traceback in the terminal.
    app.logger.exception(
        "Unhandled request error: %s %s",
        request.method,
        request.path,
        exc_info=error if isinstance(error, BaseException) else None,
    )
    return jsonify({
        "error": "This request could not be completed. Please retry; technical details are in the server terminal.",
        "endpoint": request.path,
    }), 500

def restore_latest_dataset():
    """Restore the latest persisted dataset after a server restart, if MySQL is configured."""
    try:
        record = load_latest_dataset()
        if record is not None:
            name, rows, dataset_id, is_demo = record
            df = pd.DataFrame(rows)
            _load_dataframe(df, name, is_demo, persist=False)
            STATE["dataset_id"] = dataset_id
            STATE["dataset_key"] = _make_dataset_key(df, name, dataset_id)
    except Exception as exc:
        app.logger.warning("Could not restore previous dataset: %s", exc)

if __name__ == "__main__":
    # MySQL stores durable dataset/model history, but it is not required to
    # start the local research prototype or use its in-session analysis.
    try:
        init_database()
        app.config["_db_checked"] = True
        app.config["_db_available"] = True
        restore_latest_dataset()
    except Exception as exc:
        app.config["_db_checked"] = True
        app.config["_db_available"] = False
        app.config["_db_error"] = str(exc)
        app.logger.warning(
            "Starting without MySQL. Dataset history and model-run persistence are disabled until MySQL is configured: %s",
            exc
        )
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=os.getenv("FLASK_DEBUG", "0") == "1")
