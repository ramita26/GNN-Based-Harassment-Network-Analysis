# GNN-Based Harassment Network Analysis

A Flask-based research prototype for analysing directed user interactions with graph analytics and GNN architectures, and for organising a human-reviewed safety response workflow.

## Included modules

### Network analysis
- CSV interaction dataset upload and validation.
- Directed user interaction graph construction.
- Louvain community detection (with NetworkX fallback).
- Repeated-targeting analysis and timestamped interaction bursts.
- Account-level network features and evidence summaries.
- GCN, GAT, GraphSAGE and Random Forest comparison.
- Interactive graph visualisation and model metric charts.

### Safety & response workflow
- Dataset-aware safety records: incidents and their evidence are displayed only for the currently active dataset.
- Content-level review summaries for labelled text datasets without real account endpoints.
- Campaign candidate fingerprints derived from labelled repeated-targeting patterns.
- Data-informed account protection recommendations.
- UTC-date campaign timeline when usable timestamps exist.
- What-if scenario calculator using transparent synthetic count arithmetic.
- Incident register and status tracking.
- Evidence file upload, SHA-256 hash recording and download.
- Moderation recommendation records marked as pending human review.
- Appeal submission and review outcomes.
- Audit events for incident/evidence/appeal workflow changes.
- Victim-support guidance and a browser-session safety checklist.

## Project structure

```text
GNN_project/
├── app.py
├── analysis.py
├── database.py
├── safety_store.py
├── requirements.txt
├── .env.example
├── README.md
├── database/
│   └── schema.sql
├── templates/
│   └── index.html
├── static/
│   ├── app.js
│   └── style.css
├── tests/
│   └── test_safety_store.py
└── data/
    ├── safety_records.json       # created when workflow records are saved
    └── evidence/                 # uploaded evidence files
```

## Requirements

- Python 3.10 or newer (use a version compatible with your installed PyTorch build).
- MySQL Server.
- Packages listed in `requirements.txt`.
- A CPU-compatible PyTorch installation is sufficient for the included compact GNN prototype.

## Run on Windows (PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` with your local MySQL configuration:

```ini
DB_HOST=127.0.0.1
DB_PORT=3306
DB_USER=root
DB_PASSWORD=your_mysql_password
DB_NAME=gnn_harassment
PORT=5000
FLASK_DEBUG=0
```

Ensure MySQL is running, then:

```powershell
python app.py
```

Open http://127.0.0.1:5000.

The application creates the configured database and tables at startup if the MySQL account has permission. Otherwise, create the database using `database/schema.sql` and grant table permissions.

## Flexible dataset handling and graph construction

The upload pipeline supports CSV, TSV, TXT, JSON, JSONL, XLSX, XLS and Parquet files (up to the configured upload limit). It does not require every dataset to share the same column names.

The application chooses one of two graph modes:

1. **Observed interaction graph** — used when real source and target account/entity columns are available. Edges represent recorded relationships in the source data.
2. **Feature-similarity graph** — used when source/target endpoints are absent. Each sampled row becomes a record node; edges connect records that are similar across the available non-label columns using TF-IDF and nearest-neighbour similarity. Compact text features are added to the GNN inputs.

For large datasets, the full table is inspected, while graph construction uses a deterministic sample of up to 1,000 rows to keep browser visualisation and GNN training responsive. The sample cap is defined in `analysis.py` in `build_feature_similarity_graph`.

### Label handling

- Recognised binary labels are mapped to 0/1 for supervised node classification.
- Common cyberbullying datasets with a `not_cyberbullying` class are converted to a binary safe/bullying target for this project.
- If no reliable binary label is available, the GNN uses self-supervised link prediction. Its scores describe link reconstruction, not abuse probability.
- Unknown multiclass labels are not silently converted into an abuse label.

**Research limitation:** feature-similarity edges are inferred from data attributes. They do not prove that two accounts contacted each other, targeted the same person, or coordinated harassment. Only observed interaction data can support those claims and the related safety/incident workflows. For feature-similarity datasets with binary labels, Safety & Protection displays labelled content records and class counts. It does not fabricate account identities or repeated-targeting cases. Account-specific protection and campaign creation remain available only for observed interaction datasets with genuine source and target fields.

## Run on Windows (PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
python app.py
```

Open http://127.0.0.1:5000. MySQL is optional for in-session analysis; dataset history may not persist if the database is unavailable. If using MySQL, edit `.env` with your local credentials. Never commit `.env` or share it with a public repository.

## Safety workflow usage

1. Upload a dataset with valid source/target user identifiers and, for campaign candidates, labelled abusive interactions.
2. Open **Safety & Protection**.
3. Inspect campaign candidates and their evidence indicators.
4. Generate a target protection checklist.
5. View a campaign timeline if timestamps are available.
6. Create an incident from a campaign candidate.
7. Add supporting files in **Evidence**.
8. Record protection recommendations and moderation recommendations in the incident register.
9. Submit and review appeals in **Appeals**.
10. Track incident status and audit events through the APIs.

The evidence locker stores files locally under `data/evidence`. The associated JSON record stores a SHA-256 digest, upload time, filename and incident link. Each incident is tagged with the active dataset key, name and analysis mode; incident, evidence and appeal lists are filtered to the currently loaded dataset so records from an earlier upload are not shown as if they belong to the new one.

## API endpoints added

- `GET /api/safety/overview`
- `GET /api/safety/campaigns`
- `GET /api/safety/content-review`
- `GET /api/safety/protection/<target_user>`
- `GET /api/safety/timeline/<target_user>`
- `POST /api/safety/simulate`
- `GET, POST /api/safety/incidents`
- `PATCH /api/safety/incidents/<incident_id>`
- `GET, POST /api/safety/evidence`
- `GET /api/safety/evidence/<stored_name>/download`
- `GET, POST /api/safety/appeals`
- `PATCH /api/safety/appeals/<appeal_id>`
- `GET /api/safety/audit`

## Tests

Run the safety workflow unit tests:

```powershell
python -m unittest discover -s tests -v
```

Check syntax:

```powershell
python -m py_compile app.py analysis.py database.py safety_store.py
```

## Important research, safety and deployment limitations

- A campaign candidate is a pattern for review, not proof of coordination, intent or guilt.
- Campaign fingerprints are derived from labelled repeated-targeting interactions. If abuse labels are missing, the system cannot generate these labelled campaign candidates.
- Protection recommendations are advisory. This application does not change settings on external social-media accounts.
- Moderation actions are recorded as recommendations pending authorised human review. The application does not suspend, block or punish external accounts.
- Appeals and incident records are local prototype workflow data, not an authenticated production case-management service.
- Evidence files are stored locally. Production deployment requires authentication, role-based access, encryption at rest, secure backups, retention controls, malware scanning, and legal/privacy review.
- The SHA-256 digest helps detect whether a stored file has changed after upload; it does not prove who created the file or that the original content is authentic.
- The what-if simulator performs transparent scenario arithmetic. It does not rerun the GNN or establish real-world intervention effectiveness.
- Model evaluation in the existing prototype uses a random labelled-node split. Graph-aware and temporal leakage checks, repeated runs, calibration, and independent validation should be completed before making research performance claims.
- GNN scores must not be interpreted as probabilities of guilt or future harm.
- Synthetic demonstration data must always be labelled as synthetic and must not be mixed with real dataset results.

## Research positioning

The system's intended workflow is:

**Detect → Investigate → Protect → Prevent → Preserve Evidence → Moderate → Appeal → Resolve**

The contribution is the integration of interaction-network analysis with a structured, human-reviewed safety response workflow.


## Flexible dataset import

The Dataset Lab accepts CSV, TSV/TXT, JSON, JSONL/NDJSON, Excel (`.xlsx`, `.xls`), Parquet (`.parquet`, `.pq`) and ZIP archives containing one of these tabular formats up to 100 MB. It inspects the schema first, suggests likely column mappings, and lets the user confirm or change them before analysis.

### Import from Kaggle or other public sources

- Download a dataset from Kaggle or another site and upload the supported file.
- For a public direct-download URL, paste the URL into Dataset Lab.
- Kaggle dataset page URLs are supported through `kagglehub`; Kaggle authentication/permissions may be required. Configure Kaggle access according to Kaggle's official instructions.
- Websites requiring login, accepting terms, or using interactive download flows must be handled by downloading the dataset manually and uploading it. The application does not bypass access controls.

### Column mapping and analysis modes

The importer suggests mappings for source account, target account, text, abusive label, account label, timestamp, interaction type and report count. Column names may differ; use the mapping selectors to connect the correct fields.

- **Interaction graph mode:** requires genuine source-user and target-user relationship columns. This enables graph construction, network analytics, community detection and supported GNN experiments.
- **Profile-only mode:** datasets without relationship columns can still be inspected for row/column counts, missing values, duplicates, previews and label distributions. The system does not invent edges or claim GNN network analysis for content-only or unrelated tabular datasets.

A generic dataset cannot automatically support every project module. The analysis available depends on the actual fields, labels, data quality and provenance.

## Interface update — December 2026

The navigation has been restored as a fixed left sidebar. On desktop, use the menu button in the top bar to collapse or expand it. On screens narrower than 900px, use the menu button to open the off-canvas sidebar; click the shaded backdrop or choose a page to close it.

The visual design has been refreshed to use a restrained light workspace, clearer typography, simpler surfaces, softer borders, and less decorative/glowing styling. The goal is to make the application read like a practical research and moderation tool rather than a synthetic sci-fi dashboard.

The update changes presentation and navigation only; it does not replace the dataset pipeline, graph algorithms, model implementations, or safety workflows.

## Final interface refinement

The latest stylesheet pass improves contrast and alignment across the interaction chart, system architecture, community cards, dataset notices, forms and notifications. Some explanatory copy was shortened. The 500-error handler now records the request path and traceback in the server terminal while returning a concise message to the browser. This helps diagnose intermittent API failures without displaying a long technical error to end users.

The project was syntax-checked and its automated test suite passed (4 tests). A live browser session and the user's local MySQL instance still need to be checked after extraction.

## Interface cleanup

The latest update removes the redundant dataset-intake banner, upload helper paragraph, schema mapping footnote, sidebar privacy card and footer label, workspace/local badge, analysis-environment badge, and WORKSPACE breadcrumb. Dataset upload, URL import, schema inspection, and column mapping controls remain in place.

## Interface design update

The latest design uses a restrained academic visual style: warm neutral backgrounds, charcoal text, muted olive accents, system fonts, flatter panels and less decorative artwork. The overview illustration and remote display-font dependency have been removed. Core dataset, graph, model and safety workflows remain unchanged.

## Sample dataset

`sample_harassment_network.csv` is a fictional 48-row interaction dataset for testing the import and analysis workflow. It contains source and target accounts, message text, binary abuse labels (1 = labelled abusive, 0 = labelled non-abusive), timestamps, interaction types, and an optional account label. The repeated interactions toward `victim_01` are deliberately synthetic and are included only to demonstrate how network-level targeting patterns can appear in the interface. Do not present the sample as real-world evidence or as a model-performance benchmark.

## Updated navigation

The sidebar is organised around the project's main research workflow: Dataset Lab, Network Explorer, GNN Models, Communities, Accounts and Model Evaluation. The safety workflow is consolidated into three pages: Safety & Protection (including victim-support guidance), Incident Management (including evidence upload and records), and Review & Appeals (including moderation and appeal handling).

Evidence and appeal forms now select from existing incident records rather than requiring the incident ID to be typed manually. Model training remains on GNN Models; the evaluation charts and confusion matrices are on Model Evaluation.

## Latest interface and workflow update

Model Evaluation is now part of GNN Models; there is no separate sidebar page. Train the models first, then review the performance chart, train/test split and confusion matrices in the same page.

The sidebar is wider and page body text, form controls and table text have been increased for readability.

### MySQL availability

MySQL is used for persistent dataset history and model-run records. If MySQL is unavailable or `.env` credentials are incorrect, the application now continues with in-session graph analysis and local safety workflow storage instead of failing every request. In that degraded mode, uploaded datasets and trained model results are not retained after a server restart. Configure a working MySQL connection for persistent history.


## Final consolidated update (Steps 1–4)

- Removed the How it works navigation item and page.
- Increased sidebar width horizontally while retaining viewport height.
- Removed the Dataset Lab detection banner and suggested-fields summary; automatic column suggestions and manual mapping remain.
- Kept model evaluation within GNN Models.
- Improved account-label parsing, training validation messages, and bundled sample data.
- Model inputs exclude abuse rates computed directly from ground-truth interaction labels to avoid label leakage. The rates remain available for descriptive analysis.
- Simplified Safety & Protection, Incident Management, and Review & Appeals; incident creation, evidence uploads, review recommendations and appeals share the same local workflow.
- Fixed incident records rendering and made MySQL initialization optional for local startup.

### Bundled sample data
`sample_harassment_network.csv` contains 104 interaction records, 24 accounts, and 24 account labels across both classes (10 abusive, 14 non-abusive). It is synthetic demonstration data, not a real-world benchmark. Upload it in Dataset Lab, confirm the suggested mapping, then train the four models from GNN Models.

### Safety workflow boundary
Incident, evidence and appeal records are stored locally in the project. They are not automatically transmitted to external authorities or social platforms. Human review is required; model flags do not establish guilt.


## Dataset mapping and GNN learning modes

### Dataset Lab
The mapping form now asks the user to select only:
- Source / initiating account
- Target / receiving account

These two columns are sufficient to build the directed interaction graph. The server automatically detects other supported columns (message text, interaction labels, account labels, timestamps, interaction type and report count) and retains them when present. Missing optional columns are not fabricated.

### GNN Models
The training endpoint automatically selects one of two modes:

1. **Supervised account classification** — used only when at least 8 account-level labels are present, both classes are represented, and each class has enough examples for a stratified split. GCN, GAT, GraphSAGE and Random Forest are compared.
2. **Self-supervised graph learning** — used when sufficient account labels are unavailable. GCN, GAT and GraphSAGE learn node representations through held-out directed-link prediction. Random Forest is marked as not applicable because it requires ground-truth account labels.

In self-supervised mode, link-prediction metrics measure reconstruction of held-out observed links versus sampled unobserved links. Structural review candidates are ranked by the average reconstruction residual on observed incident links. These are network-structure cues only; they are not abuse probabilities or proof of harassment.

The unsupervised evaluation splits unique directed edges into training and held-out sets, builds message-passing inputs from training edges only, and samples negative directed pairs that are not observed in the source graph.


## Safety & Response workflow (latest update)

- **Safety & Protection** lists target accounts identified from labelled incoming interactions, shows the contributing source accounts and their observed abusive/total interaction counts, and provides evidence-based recommendations. It does not block, mute, or report external accounts.
- **Incident Management** creates a case from a detected target, preserves the account-level interaction evidence and indicators, tracks a simple case status, and stores uploaded evidence with a SHA-256 integrity reference.
- **Review & Appeals** is a separate human-review queue. Reviewers can examine account details and linked evidence, enter a note, and record a decision. Appeals are submitted and reviewed in a separate list with an explanatory reviewer note.
- These are local prototype records, not reports sent to authorities or social-media platforms. GNN indicators are not findings of guilt.
