"""Graph construction, interpretable graph features and compact PyTorch GNN implementations."""
from __future__ import annotations
from dataclasses import dataclass
import math, re, time
import numpy as np
import pandas as pd
import networkx as nx
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

torch.manual_seed(17)
np.random.seed(17)

ALIASES = {
    "source_user": ["source_user","src_user","author_id","user_id","userid","user","author","from_user","source","sender_id","actor_id","actor","from_account","retweeter_id","commenter_id","reply_author_id"],
    "target_user": ["target_user","dst_user","reply_to_user_id","in_reply_to_user_id","mentioned_user_id","mentioned_user","retweeted_user_id","retweeted_status_user_id","to_user","target","target_id","recipient_id","recipient","receiver","to_account","receiver_id","parent_user_id"],
    "text": ["text","comment","tweet","tweet_text","content","body","post_text","comment_text","message","description","review","title"],
    "is_abusive": ["is_abusive","abusive","harassment","label","oh_label","cyberbullying","cyberbullying_type","toxicity","toxic_label","class"],
    "timestamp": ["timestamp","created_at","date","time"],
    "interaction_type": ["interaction_type","type","action"],
    "user_label": ["user_label","source_user_label","hateful","user_class","account_label","user_type"],
    "report_count": ["report_count","reports","report_total","number_of_reports"]
}

def infer_columns(df: pd.DataFrame):
    """Infer common interaction, text and label fields without requiring a fixed schema."""
    lower = {str(c).strip().lower(): c for c in df.columns}
    result = {k: next((lower[a] for a in vals if a in lower), None) for k, vals in ALIASES.items()}
    if result.get("text") is None:
        result["text"] = next((c for c in df.columns if any(t in str(c).lower() for t in ("text", "tweet", "comment", "message", "content", "post", "review", "description"))), None)
    if result.get("is_abusive") is None:
        result["is_abusive"] = next((c for c in df.columns if any(t in str(c).lower() for t in ("label", "class", "category", "toxicity", "abuse", "harass", "cyberbully", "target")) and c not in (result.get("source_user"), result.get("target_user"))), None)
    if result.get("user_label") is None:
        result["user_label"] = result.get("is_abusive")
    return result


def _binary_target(series):
    """Convert a recognisable binary or harassment label into 0/1; unknown multiclass labels stay unlabelled."""
    if series is None:
        return None
    values = series.dropna()
    if values.empty:
        return None
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        unique = sorted(pd.unique(numeric))
        if len(unique) == 2:
            return series.map({unique[0]: 0, unique[1]: 1}).astype(float)
        if set(unique).issubset({0, 1}):
            return pd.to_numeric(series, errors="coerce").astype(float)
        return None
    text = series.astype("string").str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True)
    unique = set(text.dropna().unique())
    safe_tokens = {"0", "false", "no", "normal", "safe", "clean", "benign", "non_abusive", "not_abusive", "non_cyberbullying", "not_cyberbullying", "neither"}
    positive_tokens = {"1", "true", "yes", "flagged", "harasser", "abusive", "harassment", "hate", "hateful", "toxic", "offensive", "aggression", "cyberbullying", "bullying"}
    if unique and unique.issubset(safe_tokens | positive_tokens):
        return text.map(lambda v: 0.0 if v in safe_tokens else (1.0 if v in positive_tokens else np.nan))
    # Common cyberbullying corpora use one safe class and several bullying categories.
    safe = {v for v in unique if any(token in v for token in ("non_cyber", "not_cyber", "non_bully", "not_bully", "non_abus", "not_abus", "neutral", "neither"))}
    if safe and len(unique) > 1:
        return text.map(lambda v: 0.0 if v in safe else (1.0 if pd.notna(v) else np.nan))
    if len(unique) == 2:
        ordered = sorted(unique)
        return text.map({ordered[0]: 0.0, ordered[1]: 1.0})
    return None


def build_feature_similarity_graph(df: pd.DataFrame, mapping=None, max_nodes=1000, neighbors=5):
    """Build an explicitly inferred row-similarity graph for datasets without real endpoints.

    Rows become record nodes. Edges connect nearest records in a TF-IDF representation
    of available non-label fields. The graph is not evidence of real user interactions.
    """
    if df is None or len(df) < 3:
        raise ValueError("At least 3 dataset rows are required to construct a feature-similarity graph.")
    mapping = mapping or infer_columns(df)
    label_col = mapping.get("user_label") or mapping.get("is_abusive")
    if label_col not in df.columns:
        label_col = None
    # Exclude likely outcome/label columns from similarity features to prevent label leakage.
    excluded = {str(label_col).lower()} if label_col else set()
    excluded.update(str(c).lower() for c in df.columns if any(t in str(c).lower() for t in ("label", "class", "outcome", "target")) and c not in (mapping.get("source_user"), mapping.get("target_user")))
    feature_cols = [c for c in df.columns if str(c).lower() not in excluded and not str(c).lower().startswith("unnamed") and str(c).lower() not in {"index", "id", "row_id"}]
    if not feature_cols:
        feature_cols = [c for c in df.columns if str(c).lower() not in excluded]
    # Deterministic cap keeps graph layout and GNN training responsive on large public datasets.
    if len(df) > max_nodes:
        rng = np.random.RandomState(17)
        positions = np.sort(rng.choice(len(df), size=max_nodes, replace=False))
        sample = df.iloc[positions].copy()
        original_ids = positions
    else:
        sample = df.copy()
        original_ids = np.arange(len(df))
    if not feature_cols:
        raise ValueError("No usable feature columns were found to construct a similarity graph.")
    docs = []
    for _, row in sample[feature_cols].iterrows():
        parts = []
        for col, value in row.items():
            if value is None or (np.isscalar(value) and pd.isna(value)):
                continue
            if isinstance(value, (int, float, np.number)):
                parts.append(f"{col} numeric_{round(float(value), 3)}")
            else:
                if isinstance(value, (dict, list, tuple)):
                    import json
                    val = json.dumps(value, ensure_ascii=False, sort_keys=True)
                else:
                    val = str(value).strip()
                if val:
                    parts.append(f"{col} {val[:1200]}")
        docs.append(" ".join(parts) or "empty_record")
    vectorizer = TfidfVectorizer(max_features=3000, min_df=1, max_df=0.995, ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode")
    try:
        matrix = vectorizer.fit_transform(docs)
    except ValueError:
        try:
            # Relax document-frequency filtering for small or repetitive datasets.
            matrix = TfidfVectorizer(max_features=3000, min_df=1, max_df=1.0, ngram_range=(1, 2), sublinear_tf=True).fit_transform(docs)
        except ValueError:
            # If every row is effectively identical, retain a constant feature and disclose low information.
            from scipy.sparse import csr_matrix
            matrix = csr_matrix(np.ones((len(docs), 1), dtype=np.float32))
    if matrix.shape[1] == 0:
        raise ValueError("The uploaded columns do not contain usable values for similarity analysis.")
    k = min(max(1, int(neighbors)), len(sample) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine", algorithm="brute", n_jobs=-1)
    nn.fit(matrix)
    distances, indices = nn.kneighbors(matrix)
    raw_labels = _binary_target(sample[label_col]) if label_col else None
    if raw_labels is None:
        labels = np.full(len(sample), np.nan)
    else:
        labels = pd.to_numeric(raw_labels, errors="coerce").to_numpy(dtype=float)
    rows = []
    node_ids = [f"record_{int(i)+1}" for i in original_ids]
    for i, (dist_row, idx_row) in enumerate(zip(distances, indices)):
        for distance, j in zip(dist_row[1:], idx_row[1:]):
            if int(j) == i:
                continue
            similarity = float(max(0.0, min(1.0, 1.0 - float(distance))))
            rows.append({"source_user": node_ids[i], "target_user": node_ids[int(j)],
                         "text": docs[i][:500], "is_abusive": labels[i],
                         "user_label": labels[i], "timestamp": pd.NaT,
                         "interaction_type": "content_similarity", "report_count": 0.0,
                         "edge_weight": max(0.05, similarity)})
    interactions = pd.DataFrame(rows)
    if interactions.empty:
        raise ValueError("Could not identify meaningful similarity links. Add informative text or feature columns and try again.")
    G, nodes = build_graph(interactions)
    # Preserve isolated sampled records as nodes even when all pairwise similarities are zero.
    G.add_nodes_from(node_ids)
    nodes = sorted(G.nodes())
    table, X_struct, feature_names = node_features(G, interactions, nodes)
    label_by_node = {node_ids[i]: (float(labels[i]) if pd.notna(labels[i]) else np.nan) for i in range(len(node_ids))}
    table["label"] = pd.Series(label_by_node).reindex(table.index)
    # Add compact content features so GNNs learn from record attributes as well as graph structure.
    if matrix.shape[1] > 1 and len(nodes) > 2:
        components = min(24, matrix.shape[1] - 1, len(nodes) - 1)
        if components >= 2:
            try:
                reduced = TruncatedSVD(n_components=components, random_state=17).fit_transform(matrix)
                reduced = normalize(reduced)
                node_order = {node: i for i, node in enumerate(node_ids)}
                aligned = np.vstack([reduced[node_order[node]] for node in nodes])
                X_struct = np.hstack([X_struct, aligned.astype(float)])
                feature_names = feature_names + [f"content_component_{i+1}" for i in range(components)]
            except Exception:
                # Structural features remain usable if dimensionality reduction is not defined.
                pass
    metadata = {
        "graph_type": "feature_similarity_graph",
        "graph_description": "Records are nodes; edges connect records with similar available feature content. These are inferred similarities, not observed account interactions.",
        "source_rows": int(len(df)), "graph_nodes": int(len(nodes)),
        "graph_edges": int(G.number_of_edges()), "sampled": bool(len(df) > max_nodes),
        "sample_limit": int(max_nodes), "feature_columns": [str(c) for c in feature_cols],
        "label_column": str(label_col) if label_col else None,
        "labelled_nodes": int(table.label.notna().sum()),
        "note": "A feature-similarity graph was constructed because explicit source/target account columns were unavailable. Similarity links do not prove contact, targeting or coordination.",
        "low_information_features": bool(matrix.shape[1] == 1 and len(set(docs)) <= 1)
    }
    return interactions, G, table, X_struct, feature_names, metadata

def _to_binary(series):
    if series is None: return None
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        return vals.map(lambda x: int(x > 0) if pd.notna(x) else np.nan)
    mapping = {
        "1": 1, "true": 1, "yes": 1, "abusive": 1, "flagged": 1,
        "harasser": 1, "harassment": 1, "hate": 1, "hateful": 1,
        "toxic": 1, "cyberbullying": 1, "offensive": 1, "positive": 1,
        "0": 0, "false": 0, "no": 0, "normal": 0, "safe": 0,
        "benign": 0, "clean": 0, "negative": 0, "non-abusive": 0,
        "non_abusive": 0, "non abusive": 0, "nonabusive": 0,
        "not abusive": 0, "not_abusive": 0, "legitimate": 0
    }
    return series.astype(str).str.strip().str.lower().map(mapping)

def validate_interactions(df: pd.DataFrame, mapping=None):
    if df is None or df.empty: raise ValueError("The uploaded CSV has no rows.")
    mapping = mapping or infer_columns(df)
    src, dst = mapping.get("source_user"), mapping.get("target_user")
    if not src or not dst: raise ValueError("A user-interaction graph requires source_user and target_user columns. This file appears to be content-only or needs column mapping.")
    if src not in df or dst not in df: raise ValueError("Mapped source/target columns do not exist.")
    out = df.copy()
                                                                                 
                                                                                
    valid_ids = out[src].notna() & out[dst].notna()
    out = out.loc[valid_ids].copy()
    out["source_user"] = out[src].astype(str).str.strip()
    out["target_user"] = out[dst].astype(str).str.strip()
    invalid_tokens = {"", "nan", "none", "null", "<na>"}
    out = out[
        ~out.source_user.str.lower().isin(invalid_tokens)
        & ~out.target_user.str.lower().isin(invalid_tokens)
    ]
    if out.empty: raise ValueError("No valid source-to-target interactions remain after removing missing identifiers.")
    text_col = mapping.get("text")
    out["text"] = out[text_col].fillna("").astype(str) if text_col and text_col in out else ""
    abuse_col = mapping.get("is_abusive")
    out["is_abusive"] = _binary_target(out[abuse_col]) if abuse_col and abuse_col in out else np.nan
    ts_col = mapping.get("timestamp")
    out["timestamp"] = pd.to_datetime(out[ts_col], errors="coerce", utc=True) if ts_col and ts_col in out else pd.NaT
    type_col = mapping.get("interaction_type")
    out["interaction_type"] = out[type_col].fillna("interaction").astype(str) if type_col and type_col in out else "interaction"
    report_col = mapping.get("report_count")
    out["report_count"] = pd.to_numeric(out[report_col], errors="coerce").fillna(0) if report_col and report_col in out else 0.0
    label_col = mapping.get("user_label")
    if label_col and label_col in out:
        out["user_label"] = _binary_target(out[label_col])
    elif "user_label" in out.columns:
        out["user_label"] = _binary_target(out["user_label"])
    else:
        out["user_label"] = np.nan
    out["is_abusive"] = out["is_abusive"].clip(0,1)
    return out.reset_index(drop=True)

def build_graph(interactions: pd.DataFrame):
    G = nx.DiGraph()
    for row in interactions.itertuples():
        u, v = row.source_user, row.target_user
        edge_weight = float(getattr(row, "edge_weight", 1.0) or 1.0)
        if G.has_edge(u,v):
            G[u][v]["weight"] += edge_weight
            if pd.notna(row.is_abusive):
                  G[u][v]["abusive_count"] += int(row.is_abusive)
                  G[u][v]["labelled_count"] += 1
            G[u][v]["texts"].append(row.text[:180] if row.text else "")
            if pd.notna(row.timestamp):
                old = G[u][v].get("timestamps", [])
                old.append(row.timestamp)
                G[u][v]["timestamps"] = old
        else:
            G.add_edge(u,v,weight=edge_weight,abusive_count=int(row.is_abusive) if pd.notna(row.is_abusive) else 0,
                       labelled_count=int(pd.notna(row.is_abusive)), texts=[row.text[:180] if row.text else ""],
                       timestamps=[row.timestamp] if pd.notna(row.timestamp) else [])
                                                                                       
    nodes = sorted(G.nodes())
    return G, nodes

def node_features(G: nx.DiGraph, interactions: pd.DataFrame, nodes):
    und = G.to_undirected()
    pr = nx.pagerank(G, weight="weight") if len(nodes) else {}
                                                                                
                                                                       
    bet = nx.betweenness_centrality(und, k=min(100, len(nodes)), seed=17, weight=None) if len(nodes)>2 else {n:0 for n in nodes}
    clustering = nx.clustering(und, weight="weight")
                                                                             
    report_by_user = {}
    if "report_count" in interactions:
        report_by_user = interactions.groupby("source_user")["report_count"].sum().add(
            interactions.groupby("target_user")["report_count"].sum(), fill_value=0
        ).to_dict()
    rows=[]
    user_labels = {}
    if "user_label" in interactions:
        for u, part in interactions.groupby("source_user"):
            vals=part.user_label.dropna()
            if len(vals): user_labels[u]=int(vals.mode().iloc[0])
    for u in nodes:
        incoming=[d for _,_,d in G.in_edges(u,data=True)]
        outgoing=[d for _,_,d in G.out_edges(u,data=True)]
        inc_total=sum(d["weight"] for d in incoming); out_total=sum(d["weight"] for d in outgoing)
        inc_ab=sum(d["abusive_count"] for d in incoming)
        out_ab=sum(d["abusive_count"] for d in outgoing)
        abuse_received=inc_ab/max(1,sum(d["labelled_count"] for d in incoming))
        abuse_sent=out_ab/max(1,sum(d["labelled_count"] for d in outgoing))
        reports=float(report_by_user.get(u, 0.0))
        rows.append({
            "user_id":u, "in_degree":G.in_degree(u), "out_degree":G.out_degree(u),
            "interaction_volume":inc_total+out_total, "abuse_received_rate":abuse_received,
            "abuse_sent_rate":abuse_sent, "pagerank":pr.get(u,0),
            "betweenness":bet.get(u,0), "clustering":clustering.get(u,0),
            "reports":reports, "label":user_labels.get(u,np.nan)
        })
    table=pd.DataFrame(rows).set_index("user_id")
    # Keep abuse rates in the account table for descriptive analysis, but do
    # not feed rates derived from ground-truth interaction labels into account
    # classification; that would leak target information into model inputs.
    feature_cols=["in_degree","out_degree","interaction_volume",
                  "pagerank","betweenness","clustering","reports"]
    X=table[feature_cols].replace([np.inf,-np.inf],0).fillna(0).astype(float).to_numpy()
    for j in [0,1,2,6]: X[:,j]=np.log1p(X[:,j])
    return table, X, feature_cols

def community_analysis(G):
    U=G.to_undirected()
    if len(U)==0: return {}
    try:
        communities=nx.community.louvain_communities(U,weight="weight",seed=17)
    except Exception:
        communities=list(nx.community.greedy_modularity_communities(U,weight="weight"))
    return {n:i+1 for i,com in enumerate(communities) for n in com}

def repeated_targeting(interactions, min_sources=3, min_abuse_rate=0.4):
    labelled=interactions.dropna(subset=["is_abusive"])
    abusive=labelled[labelled.is_abusive==1]
    if abusive.empty: return []
    agg=abusive.groupby("target_user").agg(
        abusive_interactions=("source_user","size"),
        distinct_sources=("source_user","nunique"),
        first_seen=("timestamp","min"), last_seen=("timestamp","max")
    ).reset_index()
    total=labelled.groupby("target_user").size().rename("all_interactions")
    agg=agg.join(total,on="target_user")
    agg["abuse_rate"]=agg.abusive_interactions/agg.all_interactions.clip(lower=1)
    agg=agg[(agg.distinct_sources>=min_sources)&(agg.abuse_rate>=min_abuse_rate)]
    return agg.sort_values(["distinct_sources","abusive_interactions"],ascending=False).to_dict("records")

def temporal_bursts(interactions, window="1h"):
    d=interactions.dropna(subset=["timestamp","is_abusive"])
    d=d[d.is_abusive==1]
    if d.empty: return []
    result=[]
    for target,part in d.groupby("target_user"):
        s=part.set_index("timestamp").sort_index().resample(window).size()
        if len(s):
            mx=int(s.max())
            if mx>=3:
                result.append({"target_user":target,"max_abusive_in_window":mx,"window":window})
    return sorted(result,key=lambda x:x["max_abusive_in_window"],reverse=True)

def _metrics(y_true, prob, pred):
    out={"accuracy":float(accuracy_score(y_true,pred)),
         "precision":float(precision_score(y_true,pred,zero_division=0)),
         "recall":float(recall_score(y_true,pred,zero_division=0)),
         "f1":float(f1_score(y_true,pred,zero_division=0)),
         "confusion_matrix":confusion_matrix(y_true,pred,labels=[0,1]).tolist()}
    if len(set(y_true))==2:
        out["roc_auc"]=float(roc_auc_score(y_true,prob))
        out["pr_auc"]=float(average_precision_score(y_true,prob))
    else:
        out["roc_auc"]=None; out["pr_auc"]=None
    return out

class GCN(nn.Module):
    def __init__(self, in_dim, hidden=32):
        super().__init__(); self.w1=nn.Linear(in_dim,hidden); self.w2=nn.Linear(hidden,2)
    def forward(self,x,adj):
        h=torch.sparse.mm(adj,x); h=F.relu(self.w1(h))
        h=torch.sparse.mm(adj,h); return self.w2(h)

class GAT(nn.Module):
    def __init__(self,in_dim,hidden=32):
        super().__init__(); self.lin=nn.Linear(in_dim,hidden,bias=False)
        self.att=nn.Parameter(torch.empty(2*hidden)); nn.init.xavier_uniform_(self.att.view(1,-1))
        self.out=nn.Linear(hidden,2)
    def forward(self,x,edge_index,n):
        z=self.lin(x); src,dst=edge_index
        pair=torch.cat([z[src],z[dst]],dim=1)
        e=F.leaky_relu((pair*self.att).sum(dim=1),0.2)
                                                                          
                                                                        
        max_per_dst=torch.full((n,),-torch.inf,device=e.device,dtype=e.dtype)
        max_per_dst.scatter_reduce_(0,dst,e,reduce="amax",include_self=True)
        exp_e=torch.exp(e-max_per_dst[dst])
        denom=torch.zeros((n,),device=e.device,dtype=e.dtype)
        denom.index_add_(0,dst,exp_e)
        alpha=exp_e/denom[dst].clamp(min=1e-12)
        agg=torch.zeros_like(z)
        agg.index_add_(0,dst,z[src]*alpha.unsqueeze(1))
        return self.out(F.elu(agg+z))

class GraphSAGE(nn.Module):
    def __init__(self,in_dim,hidden=32):
        super().__init__(); self.self1=nn.Linear(in_dim,hidden); self.neigh1=nn.Linear(in_dim,hidden)
        self.self2=nn.Linear(hidden,2); self.neigh2=nn.Linear(hidden,2)
    def aggregate(self,x,edge_index,n):
        src,dst=edge_index; agg=torch.zeros_like(x); count=torch.zeros((n,1),device=x.device)
        agg.index_add_(0,dst,x[src]); count.index_add_(0,dst,torch.ones((len(dst),1),device=x.device))
        return agg/count.clamp(min=1)
    def forward(self,x,edge_index,n):
        h=F.relu(self.self1(x)+self.neigh1(self.aggregate(x,edge_index,n)))
        return self.self2(h)+self.neigh2(self.aggregate(h,edge_index,n))

def _adjacency(nodes, G):
    idx={n:i for i,n in enumerate(nodes)}
    edges=list(G.edges())
                                                                                    
    pairs=set()
    for u,v in edges:
        pairs.add((idx[u],idx[v])); pairs.add((idx[v],idx[u]))
    for i in range(len(nodes)): pairs.add((i,i))
    if not pairs: pairs={(i,i) for i in range(len(nodes))}
    ii=torch.tensor([p[0] for p in pairs],dtype=torch.long); jj=torch.tensor([p[1] for p in pairs],dtype=torch.long)
    n=len(nodes); deg=torch.zeros(n); deg.index_add_(0,ii,torch.ones(len(ii)))
    norm=deg.clamp(min=1).rsqrt()
    vals=norm[ii]*norm[jj]
    adj=torch.sparse_coo_tensor(torch.stack([ii,jj]),vals,(n,n)).coalesce()
    return adj,torch.stack([ii,jj]),idx

def train_supervised_models(G, table, X, epochs=60):
    y_raw=table.label.to_numpy()
    labelled=np.where(pd.notna(y_raw))[0]
    labelled_values=y_raw[labelled].astype(int) if len(labelled) else np.array([], dtype=int)
    class_values, class_counts=np.unique(labelled_values, return_counts=True)
    counts={int(k): int(v) for k,v in zip(class_values, class_counts)}
    if len(labelled)<8 or len(class_values)<2:
        raise ValueError(
            f"Supervised training needs at least 8 labelled accounts and both classes. "
            f"Currently found {len(labelled)} labelled accounts "
            f"({counts.get(1, 0)} abusive, {counts.get(0, 0)} non-abusive). "
            "Map the account-level label column or use the included balanced sample dataset."
        )
    if min(counts.values()) < 2:
        raise ValueError(
            "Each account class needs at least 2 labelled examples for a stratified train/test split. "
            f"Currently found {counts.get(1, 0)} abusive and {counts.get(0, 0)} non-abusive accounts."
        )
    y=np.nan_to_num(y_raw,nan=0).astype(int)
    train_idx,test_idx=train_test_split(labelled,test_size=0.25,random_state=17,stratify=y[labelled])
    x=torch.tensor(X,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.long)
    adj,edge_index,index=_adjacency(list(table.index),G)
    results={}
    for name,model in [
        ("GCN",GCN(x.shape[1])),("GAT",GAT(x.shape[1])),("GraphSAGE",GraphSAGE(x.shape[1]))
    ]:
        torch.manual_seed(17)
        model=model
        opt=torch.optim.Adam(model.parameters(),lr=0.01,weight_decay=5e-4)
        loss_history=[]
        model.train()
        for epoch in range(max(5,min(int(epochs),200))):
            opt.zero_grad()
            if name=="GCN": logits=model(x,adj)
            else: logits=model(x,edge_index,len(table))
            loss=F.cross_entropy(logits[train_idx],yt[train_idx])
            loss.backward(); opt.step()
            loss_history.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            logits=model(x,adj) if name=="GCN" else model(x,edge_index,len(table))
            prob=torch.softmax(logits,dim=1)[:,1].numpy()
        pred=(prob>=0.5).astype(int)
        results[name]={**_metrics(y[test_idx],prob[test_idx],pred[test_idx]),
                       "epochs":len(loss_history),"final_train_loss":loss_history[-1],
                       "loss_history":loss_history}
    rf=RandomForestClassifier(n_estimators=160,class_weight="balanced",random_state=17)
    rf.fit(X[train_idx],y[train_idx])
    prob=rf.predict_proba(X[test_idx])[:,1]; pred=(prob>=0.5).astype(int)
    results["Random Forest"]={**_metrics(y[test_idx],prob,pred),"epochs":None,"final_train_loss":None,"loss_history":[]}
    results["_split"]={"mode":"supervised","train_users":len(train_idx),"test_users":len(test_idx),"labelled_users":len(labelled),
                       "seed":17,"note":"Supervised account classification with a stratified held-out account split. Graph-aware and temporal leakage checks are still required for final research evaluation."}
    return results


class GCNEncoder(nn.Module):
    def __init__(self, in_dim, hidden=32, out_dim=16):
        super().__init__()
        self.first = nn.Linear(in_dim, hidden)
        self.second = nn.Linear(hidden, out_dim)

    def forward(self, x, adj):
        h = torch.sparse.mm(adj, x)
        h = F.relu(self.first(h))
        h = torch.sparse.mm(adj, h)
        return F.normalize(self.second(h), p=2, dim=1)


class GATEncoder(nn.Module):
    def __init__(self, in_dim, hidden=32, out_dim=16):
        super().__init__()
        self.lin = nn.Linear(in_dim, hidden, bias=False)
        self.att = nn.Parameter(torch.empty(2 * hidden))
        nn.init.xavier_uniform_(self.att.view(1, -1))
        self.out = nn.Linear(hidden, out_dim)

    def forward(self, x, edge_index, n):
        z = self.lin(x)
        src, dst = edge_index
        pair = torch.cat([z[src], z[dst]], dim=1)
        e = F.leaky_relu((pair * self.att).sum(dim=1), 0.2)
        max_per_dst = torch.full((n,), -torch.inf, device=e.device, dtype=e.dtype)
        max_per_dst.scatter_reduce_(0, dst, e, reduce="amax", include_self=True)
        exp_e = torch.exp(e - max_per_dst[dst])
        denom = torch.zeros((n,), device=e.device, dtype=e.dtype)
        denom.index_add_(0, dst, exp_e)
        alpha = exp_e / denom[dst].clamp(min=1e-12)
        agg = torch.zeros_like(z)
        agg.index_add_(0, dst, z[src] * alpha.unsqueeze(1))
        return F.normalize(self.out(F.elu(agg + z)), p=2, dim=1)


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim, hidden=32, out_dim=16):
        super().__init__()
        self.self1 = nn.Linear(in_dim, hidden)
        self.neigh1 = nn.Linear(in_dim, hidden)
        self.self2 = nn.Linear(hidden, out_dim)
        self.neigh2 = nn.Linear(hidden, out_dim)

    @staticmethod
    def aggregate(x, edge_index, n):
        src, dst = edge_index
        agg = torch.zeros_like(x)
        count = torch.zeros((n, 1), device=x.device)
        agg.index_add_(0, dst, x[src])
        count.index_add_(0, dst, torch.ones((len(dst), 1), device=x.device))
        return agg / count.clamp(min=1)

    def forward(self, x, edge_index, n):
        h = F.relu(self.self1(x) + self.neigh1(self.aggregate(x, edge_index, n)))
        out = self.self2(h) + self.neigh2(self.aggregate(h, edge_index, n))
        return F.normalize(out, p=2, dim=1)


class DirectedLinkDecoder(nn.Module):
    def __init__(self, dim=16, hidden=32):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(dim * 3, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, embeddings, pairs):
        src, dst = pairs[:, 0], pairs[:, 1]
        a, b = embeddings[src], embeddings[dst]
        return self.network(torch.cat([a, b, torch.abs(a - b)], dim=1)).squeeze(1)


def _make_train_graph(G, train_edges):
    H = nx.DiGraph()
    H.add_nodes_from(G.nodes())
    for u, v in train_edges:
        H.add_edge(u, v, weight=float(G[u][v].get("weight", 1)), abusive_count=0, labelled_count=0, texts=[], timestamps=[])
    return H


def _sample_non_edges(nodes, existing, count, rng):
    if count <= 0:
        return []
    node_list = list(nodes)
    n = len(node_list)
    if n < 2:
        return []
    existing = set(existing)
    total = n * (n - 1)
    if total - len(existing) < count:
        raise ValueError("There are not enough unobserved account pairs to evaluate link prediction.")
    chosen = set()
    # Rejection sampling is efficient for sparse social graphs.
    attempts = 0
    limit = max(1000, count * 40)
    while len(chosen) < count and attempts < limit:
        u = rng.randrange(n)
        v = rng.randrange(n)
        attempts += 1
        if u == v:
            continue
        pair = (node_list[u], node_list[v])
        if pair not in existing and pair not in chosen:
            chosen.add(pair)
    if len(chosen) < count:
        for u in node_list:
            for v in node_list:
                pair = (u, v)
                if u != v and pair not in existing and pair not in chosen:
                    chosen.add(pair)
                    if len(chosen) == count:
                        break
            if len(chosen) == count:
                break
    return list(chosen)


def train_unlabelled_models(G, table, X, epochs=60):
    """Self-supervised GNN link prediction for datasets without account labels.

    The task is to learn graph representations that reconstruct held-out
    observed links versus sampled unobserved links. It is NOT an abuse classifier.
    """
    nodes = list(table.index)
    all_edges = list(G.edges())
    if len(nodes) < 3 or len(all_edges) < 3:
        raise ValueError(
            "Unlabelled graph learning needs at least 3 accounts and 3 distinct directed links. "
            "Upload a dataset with more source-to-target interactions."
        )

    rng = __import__("random").Random(17)
    shuffled = all_edges[:]
    rng.shuffle(shuffled)
    test_count = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * 0.2))))
    test_edges = shuffled[:test_count]
    train_edges = shuffled[test_count:]
    all_edge_set = set(all_edges)
    train_graph = _make_train_graph(G, train_edges)

    # Recompute node inputs from training edges only to avoid leaking held-out links.
    train_rows = []
    for u, v in train_edges:
        weight = max(1, min(int(G[u][v].get("weight", 1)), 50))
        train_rows.extend([{
            "source_user": u, "target_user": v, "is_abusive": np.nan,
            "user_label": np.nan, "report_count": 0.0, "text": "",
            "timestamp": pd.NaT, "interaction_type": "interaction"
        }] * weight)
    train_interactions = pd.DataFrame(train_rows)
    train_table, train_X, _ = node_features(train_graph, train_interactions, nodes)
    x = torch.tensor(train_X, dtype=torch.float32)
    adj, edge_index, _ = _adjacency(nodes, train_graph)

    negative_train = _sample_non_edges(nodes, all_edge_set, len(train_edges), rng)
    negative_test = _sample_non_edges(
    nodes, all_edge_set | set(negative_train), len(test_edges), rng
)
    index = {node: i for i, node in enumerate(nodes)}
    pos_train = torch.tensor([[index[u], index[v]] for u, v in train_edges], dtype=torch.long)
    neg_train = torch.tensor([[index[u], index[v]] for u, v in negative_train], dtype=torch.long)
    pos_test = torch.tensor([[index[u], index[v]] for u, v in test_edges], dtype=torch.long)
    neg_test = torch.tensor([[index[u], index[v]] for u, v in negative_test], dtype=torch.long)
    train_pairs = torch.cat([pos_train, neg_train], dim=0)
    train_targets = torch.cat([
        torch.ones(len(pos_train)), torch.zeros(len(neg_train))
    ])
    test_pairs = torch.cat([pos_test, neg_test], dim=0)
    test_targets = np.concatenate([np.ones(len(pos_test)), np.zeros(len(neg_test))])

    results = {}
    candidate_accumulator = {node: [] for node in nodes}
    encoder_specs = [
        ("GCN", GCNEncoder(x.shape[1]), "gcn"),
        ("GAT", GATEncoder(x.shape[1]), "attention"),
        ("GraphSAGE", GraphSAGEEncoder(x.shape[1]), "sage"),
    ]
    for name, encoder, kind in encoder_specs:
        torch.manual_seed(17)
        decoder = DirectedLinkDecoder()
        optimizer = torch.optim.Adam(
            list(encoder.parameters()) + list(decoder.parameters()),
            lr=0.01, weight_decay=5e-4
        )
        loss_history = []
        for _ in range(max(5, min(int(epochs), 200))):
            encoder.train()
            decoder.train()
            optimizer.zero_grad()
            if kind == "gcn":
                embeddings = encoder(x, adj)
            else:
                embeddings = encoder(x, edge_index, len(nodes))
            logits = decoder(embeddings, train_pairs)
            loss = F.binary_cross_entropy_with_logits(logits, train_targets)
            loss.backward()
            optimizer.step()
            loss_history.append(float(loss.detach()))

        encoder.eval()
        decoder.eval()
        with torch.no_grad():
            embeddings = encoder(x, adj) if kind == "gcn" else encoder(x, edge_index, len(nodes))
            test_prob = torch.sigmoid(decoder(embeddings, test_pairs)).cpu().numpy()
            all_observed_pairs = torch.tensor(
                [[index[u], index[v]] for u, v in all_edges], dtype=torch.long
            )
            observed_prob = torch.sigmoid(decoder(embeddings, all_observed_pairs)).cpu().numpy()

        predictions = (test_prob >= 0.5).astype(int)
        results[name] = {
            **_metrics(test_targets.astype(int), test_prob, predictions),
            "epochs": len(loss_history),
            "final_train_loss": loss_history[-1],
            "loss_history": loss_history,
            "task": "held-out directed-link prediction"
        }

        # Per-account mean reconstruction residual on its observed incident links.
        residuals = {node: [] for node in nodes}
        for (u, v), probability in zip(all_edges, observed_prob):
            residual = float(1.0 - probability)
            residuals[u].append(residual)
            residuals[v].append(residual)
        for node in nodes:
            values = residuals[node]
            candidate_accumulator[node].append(float(np.mean(values)) if values else 0.0)

    candidates = []
    mean_scores = {
        node: float(np.mean(scores)) if scores else 0.0
        for node, scores in candidate_accumulator.items()
    }
    ordered = sorted(mean_scores.items(), key=lambda item: item[1], reverse=True)
    for node, score in ordered[:min(10, len(ordered))]:
        candidates.append({
            "user_id": str(node),
            "structural_anomaly_score": round(score, 4),
            "interpretation": "Higher score means the account's observed links were harder for the self-supervised graph model to reconstruct; it is a structural review cue, not an abuse probability."
        })

    results["_split"] = {
        "mode": "unlabelled",
        "train_users": len(nodes),
        "test_users": len(nodes),
        "train_edges": len(train_edges),
        "test_edges": len(test_edges),
        "labelled_users": int(table.label.notna().sum()),
        "seed": 17,
        "note": "Self-supervised directed-link prediction: held-out observed links are compared with sampled unobserved links. These metrics evaluate link reconstruction, not harassment classification."
    }
    results["_structural_candidates"] = candidates
    results["_random_forest_note"] = "Random Forest account classification is not trained because this dataset has no sufficient account-level ground-truth labels."
    return results


def train_models(G, table, X, epochs=60):
    """Choose supervised account classification when labels permit; otherwise use self-supervised GNN learning."""
    raw = table.label.to_numpy()
    labelled = np.where(pd.notna(raw))[0]
    values = raw[labelled].astype(int) if len(labelled) else np.array([], dtype=int)
    classes, counts = np.unique(values, return_counts=True)
    enough_supervised_labels = (
        len(labelled) >= 8 and len(classes) == 2 and len(counts) == 2 and min(counts) >= 2
    )
    if enough_supervised_labels:
        return train_supervised_models(G, table, X, epochs)
    return train_unlabelled_models(G, table, X, epochs)


def explain_user(user, G, table, community_map, repeated):
    if user not in G: return {"user_id":user,"message":"User not found in current graph."}
    row=table.loc[user]
    incoming=sorted(G.in_edges(user,data=True),key=lambda x:x[2]["weight"],reverse=True)[:5]
    outgoing=sorted(G.out_edges(user,data=True),key=lambda x:x[2]["weight"],reverse=True)[:5]
    target=next((x for x in repeated if x["target_user"]==user),None)
    evidence=[]
    if row.abuse_received_rate>=0.5: evidence.append("At least half of labelled incoming interactions are marked abusive.")
    if row.abuse_sent_rate>=0.5: evidence.append("At least half of labelled outgoing interactions are marked abusive.")
    if target: evidence.append(f"{target['distinct_sources']} distinct accounts sent {target['abusive_interactions']} labelled abusive interactions to this user.")
    if row.pagerank>=table.pagerank.quantile(.9): evidence.append("PageRank is in the top decile of this graph.")
    if row.betweenness>=table.betweenness.quantile(.9): evidence.append("Betweenness is in the top decile of this graph.")
    if not evidence: evidence.append("No configured high-risk rule was triggered; this is not proof that no harassment occurred.")
    return {"user_id":user,"community":community_map.get(user),
            "features":{k:float(row[k]) for k in table.columns if k!="label"},
            "incoming": [{"user":u,"weight":d["weight"],"abusive_count":d["abusive_count"]} for u,_,d in incoming],
            "outgoing": [{"user":v,"weight":d["weight"],"abusive_count":d["abusive_count"]} for _,v,d in outgoing],
            "evidence":evidence,"disclaimer":"Analytical indicators only. Not a finding of guilt; human review is required."}
