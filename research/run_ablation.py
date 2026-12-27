"""Matched-neighbor directional message-passing ablation.
Place beside run_benchmark.py in the research folder. Static transductive task.
"""
import argparse
import json
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from run_benchmark import (load_graph, topology_features, sample_rows,
                           row_norm, sparse, DirectedGCN, train_gnn, record)

MODELS = ["True direction", "Shuffled direction", "Pooled undirected",
          "Incoming only", "Outgoing only"]
METRICS = ["accuracy","precision","recall","f1_positive","macro_f1",
           "roc_auc","average_precision","seconds"]

def graph_variants(a, cap, seed):
    # All variants see the same sampled union before channel masking.
    union = sample_rows(a.maximum(a.T).tocsr(), cap, seed)
    inc = union.multiply(a).tocsr()
    outgoing = union.multiply(a.T).tocsr()
    inc.eliminate_zeros()
    outgoing.eliminate_zeros()
    # Shuffle the paired direction flags within each row. This preserves
    # per-node channel sizes, overlap, union and all sampled neighbor IDs.
    rng = np.random.default_rng(seed + 100003)
    rows, cols_i, cols_o = [], [], []
    rows_o = []
    for r in range(a.shape[0]):
        neighbors = union.indices[union.indptr[r]:union.indptr[r+1]]
        if len(neighbors) == 0:
            continue
        incoming_mask = np.isin(neighbors, inc.indices[inc.indptr[r]:inc.indptr[r+1]])
        outgoing_mask = np.isin(neighbors, outgoing.indices[outgoing.indptr[r]:outgoing.indptr[r+1]])
        perm = rng.permutation(len(neighbors))
        i_cols = neighbors[incoming_mask[perm]]
        o_cols = neighbors[outgoing_mask[perm]]
        rows.extend([r]*len(i_cols)); cols_i.extend(i_cols)
        rows_o.extend([r]*len(o_cols)); cols_o.extend(o_cols)
    si = sp.csr_matrix((np.ones(len(rows), np.float32),(rows,cols_i)),shape=a.shape)
    so = sp.csr_matrix((np.ones(len(rows_o), np.float32),(rows_o,cols_o)),shape=a.shape)
    assert (si.maximum(so) != union).nnz == 0
    assert np.array_equal(np.diff(si.indptr), np.diff(inc.indptr))
    assert np.array_equal(np.diff(so.indptr), np.diff(outgoing.indptr))
    assert si.multiply(so).nnz == inc.multiply(outgoing).nnz
    i, o, sh_i, sh_o, u = [sparse(row_norm(g)) for g in [inc,outgoing,si,so,union]]
    z = sparse(sp.csr_matrix(a.shape,dtype=np.float32))
    return {"True direction":(i,o),"Shuffled direction":(sh_i,sh_o),
            "Pooled undirected":(u,u),"Incoming only":(i,z),"Outgoing only":(z,o)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--edges",required=True)
    p.add_argument("--labels",required=True)
    p.add_argument("--output",default="research/ablation_results")
    p.add_argument("--epochs",type=int,default=40)
    p.add_argument("--cap",type=int,default=12)
    p.add_argument("--seeds",nargs="+",type=int,default=[17,42,123,256,512])
    p.add_argument("--threads",type=int,default=4)
    args=p.parse_args()
    if args.epochs < 1 or args.cap < 1 or len(set(args.seeds))!=len(args.seeds):
        p.error("Positive epochs and cap, and unique seeds are required")
    torch.set_num_threads(args.threads)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    a,y,info=load_graph(args.edges,args.labels)
    features=topology_features(a)
    labelled=np.where(y>=0)[0]
    info.update({"task":"hateful-account classification (not harassment incidents)",
                 "setting":"static transductive; all variants use same directional topology features",
                 "neighbor_cap_total_unique":args.cap,"epochs":args.epochs,"seeds":args.seeds,
                 "models":MODELS,"torch":str(torch.__version__),
                 "edge_sha256":hashlib.file_digest(open(args.edges,"rb"),"sha256").hexdigest(),
                 "label_sha256":hashlib.file_digest(open(args.labels,"rb"),"sha256").hexdigest(),
                 "primary_comparison":"true vs shuffled direction; equal architecture, initial weights, sampled union, per-row channel sizes and overlap",
                 "note":"Pooled duplicates the normalized union in both channels. Single-channel variants zero one branch. Equal nominal parameter counts, not equal effective capacity for these auxiliary controls."})
    (out/"dataset_and_protocol.json").write_text(json.dumps(info,indent=2))
    runs=[]
    splits=[]
    for seed in args.seeds:
        tr, rem=train_test_split(labelled,test_size=.30,random_state=seed,stratify=y[labelled])
        va, te=train_test_split(rem,test_size=.50,random_state=seed,stratify=y[rem])
        splits.append({"seed":seed,"train":len(tr),"validation":len(va),"test":len(te),
                       "positive_train":int(y[tr].sum()),"positive_validation":int(y[va].sum()),"positive_test":int(y[te].sum())})
        x=torch.tensor(StandardScaler().fit(features[tr]).transform(features).astype(np.float32))
        graphs=graph_variants(a,args.cap,seed)
        for name in MODELS:
            torch.manual_seed(seed)
            model=DirectedGCN(x.shape[1])
            t0=time.monotonic()
            p_test, threshold, epoch=train_gnn(model,x,graphs[name],y,tr,va,te,args.epochs,seed)
            r=record(name,seed,y[te],p_test,threshold,time.monotonic()-t0)
            r["best_epoch"]=epoch
            r["parameter_count"]=sum(p.numel() for p in model.parameters())
            runs.append(r)
            pd.DataFrame(runs).to_csv(out/"per_run_results.csv",index=False)
            print(json.dumps(r),flush=True)
        del graphs
    (out/"splits.json").write_text(json.dumps(splits,indent=2))
    data=pd.DataFrame(runs)
    summary=data.groupby("model")[METRICS].agg(["mean","std"])
    summary.columns=["_".join(c) for c in summary.columns]
    summary.insert(0,"runs",data.groupby("model").size())
    summary.to_csv(out/"summary.csv")
    paired=data.pivot(index="seed",columns="model",values=["macro_f1","average_precision"])
    diffs=pd.DataFrame({m:paired[m]["True direction"]-paired[m]["Shuffled direction"]
                        for m in ["macro_f1","average_precision"]})
    diffs.to_csv(out/"paired_true_minus_shuffled.csv")
    print("Completed",len(data),"runs. Results:",out.resolve())

if __name__=="__main__":
    main()
