"""Reproducible transductive hateful-account benchmark; no incident labels inferred."""
import argparse
import copy
import json
import pathlib
import time
import hashlib

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             average_precision_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
import torch.nn.functional as F


def load_graph(edges_path, labels_path):
    e = np.loadtxt(edges_path, dtype=np.int64)
    labels = pd.read_csv(labels_path, dtype={'user_id':str, 'user_label':str})
    if labels.user_id.duplicated().any() or not labels.user_label.isin(['normal', 'hateful']).all():
        raise ValueError('Expected unique account IDs and normal/hateful labels only.')
    nodes = np.unique(e.reshape(-1))
    lid = labels.user_id.astype(np.int64).to_numpy()
    if not np.isin(lid, nodes).all():
        raise ValueError('Label IDs not present in graph')
    u,v = np.searchsorted(nodes,e[:,0]),np.searchsorted(nodes,e[:,1])
    mask = u != v
    n = len(nodes)
    # Row = receiver, column = sender. Edges were unique and have no observed interaction frequencies.
    a = sp.csr_matrix((np.ones(mask.sum(),np.float32),(v[mask],u[mask])),shape=(n,n))
    a.data[:] = 1
    a.eliminate_zeros()
    a.sort_indices()
    y = np.full(n,-1,np.int64)
    y[np.searchsorted(nodes,lid)] = labels.user_label.eq('hateful').astype(int)
    info = {'nodes':n,'input_edges':len(e),'self_loops_removed':int((~mask).sum()),
            'nonself_unique_edges':a.nnz,'labelled_users':len(labels),
            'class_counts':{'normal':int((y==0).sum()),'hateful':int((y==1).sum())}}
    return a,y,info

def row_norm(a):
    deg = np.asarray(a.sum(axis=1)).ravel()
    return sp.diags(1/np.maximum(deg,1)) @ a

def topology_features(a):
    out=a.T.tocsr()
    din=np.asarray(a.sum(axis=1)).ravel()
    dout=np.asarray(out.sum(axis=1)).ravel()
    rec=np.asarray(a.multiply(out).sum(axis=1)).ravel()
    p=np.ones(a.shape[0],np.float32)/a.shape[0]
    t=row_norm(out).T.tocsr()
    for _ in range(40):
        p=.85*(t@p+p[dout==0].sum()/len(p))+.15/len(p)
    x=np.column_stack([np.log1p(din),np.log1p(dout),np.log1p(rec),np.log1p(p*len(p)),
                       np.log1p(row_norm(a)@din),np.log1p(row_norm(out)@dout)])
    return x.astype(np.float32)

def sample_rows(a, cap, seed):
    # Fixed, label-independent neighbor cap for every GNN; full graph used for node features.
    rng=np.random.default_rng(seed)
    rr=[]; cc=[]
    for i in range(a.shape[0]):
        neighbors=a.indices[a.indptr[i]:a.indptr[i+1]]
        neighbors=neighbors[neighbors!=i]
        if len(neighbors)>cap: neighbors=rng.choice(neighbors,cap,replace=False)
        rr.extend([i]*len(neighbors)); cc.extend(neighbors)
    return sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=a.shape)

def sparse(a):
    a=a.tocoo()
    return torch.sparse_coo_tensor(np.stack([a.row,a.col]),a.data,a.shape,dtype=torch.float32).coalesce()

class GCN(nn.Module):
    def __init__(self,d,h=16):
        super().__init__(); self.a=nn.Linear(d,h);self.b=nn.Linear(h,2)
    def forward(self,x,s):
        return self.b(torch.sparse.mm(s,F.relu(self.a(torch.sparse.mm(s,x)))))

class SAGE(nn.Module):
    def __init__(self,d,h=16):
        super().__init__();self.a=nn.Linear(2*d,h);self.b=nn.Linear(2*h,2)
    def forward(self,x,s):
        h=F.relu(self.a(torch.cat([x,torch.sparse.mm(s,x)],1)))
        return self.b(torch.cat([h,torch.sparse.mm(s,h)],1))

class DirectedGCN(nn.Module):
    def __init__(self,d,h=16):
        super().__init__();self.a=nn.Linear(3*d,h);self.b=nn.Linear(3*h,2)
    def forward(self,x,graphs):
        i,o=graphs
        h=F.relu(self.a(torch.cat([x,torch.sparse.mm(i,x),torch.sparse.mm(o,x)],1)))
        return self.b(torch.cat([h,torch.sparse.mm(i,h),torch.sparse.mm(o,h)],1))

class GAT(nn.Module):
    # Single-head compact attention, same sampled symmetric neighbors as GCN/SAGE.
    def __init__(self,d,h=16):
        super().__init__();self.lin=nn.Linear(d,h,bias=False)
        self.left=nn.Parameter(torch.empty(h));self.right=nn.Parameter(torch.empty(h))
        nn.init.uniform_(self.left,-.2,.2);nn.init.uniform_(self.right,-.2,.2)
        self.out=nn.Linear(h,2)
    def forward(self,x,ij):
        dst,src=ij; z=self.lin(x)
        e=F.leaky_relu((z@self.left)[src]+(z@self.right)[dst],.2)
        with torch.no_grad():
            m=torch.full((len(z),),-torch.inf)
            m.scatter_reduce_(0,dst,e,reduce='amax',include_self=True)
        w=(e-m[dst]).exp()
        den=torch.zeros(len(z)).index_add_(0,dst,w)
        alpha=w/den[dst].clamp_min(1e-12)
        h=torch.zeros_like(z).index_add_(0,dst,z[src]*alpha[:,None])
        return self.out(F.elu(h))

def best_threshold(y,p):
    return max(np.linspace(.05,.95,19),key=lambda t:(f1_score(y,p>=t,average='macro'),-abs(t-.5)))

def record(model,seed,y,p,threshold,elapsed):
    pred=(p>=threshold).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1])
    return {'model':model,'seed':seed,'accuracy':accuracy_score(y,pred),
            'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),
            'f1_positive':f1_score(y,pred,zero_division=0),'macro_f1':f1_score(y,pred,average='macro'),
            'roc_auc':roc_auc_score(y,p),'average_precision':average_precision_score(y,p),
            'threshold':float(threshold),'tn':int(cm[0,0]),'fp':int(cm[0,1]),'fn':int(cm[1,0]),'tp':int(cm[1,1]),
            'seconds':elapsed}

def train_gnn(model,x,graph,y,tr,va,te,epochs,seed):
    torch.manual_seed(seed)
    opt=torch.optim.Adam(model.parameters(),lr=.01,weight_decay=5e-4)
    yt=torch.tensor(y); train=torch.tensor(tr)
    weight=torch.tensor(len(tr)/(2*np.bincount(y[tr],minlength=2)),dtype=torch.float32)
    best=None; best_score=-1; best_t=.5; best_ep=0
    for ep in range(epochs):
        model.train();opt.zero_grad()
        logits=model(x,graph)
        loss=F.cross_entropy(logits[train],yt[train],weight=weight)
        loss.backward();opt.step()
        model.eval()
        with torch.no_grad(): p=model(x,graph)[va].softmax(1)[:,1].numpy()
        t=best_threshold(y[va],p); score=f1_score(y[va],p>=t,average='macro')
        if score>best_score:
            best=copy.deepcopy(model.state_dict()); best_score=score;best_t=t;best_ep=ep+1
    model.load_state_dict(best);model.eval()
    with torch.no_grad(): p=model(x,graph)[te].softmax(1)[:,1].numpy()
    return p,best_t,best_ep

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--edges',required=True);ap.add_argument('--labels',required=True)
    ap.add_argument('--output',default='research_results')
    ap.add_argument('--seeds',nargs='+',type=int,default=[17,42,123,256,512])
    ap.add_argument('--epochs',type=int,default=40);ap.add_argument('--cap',type=int,default=12)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--models',nargs='+',default=['Dummy','Logistic Regression','Random Forest','GCN','GAT','GraphSAGE','Directed GCN'])
    args=ap.parse_args();torch.set_num_threads(args.threads)
    out=pathlib.Path(args.output);out.mkdir(parents=True,exist_ok=True)
    a,y,info=load_graph(args.edges,args.labels);features=topology_features(a)
    sym=a.maximum(a.T).tocsr(); identity=sp.eye(a.shape[0],dtype=np.float32,format='csr')
    info.update({'task':'hateful-account classification, not harassment detection',
        'protocol':'transductive static graph; no test or validation labels used for features or training',
        'feature_names':['log_in_degree','log_out_degree','log_reciprocal_degree','log_scaled_pagerank','log_mean_in_neighbor_indegree','log_mean_out_neighbor_outdegree'],
        'neighbor_cap':args.cap,'epochs':args.epochs,'seeds':args.seeds,'torch':torch.__version__,
        'edge_sha256':hashlib.file_digest(open(args.edges,'rb'),'sha256').hexdigest(),
        'label_sha256':hashlib.file_digest(open(args.labels,'rb'),'sha256').hexdigest()})
    (out/'dataset_and_protocol.json').write_text(json.dumps(info,indent=2))
    runs=[]; splits=[]
    for seed in args.seeds:
        labelled=np.where(y>=0)[0]
        tr,remaining=train_test_split(labelled,test_size=.30,random_state=seed,stratify=y[labelled])
        va,te=train_test_split(remaining,test_size=.50,random_state=seed,stratify=y[remaining])
        splits.append({'seed':seed,'train':len(tr),'validation':len(va),'test':len(te),'positive_train':int(y[tr].sum()),'positive_validation':int(y[va].sum()),'positive_test':int(y[te].sum())})
        (out/'splits.json').write_text(json.dumps(splits,indent=2))
        x=StandardScaler().fit(features[tr]).transform(features).astype(np.float32)
        xt=torch.tensor(x)
        ms=sample_rows(sym,args.cap,seed); si=(ms+identity).tocsr()
        sm=sparse(row_norm(si)); sage=sparse(row_norm(ms)); ij=sm.indices()
        di=sparse(row_norm(sample_rows(a,args.cap,seed)));do=sparse(row_norm(sample_rows(a.T.tocsr(),args.cap,seed)))
        for name in args.models:
            t0=time.monotonic()
            if name in ['Dummy','Logistic Regression','Random Forest']:
                model={'Dummy':DummyClassifier(strategy='most_frequent'),
                       'Logistic Regression':LogisticRegression(class_weight='balanced',max_iter=1000,random_state=seed),
                       'Random Forest':RandomForestClassifier(n_estimators=160,class_weight='balanced',random_state=seed,n_jobs=args.threads)}[name]
                model.fit(x[tr],y[tr]);pv=model.predict_proba(x[va])[:,1]
                threshold=best_threshold(y[va],pv);p=model.predict_proba(x[te])[:,1]; ep=None
            else:
                torch.manual_seed(seed)
                d=x.shape[1]
                specs={'GCN':(GCN(d),sm),'GAT':(GAT(d),ij),
                       'GraphSAGE':(SAGE(d),sage),'Directed GCN':(DirectedGCN(d),(di,do))}
                model,graph=specs[name]
                p,threshold,ep=train_gnn(model,xt,graph,y,tr,va,te,args.epochs,seed)
            r=record(name,seed,y[te],p,threshold,time.monotonic()-t0);r['best_epoch']=ep
            runs.append(r);pd.DataFrame(runs).to_csv(out/'per_run_results.csv',index=False)
            print(json.dumps(r),flush=True)
    metrics=['accuracy','precision','recall','f1_positive','macro_f1','roc_auc','average_precision','seconds']
    data=pd.DataFrame(runs)
    summary=data.groupby('model')[metrics].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.insert(0,'runs',data.groupby('model').size())
    summary.to_csv(out/'summary.csv')
if __name__=='__main__':main()
