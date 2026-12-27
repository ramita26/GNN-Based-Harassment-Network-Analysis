"""Combine completed pilot and repeat runs without conflating different protocols."""
import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folders',nargs='+')
    ap.add_argument('--output',required=True)
    a=ap.parse_args()
    dirs=list(map(Path,a.folders))
    metadata=[json.loads((p/'dataset_and_protocol.json').read_text()) for p in dirs]
    common=lambda m:{k:v for k,v in m.items() if k!='seeds'}
    assert all(common(m)==common(metadata[0]) for m in metadata), 'Protocols differ'
    data=pd.concat([pd.read_csv(p/'per_run_results.csv') for p in dirs],ignore_index=True)
    assert not data.duplicated(['model','seed']).any(), 'Duplicate runs'
    seeds=sorted({s for m in metadata for s in m['seeds']})
    assert set(data.seed)==set(seeds), 'Missing seeds'
    assert data.groupby('model').size().eq(len(seeds)).all(), 'Incomplete model results'
    splits=[r for p in dirs for r in json.loads((p/'splits.json').read_text())]
    assert len(splits)==len(seeds), 'Incomplete split records'
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    data.sort_values(['model','seed']).to_csv(out/'per_run_results.csv',index=False)
    metrics=['accuracy','precision','recall','f1_positive','macro_f1','roc_auc','average_precision','seconds']
    summary=data.groupby('model')[metrics].agg(['mean','std'])
    summary.columns=['_'.join(c) for c in summary.columns]
    summary.insert(0,'runs',data.groupby('model').size())
    summary.to_csv(out/'summary.csv')
    (out/'splits.json').write_text(json.dumps(splits,indent=2))
    (out/'dataset_and_protocol.json').write_text(json.dumps(dict(common(metadata[0]),seeds=seeds),indent=2))
    print(summary.round(4))
if __name__=='__main__':main()
