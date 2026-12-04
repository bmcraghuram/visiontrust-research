"""Audit saved prediction counts, no model execution.
Usage: python scripts/audit_frozen_counts.py /path/to/budget/oxford_followup
The archived final report is the expected-value authority.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

def audit(folder, report, external=False):
    kinds=["clean"] if external else ["contrast","motion","pixelate"]
    count=243 if external else 3069
    expected=report["external_followup"]["effects"] if external else report["internal_followup_effects"]
    frames=[]; checks=[]
    for kind in kinds:
        p=folder/(kind+".csv")
        f=pd.read_csv(p)
        required={"image_id","n","mode","seed","kind","inter","union","den","iou","dice"}
        assert required<=set(f), f"Missing columns: {p}"
        assert len(f)==count*27 and f.image_id.nunique()==count
        assert not f.duplicated(["image_id","n","mode","seed"]).any()
        assert set(f.n)=={1000,2000,2480} and set(f.seed)=={21,42,123}
        assert set(f["mode"])=={"last","augmentation","consistency"} and f.kind.eq(kind).all()
        assert (f[["inter","union","den"]]>=0).all().all()
        assert (f.inter<=f.union).all() and (2*f.inter<=f.den).all()
        di=float((f.iou-f.inter/f.union.clip(lower=1)).abs().max())
        dd=float((f.dice-2*f.inter/f.den.clip(lower=1)).abs().max())
        assert di<1e-6 and dd<1e-6
        checks.append(dict(kind=kind,rows=len(f),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),max_iou_error=di,max_dice_error=dd))
        frames.append(f[["image_id","n","mode","seed","iou"]])
    all_ids=[set(f.image_id) for f in frames]
    assert all(ids==all_ids[0] for ids in all_ids)
    f=pd.concat(frames,ignore_index=True); results=[]
    for n,g in f.groupby("n"):
        pv=g.groupby(["image_id","mode"]).iou.mean().unstack()
        assert len(pv)==count and not pv.isna().any().any()
        for other in ["last","augmentation"]:
            d=(pv.consistency-pv[other]).to_numpy()
            rng=np.random.default_rng(42)
            boot=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(1000)])
            ci=np.quantile(boot,[.025,.975])
            e=next(x for x in expected if x["n"]==n and x["comparison"]=="consistency-"+other)
            assert np.isclose(d.mean(),e["delta"],atol=1e-12,rtol=0)
            assert np.allclose(ci,e["ci95"],atol=1e-12,rtol=0)
            seedavg=g.groupby(["seed","mode"]).iou.mean().unstack()
            results.append(dict(n=int(n),comparison="consistency-"+other,delta=float(d.mean()),ci95=ci.tolist(),seed_deltas={int(k):float(v) for k,v in (seedavg.consistency-seedavg[other]).items()}))
    return dict(scope="saved prediction counts, not model inference",records=len(f),checks=checks,effects=results,passed=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--external",action="store_true")
    p.add_argument("--report",type=Path,default=Path(__file__).resolve().parents[1]/"research/evidence/final_v3_report.json")
    a=p.parse_args()
    print(json.dumps(audit(a.folder,json.loads(a.report.read_text()),a.external),indent=2))
