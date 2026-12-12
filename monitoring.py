"""Post-selection population checks. These distributions never enter training."""
import numpy as np
import pandas as pd
from models import NUMBERS, CATEGORIES


def drift(first, second, output):
    details, summary = [], []
    for key in NUMBERS + CATEGORIES:
        left, right = first[key], second[key]
        if key in NUMBERS:
            values = np.unique(left.dropna().quantile(np.linspace(0,1,11)))
            if len(values) <= 2:
                cuts = (values[1:] + values[:-1])/2
            else:
                cuts = values[1:-1]
            bins = [-np.inf, *cuts, np.inf]
            left, right = [pd.cut(v,bins).astype("string") for v in (left,right)]
        a,b = [s.fillna("Missing").value_counts(normalize=True) for s in (left,right)]
        shares=pd.concat([a,b],axis=1).fillna(0)
        shares.columns=["share_2019","share_2020"]
        smooth=shares.clip(lower=1e-6)
        smooth=smooth/smooth.sum()
        diff=smooth.share_2020-smooth.share_2019
        psi=float((diff*np.log(smooth.share_2020/smooth.share_2019)).sum())
        summary.append(dict(feature=key,psi=psi,alert=psi>.2,
                            max_share_change=(shares.share_2020-shares.share_2019).abs().max()))
        details.append(shares.rename_axis("bin").reset_index().assign(feature=key))
    pd.concat(details).to_csv(output/"shares.csv",index=False)
    pd.DataFrame(summary).sort_values("psi",ascending=False).to_csv(output/"drift.csv",index=False)
