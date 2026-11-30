"""Report-only comparison of fusion vs. frozen baseline on news-covered cells.

With sparse news (often <1% of stock-days) full cross-section metrics cannot move, so they
cannot answer whether news adds information. This module evaluates the same predictions
restricted to where news was actually active. It never influences model selection.
"""
import numpy as np
import pandas as pd

BOOTSTRAP_SAMPLES=2000
BOOTSTRAP_SEED=20261124


def _ratio(values):
    return float(np.mean(values)/np.std(values)) if len(values)>=2 and np.std(values)>0 else None


def _daily_correlations(prediction,truth,valid,days):
    ic,rank_ic,top10=[],[],[]
    for day in days:
        keep=valid[:,day]
        p,y=prediction[keep,day],truth[keep,day]
        if len(p)>=2 and np.std(p)>0 and np.std(y)>0:
            ic.append(float(np.corrcoef(p,y)[0,1]))
            rank_ic.append(float(np.corrcoef(pd.Series(p).rank(),pd.Series(y).rank())[0,1]))
        if len(p)>=10:
            top10.append(float(np.mean(y[np.argsort(p,kind="stable")[-10:]])))
    return ic,rank_ic,top10


def _paired_day_bootstrap(day_ids,values):
    """Day-clustered bootstrap CI of a mean paired difference; cells on one day are correlated."""
    unique=np.unique(day_ids)
    if len(unique)<2:
        return None
    sums=np.array([values[day_ids==d].sum() for d in unique])
    counts=np.array([(day_ids==d).sum() for d in unique])
    rng=np.random.RandomState(BOOTSTRAP_SEED)
    draws=rng.randint(0,len(unique),size=(BOOTSTRAP_SAMPLES,len(unique)))
    means=sums[draws].sum(1)/counts[draws].sum(1)
    low,high=np.percentile(means,[2.5,97.5])
    return {"low":float(low),"high":float(high),"clusters":int(len(unique)),"samples":BOOTSTRAP_SAMPLES,"seed":BOOTSTRAP_SEED}


def _direction(prediction,truth):
    nonzero=truth!=0
    return float(np.mean(np.sign(prediction[nonzero])==np.sign(truth[nonzero]))) if nonzero.any() else None


def channel_report(final,base,truth,valid,active):
    """final/base/truth: [stocks,days] returns; valid: price/label mask; active: news mask."""
    cells=valid&active
    report={"active_cells":int(cells.sum()),"active_days":int(cells.any(0).sum())}
    if not cells.any():
        return report
    f,b,y=final[cells],base[cells],truth[cells]
    day_ids=np.nonzero(cells)[1]
    se_diff=(f-y)**2-(b-y)**2
    report["cell"]={
        "mse_final":float(np.mean((f-y)**2)),"mse_base":float(np.mean((b-y)**2)),
        "mse_diff":float(np.mean(se_diff)),"mse_diff_ci95":_paired_day_bootstrap(day_ids,se_diff),
        "mae_final":float(np.mean(np.abs(f-y))),"mae_base":float(np.mean(np.abs(b-y))),
        "direction_acc_final":_direction(f,y),"direction_acc_base":_direction(b,y),
        "mean_abs_delta":float(np.mean(np.abs(f-b)))}
    # Cross-section on days where this channel was active: does news change the ranking?
    days=np.nonzero(cells.any(0))[0]
    fic,frank,ftop=_daily_correlations(final,truth,valid,days)
    bic,brank,btop=_daily_correlations(base,truth,valid,days)
    mean=lambda v:float(np.mean(v)) if v else None
    changed=[day for day in days if not np.array_equal(
        np.argsort(final[valid[:,day],day],kind="stable")[-10:],np.argsort(base[valid[:,day],day],kind="stable")[-10:])]
    report["cross_section_on_active_days"]={
        "IC_final":mean(fic),"IC_base":mean(bic),"RankIC_final":mean(frank),"RankIC_base":mean(brank),
        "ICIR_final":_ratio(fic),"ICIR_base":_ratio(bic),
        "top10_mean_return_final":mean(ftop),"top10_mean_return_base":mean(btop),
        "days_top10_changed":len(changed),
        "note":"Spearman via ranks; top10 is an equal-weight diagnostic without costs."}
    return report


def news_subset_metrics(final,base,truth,valid,channel_masks):
    final,base,truth=(np.asarray(v,dtype=np.float64) for v in (final,base,truth))
    valid=np.asarray(valid).astype(bool)
    if final.shape!=base.shape or final.shape!=truth.shape or final.shape!=valid.shape or final.ndim!=2:
        raise ValueError("News subset metrics require matching [stocks,days] arrays.")
    masks={k:np.asarray(v).astype(bool) for k,v in channel_masks.items()}
    if any(m.shape!=final.shape for m in masks.values()):
        raise ValueError("Channel masks must match [stocks,days].")
    result={"evaluation":"report_only_not_used_for_selection",
            "channels":{k:channel_report(final,base,truth,valid,m) for k,m in masks.items()}}
    if masks:
        result["channels"]["any"]=channel_report(final,base,truth,valid,np.logical_or.reduce(list(masks.values())))
    return result


def flat_rows(split,report):
    """Rows for tables/news_subset.csv."""
    rows=[]
    for channel,values in (report or {}).get("channels",{}).items():
        rows.append([split,channel,"active_cells",values["active_cells"],None,None])
        rows.append([split,channel,"active_days",values["active_days"],None,None])
        cell=values.get("cell")
        if cell:
            ci=cell["mse_diff_ci95"] or {}
            rows.append([split,channel,"mse",cell["mse_final"],cell["mse_base"],cell["mse_diff"]])
            rows.append([split,channel,"mse_diff_ci95",ci.get("low"),ci.get("high"),None])
            rows.append([split,channel,"mae",cell["mae_final"],cell["mae_base"],cell["mae_final"]-cell["mae_base"]])
            fa,ba=cell["direction_acc_final"],cell["direction_acc_base"]
            rows.append([split,channel,"direction_acc",fa,ba,fa-ba if fa is not None and ba is not None else None])
        cross=values.get("cross_section_on_active_days")
        if cross:
            for key in ("IC","RankIC","ICIR","top10_mean_return"):
                f,b=cross[key+"_final"],cross[key+"_base"]
                rows.append([split,channel,key+"_active_days",f,b,f-b if f is not None and b is not None else None])
            rows.append([split,channel,"days_top10_changed",cross["days_top10_changed"],None,None])
    return rows
