"""
Plant-by-plant consistency check between two RoR NetCDFs of the same climate chain (e.g. rcp26 vs rcp85).

Both scenarios share the historical forcing, so in their common historical period each plant's
daily generation should be (almost) identical in the two files. A plant whose series correlates
poorly with its own counterpart but well with another plant points to a plant<->series mix-up.

Usage (from ror/scripts):
    python check_rcp_consistency.py <nc_a> <nc_b> <out_csv> <start_year> <end_year> [threshold=0.5]

<start_year>-<end_year> must lie in the historical period shared by both files.
"""

import sys

import numpy as np
import pandas as pd
import xarray as xr


def daily_gen(nc, start, end):
    ds = xr.open_dataset(nc)
    g = ds.gen.sel(time=slice(f"{start}-01-01", f"{end}-12-31")).load()
    has_area = "catchment_area_km2" in ds
    ds.close()
    df = g.to_pandas()                                          # time x plant
    return df.resample("D").sum() * 1e6 / 1e3, has_area         # GWh/day (gen is in TW)


def main(nc_a, nc_b, out_csv, start, end, thr=0.5):
    a, area_a = daily_gen(nc_a, start, end)
    b, area_b = daily_gen(nc_b, start, end)
    common = a.columns.intersection(b.columns)
    a, b = a[common], b[common]
    A = (a - a.mean()) / a.std()
    B = (b - b.mean()) / b.std()
    corr_all = (A.T @ B) / (len(A) - 1)                         # plant in a  x  plant in b
    same = pd.Series(np.diag(corr_all.to_numpy()), index=common)
    corr_all = corr_all.fillna(-np.inf)                         # plants with zero output have no correlation
    best = corr_all.idxmax(axis=1)
    out = pd.DataFrame({"plant": common,
                        "mean_GWh_per_yr_a": a.mean().to_numpy() * 365, "mean_GWh_per_yr_b": b.mean().to_numpy() * 365,
                        "corr_same_plant": same.to_numpy(), "best_match_in_b": best.to_numpy(),
                        "best_match_corr": corr_all.max(axis=1).replace(-np.inf, np.nan).to_numpy()})
    out.to_csv(out_csv, index=False)
    bad = out[out.corr_same_plant < thr]
    swapped = bad[bad.best_match_in_b != bad.plant]
    print(f"{len(common)} common plants, {start}-{end}")
    print(f"  correlation with same plant: median {same.median():.4f}, min {same.min():.3f}")
    print(f"  plants with corr < {thr}: {len(bad)} ({len(swapped)} of them match a different plant better)")
    print(f"  annual energy a/b over the period: {a.sum().sum() / b.sum().sum():.4f}")
    print(f"  catchment_area_km2 present: a={area_a}, b={area_b}")
    print(f"  wrote {out_csv}")
    return len(bad)


if __name__ == "__main__":
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    args = sys.argv[1:]
    main(args[0], args[1], args[2], *(int(x) for x in args[3:5]), *(float(x) for x in args[5:6]))
