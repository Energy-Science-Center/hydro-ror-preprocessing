"""
Scale RoR capacity-factor profiles so that monthly RoR generation matches BFE statistics.

Only used for the 2025 calibration of the CentIv model, never for the climate scenarios
(2030, 2040, 2050). The RoR profiles come from a climate-model run: even the climate year that best
matches 2025 is not the weather actually observed in 2025. To calibrate against the observed
year, the RoR profiles of that climate year are scaled to the BFE statistics of 2025.

Target per calendar month m:
    T_m = BFE run-of-river generation (ogd35, 'Erzeugung_Laufwerk_GWh')
          - generation of RoR units that are not in the profile file (e.g. cascade units,
            given as a monthly CSV)

Method: one scaling factor for all units, varying smoothly in time. Factors are defined at
mid-month and linearly interpolated to each day (cyclic over the year, so no jump at the year
boundary). Scaled capacity factors are capped at 1. The mid-month factors are iterated until
every calendar month hits its target, cap included.

Inputs are the RoR-only deliverable files written by run_ror_scenarios.py; outputs keep the same
unit names, profile numbers and file layout, so they replace the unscaled files one-to-one.

Usage (from ror/scripts):
    python scale_ror_profiles_to_bfe.py <in_dir> <out_dir> <year> <bfe_ogd35_csv> [<other_ror_monthly_csv>]
"""

import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

GENS_SUFFIX = "_new_gens_RoRonly.csv"
PROFILES_SUFFIX = "_multi_RoRonly.csv"
CAP_COL = "P_gen_max in 2015 (MW)"


def daily_factors(knots: np.ndarray, year: int) -> np.ndarray:
    """Linear interpolation of 12 mid-month factors to the 365 days of a no-leap year, cyclic."""
    days = pd.date_range(f"{year}-01-01", periods=365, freq="D")
    mid = np.array([(pd.Timestamp(year, m, 1) + (pd.Timestamp(year, m, 1) + pd.offsets.MonthEnd(0) - pd.Timestamp(year, m, 1)) / 2).dayofyear - 1
                    for m in range(1, 13)], dtype=float)
    x = np.concatenate([mid - 365, mid, mid + 365])
    y = np.concatenate([knots, knots, knots])
    return np.interp(np.arange(365) + 0.5, x, y), days


def main(in_dir, out_dir, year, bfe_csv, other_csv=None):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    gens_file = next(in_dir.glob(f"*{GENS_SUFFIX}"))
    prof_file = next(in_dir.glob(f"*{PROFILES_SUFFIX}"))
    g = pd.read_csv(gens_file, encoding="utf-8-sig", low_memory=False)
    p = pd.read_csv(prof_file, encoding="utf-8-sig", low_memory=False)
    hours = [str(h) for h in range(1, 8761)]
    stats = ["SUM", "MAX", "MIN", "AVG", "Std Dev"]

    pidx = p.set_index("Profile Number").index
    order = [pidx.get_loc(pid) for pid in g["idProfile"]]
    cf = p[hours].to_numpy(float)[order]                              # units x hours
    cap = g[CAP_COL].to_numpy(float)[:, None]
    month_of_hour = pd.date_range(f"{year}-01-01", periods=8760, freq="h").month.to_numpy()

    b = pd.read_csv(bfe_csv, na_values="NULL")
    bfe = b[b["Jahr"] == year].set_index("Monat")["Erzeugung_Laufwerk_GWh"].reindex(range(1, 13)).to_numpy(float)
    other = np.zeros(12)
    if other_csv:
        other = pd.read_csv(other_csv).iloc[:, 1].to_numpy(float)
    target = bfe - other

    def monthly(knots):
        f_day, _ = daily_factors(knots, year)
        f_hour = np.repeat(f_day, 24)
        e = (np.minimum(cf * f_hour, 1.0) * cap).sum(0)
        return np.bincount(month_of_hour, weights=e, minlength=13)[1:] / 1e3, f_hour

    base, _ = monthly(np.ones(12))
    knots = target / base
    for it in range(500):
        e, f_hour = monthly(knots)
        err = e / target - 1
        if np.abs(err).max() < 1e-7:
            break
        knots = knots * target / e
    print(f"Converged after {it} iterations, max monthly error {np.abs(err).max():.1e}")

    scaled = np.minimum(cf * f_hour, 1.0)
    clipped_share = (cf * f_hour > 1.0).mean()
    out = p.copy()
    inv = np.empty(len(order), dtype=int); inv[order] = np.arange(len(order))
    out[hours] = np.round(scaled[inv], 5)
    out["SUM"] = out[hours].sum(1).round(5); out["MAX"] = out[hours].max(1).round(5); out["MIN"] = out[hours].min(1).round(5)
    out["AVG"] = out[hours].mean(1).round(5); out["Std Dev"] = out[hours].std(1).round(5)
    assert set(stats) <= set(out.columns)

    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / prof_file.name, index=False, encoding="utf-8-sig")
    shutil.copy2(gens_file, out_dir / gens_file.name)
    rep = pd.DataFrame({"Month": range(1, 13), "BFE_RoR_GWh": bfe, "other_RoR_units_GWh": other, "target_GWh": target,
                        "unscaled_GWh": base, "scaled_GWh": e, "mid_month_factor": knots,
                        "mean_daily_factor": pd.Series(daily_factors(knots, year)[0], index=daily_factors(knots, year)[1]).groupby(lambda d: d.month).mean().values})
    rep.loc["Year"] = rep.sum(); rep.loc["Year", ["Month", "mid_month_factor", "mean_daily_factor"]] = np.nan
    rep.to_csv(out_dir / "scaling_factors_and_monthly_totals.csv", index=False)
    print(rep.round(3).to_string())
    print(f"Share of unit-hours capped at CF = 1: {clipped_share:.2%}")

    zip_path = out_dir.parent / f"{out_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(out_dir, arcname=f"{out_dir.name}/")
        for f in (out_dir / prof_file.name, out_dir / gens_file.name, out_dir / "scaling_factors_and_monthly_totals.csv"):
            zf.write(f, arcname=f"{out_dir.name}/{f.name}")
    print(f"Wrote {out_dir} and {zip_path}")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5] if len(sys.argv) > 5 else None)
