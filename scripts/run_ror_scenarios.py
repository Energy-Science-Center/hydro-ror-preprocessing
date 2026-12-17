"""
Non-interactive batch runner for the RoR preprocessing pipeline.

Runs the same steps as `python match_wasta_nexuse.py`, but takes the climate
chain and year remapping from scenarios.json in the repo root (copy
scenarios_example.json; not committed) instead of interactive prompts, and writes
each scenario to its own folders so scenarios do not overwrite each other (or the
outputs of earlier runs):

    data/nexuse/database/<scenario>_S2Z_HydroRoR/      RoR-only gens + profiles (deliverable)
    data/nexuse/database/<scenario>_S2Z_HydroRoR.zip   zip of the folder above
    data/nexuse/database/<scenario>_full_outputs/      full gens + profiles, zero-inflow
                                                       check, validation log

Usage (from the scripts/ folder):
    python run_ror_scenarios.py                 # all scenarios
    python run_ror_scenarios.py my_scenario     # selected scenario(s)
"""

import json
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd

from match_wasta_nexuse import MatchWastaNexuse, get_output_filenames

REPO_ROOT = Path(__file__).resolve().parent.parent
PATHS_FILE = REPO_ROOT / "paths.json"
SCENARIOS_FILE = REPO_ROOT / "scenarios.json"


def load_scenarios(path: Path = SCENARIOS_FILE) -> dict:
    """Read {scenario: {nc_file, year_remapping, [cascade_mode], [db_unit_suffix]}} from scenarios.json.

    year_remapping maps a climate year in the NetCDF to a Nexus-e target year.
    JSON keys are strings, so they are converted to int here.
    cascade_mode (default true): detailed hydro cascade (true) or aggregated hydro (false),
    see the README section "Detailed Cascade vs Aggregated Hydro".
    """
    if not path.exists():
        sys.exit(f"{path} not found: copy scenarios_example.json to scenarios.json and fill it in.")
    raw = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    for name, s in raw.items():
        try:
            s["year_remapping"] = {int(k): int(v) for k, v in s["year_remapping"].items()}
        except (KeyError, ValueError):
            sys.exit(f"Scenario '{name}' in {path}: year_remapping must map climate years to target years.")
        if not isinstance(s.setdefault("cascade_mode", True), bool):
            sys.exit(f"Scenario '{name}' in {path}: cascade_mode must be true or false.")
    return raw

# Same plant lists as in match_wasta_nexuse.py
CASCADE_NO_DAM = [300900, 601000, 300500, 300700, 600800]
CASCADE_WITH_DAM = [
    101400, 601100, 104300, 104400, 601500,
    100900, 506100, 103300, 103500, 600500, 400400, 400300,
]

# RoR-only generator columns dropped before saving (same list as match_wasta_nexuse.py)
ROR_ONLY_COLS_TO_DROP = [
    'WASTANum', 'Qturbine (m3/s)', 'Qpump (m3/s)',
    'idRes_up', 'idRes_low', 'cascade_id',
    'HydroAggCH', 'HydroDetailCH', 'Kote (muM)', 'MaxNetHeight (m)',
    'Hydro Cascade ID', 'Expected Annual Gen (GWh)', 'Reservoir Name',
    'Reservoir Volume (m^3)', 'Assumed Flow Rate (m3/sec)',
    'Time to Empty (hr)', 'Notes Emax/Capacity or RampRate/Capacity',
    'RampRate (% Pmax per minute)',
]


def db_ascii(text: str) -> str:
    """Spell names like the Nexus-e DB: ä/ö/ü -> ae/oe/ue, other accents dropped (à -> a, ô -> o)."""
    for a, b in {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"}.items():
        text = text.replace(a, b)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def rename_for_db(df_gens: pd.DataFrame, df_profiles: pd.DataFrame, suffix: str):
    """Rename RoR units '<plant>_<year>' to '<plant>_<suffix>' with DB spelling, in the gens
    (Gen_ID, name, ZE-Name Wasserstatistik_1) and in the matching profile names.

    Applied only to the RoR-only deliverables: the pipeline itself reads the target year
    from the '_<year>' name ending.
    """
    old = df_gens["name"]
    new = old.str.replace(r"_\d{4}$", "", regex=True).map(db_ascii) + f"_{suffix}"
    mapping = dict(zip(old, new))
    df_gens = df_gens.copy()
    df_gens["Gen_ID"] = "CH_Hydro_RoR_" + new
    if "ZE-Name Wasserstatistik_1" in df_gens:
        df_gens["ZE-Name Wasserstatistik_1"] = df_gens["ZE-Name Wasserstatistik_1"].map(lambda v: mapping.get(v, v))
    df_gens["name"] = new
    profile_map = {f"inflow_CH_Hydro_RoR_{o}": f"inflow_CH_Hydro_RoR_{n}" for o, n in mapping.items()}
    df_profiles = df_profiles.copy()
    df_profiles["Name"] = df_profiles["Name"].map(lambda v: profile_map.get(v, v))
    assert df_gens["Gen_ID"].is_unique, "renaming produced duplicate Gen_IDs"
    return df_gens, df_profiles


def banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def run_scenario(scenario: str, nc_file: str, year_remapping: dict, cascade_mode: bool = True,
                 db_unit_suffix: str = None) -> None:
    paths = json.load(open(PATHS_FILE))
    if "nexuse_db_filename" not in paths:
        sys.exit(f"Set 'nexuse_db_filename' (Nexus-e database file in <path_data_nexuse>/database) in {PATHS_FILE}")
    nexuse_db_filename = paths["nexuse_db_filename"]
    path_nexuse_db = Path(paths["path_data_nexuse"]) / "database"
    deliver_dir = path_nexuse_db / f"{scenario}_S2Z_HydroRoR"
    full_dir = path_nexuse_db / f"{scenario}_full_outputs"
    deliver_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)
    output_files = get_output_filenames(nexuse_db_filename)

    banner(f"Scenario {scenario}")
    print(f"  NetCDF:         {nc_file}")
    print(f"  Nexus-e DB:     {nexuse_db_filename}")
    print(f"  Year remapping: {year_remapping}")
    print(f"  Hydro mode:     {'detailed cascade' if cascade_mode else 'aggregated'}")
    print(f"  Outputs:        {deliver_dir}\n                  {full_dir}")

    if cascade_mode:
        plants_to_exclude = CASCADE_NO_DAM + CASCADE_WITH_DAM
        cascade_ror_candidates = []
    else:
        plants_to_exclude = CASCADE_WITH_DAM
        cascade_ror_candidates = CASCADE_NO_DAM

    match = MatchWastaNexuse(str(PATHS_FILE), nc_file, nexuse_db_filename)

    # Only the remapped source years are used downstream; load just those years of
    # 'gen' into memory instead of reading the full multi-decade file per plant.
    ds_full = match.ds_hydropower_generation
    match.ds_hydropower_generation = (
        ds_full[["gen"]].sel(time=ds_full.time.dt.year.isin(list(year_remapping))).load()
    )
    ds_full.close()

    df_zero = match.check_zero_inflow_plants(output_csv=False)
    df_zero.to_csv(full_dir / f"zero_inflow_check_{scenario}.csv", index=False)

    banner("Step 1: Creating expanded generator list from WASTA...")
    df_gens_ror_new = match.create_wasta_nexuse_ror_gens_db(
        years_to_process=None,
        plants_to_exclude=plants_to_exclude,
        year_remapping=year_remapping,
        cascade_ror_candidates=cascade_ror_candidates,
    )
    if df_gens_ror_new.empty:
        raise RuntimeError("No RoR generators were created.")

    banner("Step 2: Updating profiles database...")
    df_profiles_updated = match.update_profiles_db(df_gens_ror_new, nexuse_db_filename)

    banner("Step 3: Assigning profile numbers to generators...")
    df_gens_updated = match.update_gens_profile_number(
        df_gens_ror_new,
        df_profiles_updated,
        plants_to_preserve_wasta_nums=plants_to_exclude if cascade_mode else [],
    )

    banner("Step 4: Calculating and saving filled profiles...")
    output_profiles_path = full_dir / output_files["profiles"]
    skipped_gen_ids = match.create_and_save_filled_profiles(
        df_gens_updated,
        df_profiles_updated,
        df_gens_ror_new,
        output_profiles_path,
        year_remapping=year_remapping,
    ) or []

    skipped_cap = df_gens_ror_new.loc[
        df_gens_ror_new["Gen_ID"].isin(skipped_gen_ids), "P_gen_max in 2015 (MW)"
    ].sum()
    if skipped_gen_ids:
        print(f"\n  Removing {len(skipped_gen_ids)} generators with no nc profile from the generator table...")
        df_gens_updated = df_gens_updated[~df_gens_updated["Gen_ID"].isin(skipped_gen_ids)].reset_index(drop=True)
        df_gens_ror_new = df_gens_ror_new[~df_gens_ror_new["Gen_ID"].isin(skipped_gen_ids)].reset_index(drop=True)
    final_ror_cap = df_gens_updated.loc[
        df_gens_updated["Gen_ID"].str.startswith("CH_Hydro_RoR", na=False), "P_gen_max in 2015 (MW)"
    ].sum()
    print(f"  [9] Dropped (zero/missing inflow):     {skipped_cap:.1f} MW  ({len(skipped_gen_ids)} plant-years)")
    print(f"  [10] FINAL installed RoR capacity:     {final_ror_cap:.1f} MW (summed over all target years)")

    banner("Step 5: Saving generator list...")
    gens_output_path = full_dir / output_files["gens"]
    df_gens_updated.to_csv(gens_output_path, index=False, encoding="utf-8-sig")
    print(f"✓ Generator list saved: {gens_output_path}")

    banner("Step 6: Creating RoR-only subset files...")
    df_rors_all = df_gens_updated[df_gens_updated["Gen_ID"].str.startswith("CH_Hydro_RoR", na=False)].copy()
    new_ids = df_gens_ror_new["Gen_ID"].tolist()
    df_rors_new = df_rors_all[df_rors_all["Gen_ID"].isin(new_ids)].copy()
    df_rors_preserved = df_rors_all[~df_rors_all["Gen_ID"].isin(new_ids)].copy()
    if cascade_mode and not df_rors_preserved.empty:
        print(f"  [Cascade mode] Excluding {len(df_rors_preserved)} preserved cascade plants from RoR-only file.")
        df_rors_preserved = pd.DataFrame()
    df_rors_reordered = pd.concat([df_rors_new, df_rors_preserved], ignore_index=True)
    print(f"  RoR generators in RoR-only file: {len(df_rors_reordered)} "
          f"(new WASTA: {len(df_rors_new)}, preserved: {len(df_rors_preserved)})")

    df_rors_out = df_rors_reordered.drop(columns=[c for c in ROR_ONLY_COLS_TO_DROP if c in df_rors_reordered.columns])

    df_profiles_full = pd.read_csv(output_profiles_path)
    df_profiles_ror = df_profiles_full[df_profiles_full["Profile Number"].isin(df_rors_reordered["idProfile"])].copy()
    non_ror = df_profiles_ror[~df_profiles_ror["Name"].str.contains("_RoR_", na=False)]
    if not non_ror.empty:
        print(f"  ⚠️  Removing {len(non_ror)} non-RoR profiles from RoR-only file: {non_ror['Name'].tolist()}")
        df_profiles_ror = df_profiles_ror[df_profiles_ror["Name"].str.contains("_RoR_", na=False)]
    profile_order = {pid: i for i, pid in enumerate(df_rors_reordered["idProfile"].dropna().unique())}
    df_profiles_ror["sort_order"] = df_profiles_ror["Profile Number"].map(profile_order)
    df_profiles_ror = df_profiles_ror.sort_values("sort_order").drop(columns=["sort_order"])

    if db_unit_suffix:
        df_rors_out, df_profiles_ror = rename_for_db(df_rors_out, df_profiles_ror, db_unit_suffix)
        print(f"  ✓ Renamed RoR units to DB convention: CH_Hydro_RoR_<plant>_{db_unit_suffix} (ASCII spelling), "
              f"e.g. {df_rors_out['Gen_ID'].iloc[0]}")
    gens_ror_path = deliver_dir / output_files["gens_ror"]
    df_rors_out.to_csv(gens_ror_path, index=False, encoding="utf-8-sig")
    print(f"  ✓ Saved RoR-only generators: {gens_ror_path}")

    profiles_ror_path = deliver_dir / output_files["profiles_ror"]
    df_profiles_ror.to_csv(profiles_ror_path, index=False, encoding="utf-8-sig")
    print(f"  ✓ Saved RoR-only profiles: {profiles_ror_path} ({len(df_profiles_ror)} rows)")

    zip_path = path_nexuse_db / f"{deliver_dir.name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(deliver_dir, arcname=f"{deliver_dir.name}/")
        for f in (profiles_ror_path, gens_ror_path):
            zf.write(f, arcname=f"{deliver_dir.name}/{f.name}")
    print(f"  ✓ Zipped deliverable: {zip_path}")

    banner("Step 7: Validating RoR profile assignments...")
    log_dir = Path(match.path_data_nexuse) / "validation_logs"
    logs_before = set(log_dir.glob("*.txt")) if log_dir.exists() else set()
    match.robust_validate_ror(
        gens_csv_path=gens_output_path,
        profiles_csv_path=output_profiles_path,
        year_remapping=year_remapping,
        max_distance_km=20.0,
    )
    for log in sorted(set(log_dir.glob("*.txt")) - logs_before):
        shutil.copy2(log, full_dir / f"{scenario}_{log.name}")

    banner(f"✓ Scenario {scenario} complete")


if __name__ == "__main__":
    scenarios = load_scenarios()
    selected = sys.argv[1:] or list(scenarios)
    unknown = [s for s in selected if s not in scenarios]
    if unknown:
        sys.exit(f"Unknown scenario(s): {unknown}. Available: {list(scenarios)}")
    for name in selected:
        run_scenario(name, **scenarios[name])
