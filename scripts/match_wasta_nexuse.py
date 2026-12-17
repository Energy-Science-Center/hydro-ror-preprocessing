import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

os.environ["USE_PYGEOS"] = "0"
import geopandas as gpd

MIN_CAPACITY = 5  # Minimum capacity for power plant to be stand alone, otherwise aggregated at bus level
# Position of hour 1 in a profiles row: 'Profile Number', 'Name', 'Country', 'year',
# 'type', 'resolution', 'unit' occupy positions 0-6, so hourly values start at 7.
FIRST_HOUR_COL = 7


class MatchWastaNexuse:
    def __init__(
        self,
        paths_file: str,
        hydropower_generation_filename: str,
        nexuse_db_filename: str,
    ):
        paths = json.load(open(paths_file))
        self.path_data = Path(paths["path_data"])
        self.path_data_nexuse = Path(paths["path_data_nexuse"])
        self.path_data_hydro = self.path_data / "hydropower"

        self.nexuse_db_filename = nexuse_db_filename
        self.ds_hydropower_generation = xr.open_dataset(
            self.path_data_hydro
            / "hydropower_generation"
            / hydropower_generation_filename
        )

        self.df_stats_hydropower_ch = pd.read_excel(
            self.path_data_hydro / "stats_hydropower_ch" / "wasta_2023_updated.xlsx"
        )

        df_hydropower_locations = self.df_stats_hydropower_ch[
            [
                "ZE-Nr",
                "ZE-Name",
                "ZE-Standort",
                "ZE-Kanton",
                "WKA-Typ",
                '("LGENERATOR[MW]"/100)*"PROZ.ANTEILCH"',
                '("PROD.OHNEUMWÄLZBETRIEB-J."/100)*"PROZ.ANTEILCH"',
                "ZE-Erste Inbetriebnahme",
                "ZE-Letzte Inbetriebnahme",
                "ZE-Koordinaten unscharf (Ost)",
                "ZE-Koordinaten unscharf (Nord)",
            ]
        ]
        df_hydropower_locations = df_hydropower_locations.rename(
            {
                "ZE-Nr": "WASTANumber",
                "ZE-Name": "Name",
                "ZE-Standort": "Location",
                "ZE-Kanton": "Canton",
                "WKA-Typ": "Type",
                '("LGENERATOR[MW]"/100)*"PROZ.ANTEILCH"': "Capacity",
                '("PROD.OHNEUMWÄLZBETRIEB-J."/100)*"PROZ.ANTEILCH"': "Expected Annual Gen (GWh)",
                "ZE-Erste Inbetriebnahme": "BeginningOfOperation",
                "ZE-Letzte Inbetriebnahme": "EndOfOperation",
                "ZE-Koordinaten unscharf (Ost)": "_x",
                "ZE-Koordinaten unscharf (Nord)": "_y",
            },
            axis=1,
        ).fillna({"EndOfOperation": 9999})
        self.gdf_hydropower_locations = gpd.GeoDataFrame(
            df_hydropower_locations,
            geometry=gpd.points_from_xy(
                df_hydropower_locations["_x"], df_hydropower_locations["_y"]
            ),
            crs="EPSG:2056",
        )

        self.df_nexuse_profiles = pd.read_excel(
            self.path_data_nexuse / "database" / nexuse_db_filename,
            sheet_name="profiles",
            header=0,
        )
        df_nexuse_bus = pd.read_excel(
            self.path_data_nexuse / "database" / nexuse_db_filename,
            sheet_name="bus",
            header=0,
        )
        self.gdf_nexuse_bus = gpd.GeoDataFrame(
            df_nexuse_bus,
            geometry=gpd.points_from_xy(
                df_nexuse_bus["coord_x"], df_nexuse_bus["coord_y"]
            ),
            crs="EPSG:21781",
        ).to_crs("EPSG:2056")
        self.df_nexuse_gens = pd.read_excel(
            self.path_data_nexuse / "database" / nexuse_db_filename,
            sheet_name="gens",
            header=0,
        ).dropna(subset=["Gen_ID"])
        self.df_nexuse_gens["GenNum"] = self.df_nexuse_gens["GenNum"].astype(int)


    def create_wasta_nexuse_ror_gens_db(
        self,
        years_to_process: list = None,
        plants_to_exclude: list = None,
        year_remapping: dict = None,
        cascade_ror_candidates: list = None,
    ) -> pd.DataFrame:
        """
        Creates a pandas DataFrame containing rows of RoR power plants information,
        updated with the WASTA database and compliant with the Nexus-e database format.

        MODIFIED: This version allows:
        - Specifying a list of years to process.
        - Providing a dictionary to remap source years to target years.
        - Providing a list of WASTA Numbers (ZE-Nr) for RoR plants to exclude.
        - Providing a list of cascade RoR candidate WASTA numbers (non-cascade mode
          only) that should bypass the Dam-reference filter and the nc-file check so
          they can be assigned standalone RoR profiles.

        Parameters
        ----------
        years_to_process : list, optional
            A list of integer years to process. Used if 'year_remapping' is None.
        plants_to_exclude : list, optional
            A list of RoR plant WASTA Numbers (ZE-Nr) to exclude from the output.
        year_remapping : dict, optional
            A dictionary mapping source years from the .nc file to target years
            for the output files ({source_year: target_year}). Takes precedence over
            'years_to_process'.
        cascade_ror_candidates : list, optional
            WASTA numbers of cascade plants that have no Dam generator accounting for
            their water. In non-cascade mode these are exempt from the Dam-reference
            filter and the nc-file existence check so they receive standalone profiles.
        """

        df_nexuse_gens_hydro = self.df_nexuse_gens[
            self.df_nexuse_gens["Gen_ID"].str.startswith("CH_Hydro")
        ]
        df_nexuse_gens_ch = self.df_nexuse_gens[self.df_nexuse_gens["Country"] == "CH"]
        df_nexuse_gens_ch_ror = df_nexuse_gens_ch[df_nexuse_gens_ch["SubType"] == "RoR"]

        wasta_to_exclude = self.df_stats_hydropower_ch[
            (
                self.df_stats_hydropower_ch["ZE-Name"].isin(
                    df_nexuse_gens_ch.loc[
                        df_nexuse_gens_ch["SubType"] == "Dam",
                        [
                            "ZE-Name Wasserstatistik_1",
                            "ZE-Name Wasserstatistik_2",
                            "ZE-Name Wasserstatistik_3",
                            "ZE-Name Wasserstatistik_4",
                        ],
                    ].values.flatten()
                )
            )
            & (self.df_stats_hydropower_ch["WKA-Typ"] == "L")
        ]

        # In non-cascade mode, cascade_ror_candidates are plants with no Dam generator
        # accounting for their water. Exempt them from the Dam-reference filter so they
        # can receive standalone RoR profiles.
        if cascade_ror_candidates:
            exempted_mask = wasta_to_exclude["ZE-Nr"].isin(cascade_ror_candidates)
            exempted_rows = wasta_to_exclude[exempted_mask]
            wasta_to_exclude = wasta_to_exclude[~exempted_mask]
            if not exempted_rows.empty:
                exempted_nums = exempted_rows["ZE-Nr"].tolist()
                print(f"[Non-cascade mode] Exempted {len(exempted_nums)} cascade RoR candidates from Dam-reference filter:")
                for num in exempted_nums:
                    name_match = self.gdf_hydropower_locations.loc[
                        self.gdf_hydropower_locations["WASTANumber"] == num, "Name"
                    ]
                    name = name_match.iloc[0] if not name_match.empty else "unknown"
                    print(f"  - {name} (WASTANumber: {num})")

        # Handle manual plant exclusion and add print statement
        initial_ror_plants = self.gdf_hydropower_locations.copy()
        if plants_to_exclude:
            excluded_plant_names = initial_ror_plants[
                initial_ror_plants["WASTANumber"].isin(plants_to_exclude)
            ]["Name"].tolist()

            print(f"Excluding {len(plants_to_exclude)} user-specified RoR plants:")
            for num in plants_to_exclude:
                name_match = initial_ror_plants.loc[initial_ror_plants["WASTANumber"] == num, "Name"]
                name = name_match.iloc[0] if not name_match.empty else f"WASTANumber {num}"
                print(f"  - {name} (WASTANumber: {num})")

            initial_ror_plants = initial_ror_plants[
                ~initial_ror_plants["WASTANumber"].isin(plants_to_exclude)
            ]

            # Excluded plants and their total capacity
            excluded_plants_detail = self.gdf_hydropower_locations[
                self.gdf_hydropower_locations["WASTANumber"].isin(plants_to_exclude)
                & (self.gdf_hydropower_locations["Type"] == "L")
            ][["Name", "WASTANumber", "Capacity"]].sort_values("Capacity", ascending=False)
            print(excluded_plants_detail.to_string())
            print(f"Total excluded cascade capacity: {excluded_plants_detail['Capacity'].sum():.1f} MW")

        # Capacity audit: RoR capacity kept or dropped at each step, [0]-[10]
        wasta_ror_all = self.gdf_hydropower_locations[self.gdf_hydropower_locations["Type"] == "L"]
        print("\n" + "="*60)
        print("  CAPACITY AUDIT")
        print("="*60)
        print(f"  [0] WASTA baseline (all L-type):       {wasta_ror_all['Capacity'].sum():.1f} MW      ({len(wasta_ror_all)} plants)")

        after_exclude = initial_ror_plants[initial_ror_plants["Type"] == "L"]
        print(f"  [1] After user exclusions:             {after_exclude['Capacity'].sum():.1f} MW  ({len(after_exclude)} plants)")

        dam_filter_dropped = initial_ror_plants[initial_ror_plants["WASTANumber"].isin(wasta_to_exclude["ZE-Nr"])]
        print(f"  [2] Dropped by Dam-reference filter:   {dam_filter_dropped['Capacity'].sum():.1f} MW  ({len(dam_filter_dropped)} plants)")

        # Build the nc-presence mask. cascade_ror_candidates are also admitted even if
        # absent from the nc file — get_profile_generator will return success=False for
        # them and they will be dropped cleanly in Step 4.
        nc_wasta_nums = set(self.ds_hydropower_generation.hydropower.values)
        in_nc = initial_ror_plants["WASTANumber"].isin(nc_wasta_nums)
        if cascade_ror_candidates:
            extra = initial_ror_plants["WASTANumber"].isin(cascade_ror_candidates)
            not_in_nc = initial_ror_plants.loc[extra & ~in_nc, ["Name", "WASTANumber"]]
            if not not_in_nc.empty:
                print(f"[Non-cascade mode] {len(not_in_nc)} cascade RoR candidate(s) not found in nc file — will be dropped if no profile can be assigned:")
                for _, row in not_in_nc.iterrows():
                    print(f"  - {row['Name']} (WASTANumber: {int(row['WASTANumber'])})")
            in_nc = in_nc | extra

        after_dam_filter = initial_ror_plants[(~initial_ror_plants["WASTANumber"].isin(wasta_to_exclude["ZE-Nr"])) & (initial_ror_plants["Type"] == "L")]
        not_in_nc_plants = after_dam_filter[~in_nc[after_dam_filter.index]]
        in_nc_plants = after_dam_filter[in_nc[after_dam_filter.index]]
        print(f"  [3] Dropped (not in nc file):          {not_in_nc_plants['Capacity'].sum():.1f} MW  ({len(not_in_nc_plants)} plants)")
        print(f"  [4] Entering spatial join:             {in_nc_plants['Capacity'].sum():.1f} MW  ({len(in_nc_plants)} plants)")
        if not not_in_nc_plants.empty:
            print("      Plants missing from nc file:")
            for _, r in not_in_nc_plants.sort_values("Capacity", ascending=False).iterrows():
                print(f"        - {r['Name']} (WASTANumber: {int(r['WASTANumber'])}, {r['Capacity']:.1f} MW)")

        gdf_ror_loc_with_bus = (
            gpd.sjoin_nearest(
                initial_ror_plants[
                    in_nc
                    & (~initial_ror_plants["WASTANumber"].isin(wasta_to_exclude["ZE-Nr"]))
                ],
                self.gdf_nexuse_bus.loc[
                    self.gdf_nexuse_bus["node_id"].isin(df_nexuse_gens_hydro["NodeId"]),
                    [
                        "TO USE Node Codes", "TO USE Node Names", "node_id",
                        "node_number", "Canton Name", "canton", "geometry",
                    ],
                ],
                distance_col="dist_node",
            )
            .rename(
                columns={
                    "Name": "name", "Capacity": "P_gen_max in 2015 (MW)",
                    "BeginningOfOperation": "start_year", "EndOfOperation": "end_year (50yrNucl)",
                    "TO USE Node Codes": "NodeCode", "TO USE Node Names": "NodeName",
                    "node_id": "NodeId", "node_number": "AfemNodeNum", "canton": "CantonCode",
                    "Canton": "Canton Plant", "Canton Name": "Canton",
                }
            )
            .drop(columns=["index_right"])
        )

        # <<< CHANGE START: Handle year selection and remapping >>>
        all_available_years = np.unique(self.ds_hydropower_generation.time.dt.year)
        df_years = pd.DataFrame()

        if year_remapping:
            print("Applying custom year remapping.")
            source_years = list(year_remapping.keys())
            valid_source_years = [y for y in source_years if y in all_available_years]
            invalid_source_years = set(source_years) - set(valid_source_years)
            if invalid_source_years:
                print(f"[WARNING] The following source years for remapping were not found and will be skipped: {sorted(list(invalid_source_years))}")
            if not valid_source_years:
                raise ValueError("None of the source years for remapping are available in the dataset.")
            df_years['source_year'] = valid_source_years
            df_years['target_year'] = df_years['source_year'].map(year_remapping)
            print("Year mapping to be used (Source Year -> Target Year):")
            print(df_years.to_string(index=False))

        elif years_to_process:
            valid_years = [y for y in years_to_process if y in all_available_years]
            invalid_years = set(years_to_process) - set(valid_years)
            if invalid_years:
                print(f"[WARNING] The following requested years were not found and will be skipped: {sorted(list(invalid_years))}")
            if not valid_years:
                raise ValueError("None of the requested years are available in the generation dataset.")
            df_years['source_year'] = valid_years
            df_years['target_year'] = valid_years
        else:
            df_years['source_year'] = all_available_years
            df_years['target_year'] = all_available_years

        available_years = df_years['source_year'].values
        print(f"Using {len(available_years)} years of source data for RoR profiles: {available_years}")
        # <<< CHANGE END >>>

        df_standalone = gdf_ror_loc_with_bus[gdf_ror_loc_with_bus["P_gen_max in 2015 (MW)"] >= MIN_CAPACITY].copy()
        if not df_standalone.empty:
            df_standalone["key"] = 1
            df_years_to_merge = df_years.copy()
            df_years_to_merge["key"] = 1
            df_standalone_expanded = df_standalone.merge(df_years_to_merge, on="key").drop("key", axis=1)

            df_standalone_expanded["plant_name_clean"] = df_standalone_expanded["name"].str.replace(" ", "", regex=False)
            df_standalone_expanded["name"] = df_standalone_expanded["plant_name_clean"] + "_" + df_standalone_expanded["target_year"].astype(str)
            df_standalone_expanded["Gen_ID"] = "CH_Hydro_RoR_" + df_standalone_expanded["name"]
            df_standalone_expanded["start_year"] = df_standalone_expanded["target_year"]
            df_standalone_expanded["end_year (50yrNucl)"] = df_standalone_expanded["target_year"] + 9
            df_standalone_expanded["ZE-Name Wasserstatistik_1"] = df_standalone_expanded["name"]

        unique_item = lambda list_items: np.unique(list_items).item()
        df_aggregated_nodes = (
            gdf_ror_loc_with_bus[gdf_ror_loc_with_bus["P_gen_max in 2015 (MW)"] < MIN_CAPACITY]
            .groupby("NodeId")
            .agg(
                {
                    "WASTANumber": list, "name": list, "P_gen_max in 2015 (MW)": "sum",
                    "NodeName": unique_item, "NodeCode": unique_item, "AfemNodeNum": unique_item,
                    "Canton": unique_item, "CantonCode": unique_item, "start_year": "min",
                    "Expected Annual Gen (GWh)": "sum", "dist_node": "mean",
                }
            )
            .reset_index()
        )
        if not df_aggregated_nodes.empty:
            df_aggregated_nodes = df_aggregated_nodes[df_aggregated_nodes["P_gen_max in 2015 (MW)"] >= MIN_CAPACITY]

            standalone_cap = gdf_ror_loc_with_bus[gdf_ror_loc_with_bus["P_gen_max in 2015 (MW)"] >= MIN_CAPACITY]["P_gen_max in 2015 (MW)"].sum()
            standalone_n = (gdf_ror_loc_with_bus["P_gen_max in 2015 (MW)"] >= MIN_CAPACITY).sum()

            small_plants = gdf_ror_loc_with_bus[gdf_ror_loc_with_bus["P_gen_max in 2015 (MW)"] < MIN_CAPACITY]
            small_total = small_plants["P_gen_max in 2015 (MW)"].sum()

            agg_surviving_cap = df_aggregated_nodes["P_gen_max in 2015 (MW)"].sum() if not df_aggregated_nodes.empty else 0.0
            agg_dropped_cap = small_total - agg_surviving_cap

            print(f"  [5] Standalone (>= {MIN_CAPACITY} MW):          {standalone_cap:.1f} MW  ({standalone_n} plants)")
            print(f"  [6] Small plants entering aggregation: {small_total:.1f} MW  ({len(small_plants)} plants)")
            print(f"  [7] Surviving after aggregation:       {agg_surviving_cap:.1f} MW")
            print(f"  [8] Dropped (agg still < {MIN_CAPACITY} MW):    {agg_dropped_cap:.1f} MW")

            df_aggregated_nodes["key"] = 1
            df_years_to_merge = df_years.copy()
            df_years_to_merge["key"] = 1
            df_aggregated_expanded = df_aggregated_nodes.merge(df_years_to_merge, on="key").drop("key", axis=1)

            # Record the member plant names while "name" still holds the list of names;
            # it is overwritten with the aggregate's own name just below.
            df_aggregated_expanded["Notes"] = df_aggregated_expanded["name"].apply(lambda names: ", ".join(names))
            df_aggregated_expanded["agg_name_clean"] = "Agg_" + df_aggregated_expanded["NodeId"].str.replace("CH_", "", regex=False)
            df_aggregated_expanded["name"] = df_aggregated_expanded["agg_name_clean"] + "_" + df_aggregated_expanded["target_year"].astype(str)
            df_aggregated_expanded["Gen_ID"] = "CH_Hydro_RoR_" + df_aggregated_expanded["name"]
            df_aggregated_expanded["start_year"] = df_aggregated_expanded["target_year"]
            df_aggregated_expanded["end_year (50yrNucl)"] = df_aggregated_expanded["target_year"]
            df_aggregated_expanded["ZE-Name Wasserstatistik_1"] = "~~AGGREGATED~~"

        frames = []
        if 'df_standalone_expanded' in locals() and not df_standalone_expanded.empty:
            frames.append(df_standalone_expanded)
        if 'df_aggregated_expanded' in locals() and not df_aggregated_expanded.empty:
            frames.append(df_aggregated_expanded)
        if not frames:
            print("Warning: No standalone or aggregated plants were created. Returning an empty DataFrame.")
            return pd.DataFrame()
        df_final = pd.concat(frames, ignore_index=True)

        base_gen = df_nexuse_gens_ch_ror.iloc[0]
        df_final = df_final.reset_index(drop=True)

        # ===== FIX: Properly inherit columns from base_gen template =====
        # Step 1: Copy ALL columns from base_gen that don't exist in df_final,
        # using pd.concat to add them all at once and avoid DataFrame fragmentation.
        base_cols_to_copy = [col for col in base_gen.index if col not in df_final.columns]
        if base_cols_to_copy:
            new_cols_df = pd.DataFrame(
                {col: base_gen[col] for col in base_cols_to_copy},
                index=df_final.index,
            )
            df_final = pd.concat([df_final, new_cols_df], axis=1)

        # Step 2: Set RoR-specific values
        df_final["GenNum"] = base_gen["GenNum"] + df_final.index + 1
        df_final["idProfile"] = base_gen["idProfile"] + df_final.index + 1
        df_final["UnitType"] = "Hydro"
        df_final["SubType"] = "RoR"
        df_final["Country"] = "CH"  # All plants are in Switzerland

        # Step 3: Set RoR-specific column values (required for ALL RoR plants)
        df_final["UnitType_2"] = "NonDispatchable"  # RoR plants are non-dispatchable
        df_final["P_pump_max (MW)"] = 0  # RoR plants don't have pumps

        # Step 4: Set storage-related columns to NaN (RoR plants have no storage)
        storage_cols_to_clear = ['Emax Jared', 'Emin', 'E_ini (fraction)', 'HedgeRatio']
        for col in storage_cols_to_clear:
            if col in df_final.columns:
                df_final[col] = np.nan
        # ===== END FIX =====

        # Check for duplicates in Gen_ID and GenNum (idProfile will be assigned later)
        for col in ["Gen_ID", "GenNum"]:
            if not df_final[col].is_unique:
                duplicates = df_final[df_final[col].duplicated(keep=False)].sort_values(col)
                print(f"[WARNING] Duplicate values found in column {col}:")
                print(duplicates[[col, "name"]].head(20))
            else:
                print(f"[OK] All values in {col} are unique.")

        # Note: idProfile check skipped here - values are temporary and will be properly assigned
        # in update_gens_profile_number()

        return df_final

    def update_profiles_db(
        self, df_nexuse_gens_ch_ror_updated: pd.DataFrame, nexuse_db_filename: str
    ) -> pd.DataFrame:
        """Creates a pandas DataFrame containing the profiles (time series) for each
        power plant in the Nexus-e database. These include the updated RoR power plants
        from the WASTA database, for which we assign empty profiles (all 0s). These profiles
        are then saved to an Excel file that would allow to update a Nexus-e database.

        Parameters
        ----------
        df_nexuse_gens_ch_ror_updated : pd.DataFrame
            pandas DataFrame containing updated RoR power plants information and compliant
            with the Nexus-e database format
        nexuse_db_filename : str
            Name of the Nexus-e database file to be updated

        Returns
        -------
        pd.DataFrame
            pandas DataFrame containing profiles for all power plants in Nexus-e database
            and including RoR power plants from the WASTA database (profiles of which are
            empty, filled with 0s)
        """

        def empty_inflow_row(gen_name, row_profile):
            updated_row = row_profile.copy()
            updated_row["Name"] = f"inflow_CH_Hydro_RoR_{gen_name}"
            updated_row[6:8766] = 0
            updated_row[8767:8772] = 0
            return updated_row

        self.df_nexuse_profiles["Old Profile Number"] = self.df_nexuse_profiles[
            "Profile Number"
        ]

        template_row_ror_profile = (
            self.df_nexuse_profiles[
                self.df_nexuse_profiles["Name"].str.startswith("inflow_CH_Hydro_RoR")
            ]
            .iloc[0]
            .copy()
        )

        start_profile_number_ror = template_row_ror_profile["Profile Number"]
        last_profile_number_ror_current = self.df_nexuse_profiles.loc[
            self.df_nexuse_profiles["Name"].str.startswith("inflow_CH_Hydro_RoR"),
            "Profile Number",
        ].iloc[-1]

        last_profile_number_ror_updated = start_profile_number_ror + len(
            df_nexuse_gens_ch_ror_updated
        )

        df_nexuse_profiles_keep_before = self.df_nexuse_profiles.loc[
            self.df_nexuse_profiles["Profile Number"] < start_profile_number_ror
        ].copy()

        df_nexuse_profiles_updated_ror = pd.DataFrame(
            [
                empty_inflow_row(row["name"], template_row_ror_profile)
                for _, row in df_nexuse_gens_ch_ror_updated.iterrows()
            ]
        )
        df_nexuse_profiles_updated_ror["Profile Number"] = list(
            range(start_profile_number_ror, last_profile_number_ror_updated)
        )

        df_nexuse_profiles_keep_after = self.df_nexuse_profiles.loc[
            self.df_nexuse_profiles["Profile Number"] > last_profile_number_ror_current
        ].copy()
        df_nexuse_profiles_keep_after["Profile Number"] = (
            df_nexuse_profiles_keep_after["Profile Number"]
            - last_profile_number_ror_current
            + last_profile_number_ror_updated
            - 1
        )

        df_nexuse_profiles_updated = pd.concat(
            [
                df_nexuse_profiles_keep_before,
                df_nexuse_profiles_updated_ror,
                df_nexuse_profiles_keep_after,
            ],
            ignore_index=True,
        )

        return df_nexuse_profiles_updated

    def update_gens_profile_number(
        self,
        df_nexuse_gens_ch_ror_updated: pd.DataFrame,
        df_nexuse_profiles_updated: pd.DataFrame,
        plants_to_preserve_wasta_nums: list = None,
    ) -> pd.DataFrame:
        """Updates the profile numbers for the power plants in the updated generators
        DataFrame. Preserves specified RoR plants by their WASTA numbers and all Dam and Pump-Open plants.

        Parameters
        ----------
        df_nexuse_gens_ch_ror_updated : pd.DataFrame
            pandas DataFrame containing updated RoR power plants information and compliant
            with the Nexus-e database format
        df_nexuse_profiles_updated : pd.DataFrame
            pandas DataFrame containing profiles for all power plants in Nexus-e database
            and including RoR power plants from the WASTA database (profiles of which are
            empty, filled with 0s)
        plants_to_preserve_wasta_nums : list, optional
            A list of WASTA Numbers (as integers or strings) for RoR plants that should
            be preserved from the original Nexus-e database.

        Returns
        -------
        pd.DataFrame
            pandas DataFrame of Nexus-e generators information, including updated
            RoR power plants from the WASTA database, with updated profile numbers
        """

        # 1. Isolate all non-hydropower plants (these will remain unchanged)
        df_nexuse_gens_unchanged = self.df_nexuse_gens[
            ~self.df_nexuse_gens["Gen_ID"].str.startswith("CH_Hydro")
        ]

        # 2. Isolate all original hydropower plants
        df_nexuse_gens_hydro_original = self.df_nexuse_gens[
            self.df_nexuse_gens["Gen_ID"].str.startswith("CH_Hydro")
        ].copy()

        # 3. First, unconditionally preserve plants specified by the user
        df_hydro_preserved_by_user = pd.DataFrame()
        preserved_indices = []

        if plants_to_preserve_wasta_nums:
            if "WASTANum" not in df_nexuse_gens_hydro_original.columns:
                print("\n[WARNING] 'WASTANum' column not found in the Nexus-e 'gens' sheet. Cannot preserve plants by this criterion.\n")
            else:
                df_nexuse_gens_hydro_original['WASTANum_clean'] = pd.to_numeric(
                    df_nexuse_gens_hydro_original['WASTANum'], errors='coerce'
                )
                df_to_check = df_nexuse_gens_hydro_original.dropna(subset=['WASTANum_clean'])
                df_to_check = df_to_check.copy()
                df_to_check.loc[:, 'WASTANum_clean'] = df_to_check['WASTANum_clean'].astype('Int64')
                plants_to_preserve_int = [int(p) for p in plants_to_preserve_wasta_nums]
                is_preserved_mask = df_to_check["WASTANum_clean"].isin(plants_to_preserve_int)
                df_hydro_preserved_by_user = df_to_check[is_preserved_mask]
                preserved_indices = df_hydro_preserved_by_user.index.tolist()

                if not df_hydro_preserved_by_user.empty:
                    print("\n--- Preserving Existing Nexus-e Hydropower Plants (User Request) ---")
                    print("The following plants from the original Nexus-e database will be KEPT and not replaced:")
                    for _, row in df_hydro_preserved_by_user.iterrows():
                        print(f"  - Preserving: {row.get('name', 'N/A')} (WASTANum: {row.get('WASTANum', 'N/A')}, SubType: {row.get('SubType', 'N/A')})")
                    print("----------------------------------------------------------------------\n")

        # 4. From the REMAINING hydro plants, preserve the Dams and Pumps
        df_remaining_hydro = df_nexuse_gens_hydro_original.drop(index=preserved_indices)
        df_dams_and_pumps_to_keep = df_remaining_hydro[
            df_remaining_hydro["SubType"].isin(["Dam", "Pump-Open"])
        ]

        # 5. Separate preserved hydro into Dam/Pump and RoR
        df_all_preserved_hydro = pd.concat([df_hydro_preserved_by_user, df_dams_and_pumps_to_keep])
        if 'WASTANum_clean' in df_all_preserved_hydro.columns:
            df_all_preserved_hydro = df_all_preserved_hydro.drop(columns=['WASTANum_clean'])

        # Separate Dam/Pump from preserved RoR
        df_dams_pumps = df_all_preserved_hydro[
            df_all_preserved_hydro["SubType"].isin(["Dam", "Pump-Open"])
        ]
        df_preserved_rors = df_all_preserved_hydro[
            df_all_preserved_hydro["SubType"] == "RoR"
        ]

        # 6. Assemble the final generator list in order:
        #    Dam/Pump → New RoR → Preserved RoR → Non-hydro
        df_nexuse_gens_updated = pd.concat(
            [
                df_dams_pumps,                  # Dam and Pump-Open first
                df_nexuse_gens_ch_ror_updated,  # New RoR from WASTA
                df_preserved_rors,              # Preserved RoR last among hydro
                df_nexuse_gens_unchanged,       # Non-hydro plants
            ],
            ignore_index=True
        )

        print("\n--- Generator List Assembly Order ---")
        print(f"  1. Dam and Pump-Open plants: {len(df_dams_pumps)}")
        print(f"  2. New RoR from WASTA: {len(df_nexuse_gens_ch_ror_updated)}")
        print(f"  3. Preserved RoR: {len(df_preserved_rors)}")
        print(f"  4. Non-hydro plants: {len(df_nexuse_gens_unchanged)}")
        print(f"  Total generators: {len(df_nexuse_gens_updated)}")
        print("--------------------------------------\n")

        # 7. Update profile numbers for the entire list
        
        df_nexuse_gens_updated['idProfile_clean'] = pd.to_numeric(df_nexuse_gens_updated['idProfile'], errors='coerce').astype('Int64')
        df_nexuse_profiles_updated['Old Profile Number_clean'] = pd.to_numeric(df_nexuse_profiles_updated['Old Profile Number'], errors='coerce').astype('Int64')
        
        # Update profiles for NEW RoR plants
        print("\n--- Debugging NEW RoR profile assignment ---")
        new_ror_mask = df_nexuse_gens_updated['Gen_ID'].isin(df_nexuse_gens_ch_ror_updated['Gen_ID'])

        # Function to safely lookup profile with detailed error reporting
        def safe_profile_lookup(row):
            profile_name = f"inflow_CH_Hydro_RoR_{row['name']}"
            matches = df_nexuse_profiles_updated.loc[
                df_nexuse_profiles_updated["Name"] == profile_name,
                "Profile Number"
            ]
            if len(matches) == 0:
                print(f"  [ERROR] No profile found for generator '{row['name']}' (looking for '{profile_name}')")
                return np.nan
            elif len(matches) > 1:
                print(f"  [ERROR] Multiple profiles found for generator '{row['name']}': {matches.tolist()}")
                return matches.iloc[0]
            else:
                return matches.item()

        df_nexuse_gens_updated.loc[new_ror_mask, "idProfile"] = (
            df_nexuse_gens_updated.loc[new_ror_mask].apply(safe_profile_lookup, axis=1).tolist()
        )
        print("--- End debugging ---\n")

        # Create a clean, UNIQUE mapping for the preserved plants 
        # By dropping duplicates, we guarantee the index will be unique, preventing the crash.
        profile_map_df = df_nexuse_profiles_updated.drop_duplicates(subset=['Old Profile Number_clean'])
        profile_map = profile_map_df.set_index('Old Profile Number_clean')['Profile Number']
        # <<< FIX END >>>
        
        # Update profiles for PRESERVED plants using the clean ID and the unique map
        preserved_mask = ~df_nexuse_gens_updated['Gen_ID'].isin(df_nexuse_gens_ch_ror_updated['Gen_ID'])
        df_nexuse_gens_updated.loc[preserved_mask, 'idProfile'] = df_nexuse_gens_updated.loc[preserved_mask, 'idProfile_clean'].map(profile_map)
        
        
        # Check for missing mapped profiles
        # Only flag NEW RoR generators with missing profiles as errors
        # Preserved generators and dispatchable generators can have NaN idProfile (expected)
        missing_profiles = df_nexuse_gens_updated[df_nexuse_gens_updated['idProfile'].isna()]

        if not missing_profiles.empty:
            # Check if any are NEW RoR generators (unexpected)
            new_ror_missing = missing_profiles[
                missing_profiles['Gen_ID'].isin(df_nexuse_gens_ch_ror_updated['Gen_ID'])
            ]

            if not new_ror_missing.empty:
                print(f"\n[ERROR] {len(new_ror_missing)} NEW RoR generators failed to get profile assignments:")
                print(new_ror_missing[['Gen_ID', 'name', 'SubType', 'Country']].to_string())
                print()

            # Count expected NaN values (preserved + dispatchable)
            preserved_missing = missing_profiles[
                (~missing_profiles['Gen_ID'].isin(df_nexuse_gens_ch_ror_updated['Gen_ID'])) &
                (missing_profiles['SubType'] == 'RoR')
            ]
            dispatchable_missing = missing_profiles[
                ~missing_profiles['SubType'].isin(['RoR', 'Dam', 'Pump-Open'])
            ]

            if not preserved_missing.empty or not dispatchable_missing.empty:
                print(f"\n[INFO] {len(missing_profiles)} generators have NaN idProfile (expected):")
                print(f"  - {len(preserved_missing)} preserved RoR generators (user removed profiles)")
                print(f"  - {len(dispatchable_missing)} dispatchable generators (don't need profiles)")
                print()

        # 8. Clean up temporary columns and re-number all generators sequentially
        df_nexuse_gens_updated = df_nexuse_gens_updated.drop(columns=['idProfile_clean'])
        df_nexuse_gens_updated["GenNum"] = list(
            range(1, len(df_nexuse_gens_updated) + 1)
        )
        
        # 9. Standardize NodeNames: remove incremental suffixes after voltage level (e.g., _221, _222 -> _220)
        # This fixes cases where preserved plants had non-standard numbering
        # 9. Standardize NodeId: remove incremental suffixes after voltage level
        # This fixes cases where preserved plants had non-standard numbering in NodeId
        # Examples: CH_<Node>_221 -> CH_<Node>_220, CH_<Node>_222 -> CH_<Node>_220

        def standardize_node_id(node_id):
            """Standardizes NodeId by removing incremental digits after voltage levels."""
            if pd.isna(node_id):
                return node_id
            node_id = str(node_id)
    
            import re
            # Pattern matches: _XXY where XX is 2-3 digits (voltage) and Y is a single digit
            # Examples: _221, _222, _223, _3801, _3802
            pattern = r'_(\d{2,3})(\d)$'
            match = re.search(pattern, node_id)
    
            if match:
                base_voltage = match.group(1)
                # Replace with base voltage + 0 (e.g., _221 -> _220)
                return re.sub(pattern, f'_{base_voltage}0', node_id)
            return node_id

        # Apply standardization to NodeId column
        if 'NodeId' in df_nexuse_gens_updated.columns:
            original_nodeids = df_nexuse_gens_updated['NodeId'].copy()
            df_nexuse_gens_updated['NodeId'] = df_nexuse_gens_updated['NodeId'].apply(standardize_node_id)
    
            # Report changes
            changed = (original_nodeids != df_nexuse_gens_updated['NodeId']) & ~original_nodeids.isna()
            if changed.any():
                print(f"✓ Standardized {changed.sum()} NodeId values")

        return df_nexuse_gens_updated
        
    def save_new_gens_and_profiles(
        self,
        df_nexuse_gens_updated: pd.DataFrame,
        df_nexuse_profiles_updated: pd.DataFrame,
    ) -> None:
        """Saves the new list of generators and their corresponding profiles to
        two separate CSV files.

        Parameters
        ----------
        df_nexuse_gens_updated : pd.DataFrame
            pandas DataFrame of Nexus-e generators information, including updated
            RoR power plants from the WASTA database, with updated profile numbers
        df_nexuse_profiles_updated : pd.DataFrame
            pandas DataFrame containing profiles for all power plants in Nexus-e database
            and including RoR power plants from the WASTA database (profiles of which are
            empty, filled with 0s)
        """
        df_nexuse_gens_updated.to_csv(
            self.path_data_nexuse
            / "database"
            / f"{self.nexuse_db_filename.split('.')[0]}_new_gens.csv",
            index=False,
        )

        df_nexuse_profiles_updated.drop(columns=["Old Profile Number"]).to_csv(
            self.path_data_nexuse
            / "database"
            / f"{self.nexuse_db_filename.split('.')[0]}_new_profiles.csv",
            index=False,
        )

    
    def get_profile_generator(
        self,
        row_gen: pd.Series,
        ds_gen: xr.Dataset,
        df_nexuse_profiles: pd.DataFrame,
        source_year: str,
        target_year: str = None,
    ) -> pd.Series:
        """
        Update the profile of a given generator with the estimated generation.
        
        FIXED: Corrected xarray selection syntax to properly filter by year.
        NOTE: Bias correction has been removed - data is used directly from ds_gen.
        """
        # 1. Parse WASTA number(s)
        wasta_val = row_gen["WASTANumber"]
        if isinstance(wasta_val, list):
            wasta_number = [int(w) for w in wasta_val]
        else:
            wasta_number = [int(wasta) for wasta in str(wasta_val).split(", ")]
        
        # 2. Use proper xarray selection syntax
        # First, select the hydropower plants
        ds_hydropower_sel = ds_gen.sel(hydropower=wasta_number)
        
        # Then, filter by year using .where() and drop NaN timestamps
        year_mask = ds_hydropower_sel.time.dt.year == int(source_year)
        ds_slice = ds_hydropower_sel.where(year_mask, drop=True)
        
        # 3. Get a clean copy of the template row for this generator
        row_profile = df_nexuse_profiles.loc[
            df_nexuse_profiles["Name"] == f"inflow_CH_Hydro_RoR_{row_gen['name']}"
        ].iloc[0].copy()

        # 4. Check if the selection is empty OR contains no meaningful data
        if ds_slice.time.size == 0:
            print(f"[ERROR] No data found for '{row_gen['name']}' (WASTA: {wasta_number}) in source year {source_year}.")
            print(f"        Available years in dataset: {np.unique(ds_gen.time.dt.year.values)}")
            row_profile.iloc[6:] = 0.0
            return row_profile, False
        
        data_sum = ds_slice.gen.sum().item()
        if data_sum == 0 or np.isnan(data_sum):
            print(f"[WARNING] Data exists but is all zeros/NaN for '{row_gen['name']}' in year {source_year}.")
            row_profile.iloc[6:] = 0.0
            return row_profile, False

        # 5. Process the selected data (aggregate if needed)
        ds_hydropower = ds_slice.sum("hydropower")
        
        # 6. Normalize by capacity
        capacity = float(row_gen["P_gen_max in 2015 (MW)"])
        if capacity == 0:
            print(f"[WARNING] Capacity for {row_gen['name']} is zero. Profile will be all zeros.")
            timeseries = np.zeros(ds_hydropower.gen.size)
        else:
            timeseries = (ds_hydropower.gen.to_numpy() * 1e6) / capacity

        # Clip to valid capacity factor range [0, 1]
        timeseries = np.clip(timeseries, 0.0, 1.0)
        
        # 7. Explicitly set all metadata
        row_profile["year"] = int(target_year or source_year)
        row_profile["type"] = "Water"
        row_profile["resolution"] = 1
        row_profile["unit"] = "capacityFactor" 
        
        # 8. Dynamically handle variable data length
        num_hours = len(timeseries)
        
        # Hourly data starts at FIRST_HOUR_COL (after 'unit' column at position 6)
        # Get the column names/indices for hourly data
        hourly_columns = row_profile.index[FIRST_HOUR_COL:FIRST_HOUR_COL + num_hours]

        # Clear all hourly data columns first
        row_profile.iloc[FIRST_HOUR_COL:] = 0.0

        # Now set the timeseries data using the column names to avoid overwriting metadata
        row_profile[hourly_columns] = timeseries

        # 9. Calculate summary statistics based ONLY on the actual data
        data_slice = row_profile[hourly_columns]
        row_profile.loc["SUM"] = data_slice.sum()
        row_profile.loc["MAX"] = data_slice.max()
        row_profile.loc["MIN"] = data_slice.min()
        row_profile.loc["AVG"] = data_slice.mean()
        row_profile.loc["Std Dev"] = data_slice.std()
        
        return row_profile, True

    def create_and_save_filled_profiles(
        self,
        df_nexuse_gens_updated: pd.DataFrame,
        df_nexuse_profiles_updated: pd.DataFrame,
        df_new_ror_gens: pd.DataFrame,
        output_filename: str,
        year_remapping: dict = None,
    ) -> list:
        """
        Calculates generation profiles and fills them into a SINGLE profiles DataFrame.

        MODIFIED: This function now only calculates and fills profiles for the
        **newly generated** RoR plants (provided in `df_new_ror_gens`). It will
        explicitly skip any RoR plants that were preserved from the original
        Nexus-e database, leaving their original profiles intact.

        Plants for which no nc data can be found are always removed from the profiles
        table — zero profiles are never written. The caller removes them from the
        generator table too.

        NOTE: Bias correction has been removed - profiles use data directly from the dataset.

        Returns
        -------
        list
            Gen_IDs of plants for which no nc profile could be assigned.
        """
        print("\n--- Calculating and Filling Hydropower Profiles ---")

        df_profiles_to_fill = df_nexuse_profiles_updated.copy()
        
        if df_new_ror_gens.empty:
            print("No new RoR generators were created, so no profiles will be calculated.")
            print("Saving the profiles file with preserved plants and empty templates for any other new generators.")

            df_profiles_to_fill.drop(columns=["Old Profile Number"], inplace=True, errors='ignore')

            # Round RoR profile numeric data to 5 decimal places
            print("Rounding RoR profile data to 5 decimal places...")
            numeric_cols = df_profiles_to_fill.select_dtypes(include=['float64', 'float32']).columns
            df_profiles_to_fill[numeric_cols] = df_profiles_to_fill[numeric_cols].round(5)

            # Change file extension to .csv
            output_filename_csv = str(output_filename).replace('.xlsx', '.csv')
            df_profiles_to_fill.to_csv(
                output_filename_csv,
                index=False,
                encoding='utf-8-sig',
            )
            print("Process complete.")
            return

        new_ror_gen_ids = df_new_ror_gens['Gen_ID'].tolist()
        df_ror_gens_to_process = df_nexuse_gens_updated[
            df_nexuse_gens_updated["Gen_ID"].isin(new_ror_gen_ids)
        ].copy()

        print(f"Starting profile calculation for {len(df_ror_gens_to_process)} newly generated RoR plants.")
        print("Any RoR plants preserved from the original Nexus-e database will be SKIPPED.")
        print("--------------------------------------------------\n")
        
        if year_remapping:
            reverse_year_map = {v: k for k, v in year_remapping.items()}
        else:
            reverse_year_map = None
        
        processed_count = 0 
        skipped_count = 0
        skipped_gen_ids = []
        # <<< CHANGE START: Use enumerate for a clean progress counter >>>
        # 'i' will be a simple counter from 0 to N-1, solving the printout issue.
        for i, (index, row_gen) in enumerate(df_ror_gens_to_process.iterrows()):
        # <<< CHANGE END >>>
            try:
                target_year_str = row_gen['name'].split('_')[-1]
                if not target_year_str.isdigit() or len(target_year_str) != 4:
                    print(f"Warning: Could not extract a valid year from generator name '{row_gen['name']}'. Skipping.")
                    skipped_gen_ids.append(row_gen['Gen_ID'])
                    continue
                target_year = int(target_year_str)
            except IndexError:
                print(f"Warning: Could not extract year from malformed name '{row_gen['name']}'. Skipping.")
                skipped_gen_ids.append(row_gen['Gen_ID'])
                continue

            if reverse_year_map:
                source_year_for_data = reverse_year_map.get(target_year, target_year)
            else:
                source_year_for_data = target_year
                

            # Validate source year existence
            if source_year_for_data not in self.ds_hydropower_generation.time.dt.year.values:
                print(f"[WARNING] No data found for source year {source_year_for_data}. Skipping {row_gen['name']}.")
                skipped_gen_ids.append(row_gen['Gen_ID'])
                continue

            # <<< CHANGE START: Use the clean counter 'i' for the progress check >>>
            if (i + 1) % 100 == 0:
                print(f"  Processing generator {i + 1}/{len(df_ror_gens_to_process)}: '{row_gen['name']}' (using data from year {source_year_for_data})...")
            # <<< CHANGE END >>>

            calculated_profile_row, success = self.get_profile_generator(
                row_gen,
                self.ds_hydropower_generation,  # Use dataset directly without bias correction
                df_profiles_to_fill,
                str(source_year_for_data), #use dataset year
                str(target_year),          #label output year
            )

            if not success:
                skipped_gen_ids.append(row_gen['Gen_ID'])
                skipped_count += 1
                continue
            
            profile_id = row_gen["idProfile"]
            target_index = df_profiles_to_fill[df_profiles_to_fill["Profile Number"] == profile_id].index

            if not target_index.empty:
                df_profiles_to_fill.loc[target_index, :] = calculated_profile_row.values
                processed_count += 1
            else:
                print(f"Warning: Could not find Profile Number {profile_id} for generator '{row_gen['name']}'.")
                skipped_gen_ids.append(row_gen['Gen_ID'])
                skipped_count += 1
                
        print("\n---------------------------------------")
        print(f"Summary: {processed_count} profiles successfully generated, {skipped_count} plants skipped due to missing data.")

        # Always remove skipped generators from the profiles table — zero profiles
        # are never written regardless of cascade mode.
        if skipped_gen_ids:
            print(f"\nRemoving {len(skipped_gen_ids)} plants with no nc data from the profiles table:")
            skipped_profile_ids = df_ror_gens_to_process.loc[
                df_ror_gens_to_process['Gen_ID'].isin(skipped_gen_ids), 'idProfile'
            ].tolist()
            for gid in skipped_gen_ids:
                print(f"  - {gid.replace('CH_Hydro_RoR_', '')}")
            df_profiles_to_fill = df_profiles_to_fill[
                ~df_profiles_to_fill['Profile Number'].isin(skipped_profile_ids)
            ]
            print(f"  ✓ Removed {len(skipped_profile_ids)} profile rows from profiles table.")
        print("\n---------------------------------------")

        # Round RoR profile numeric data to 5 decimal places
        print("\nRounding RoR profile data to 5 decimal places...")
        numeric_cols = df_profiles_to_fill.select_dtypes(include=['float64', 'float32']).columns
        df_profiles_to_fill[numeric_cols] = df_profiles_to_fill[numeric_cols].round(5)

        # Change file extension to .csv
        output_filename_csv = str(output_filename).replace('.xlsx', '.csv')
        print(f"Saving the final, filled multi-year profiles to: {output_filename_csv}")

        df_profiles_to_fill.drop(columns=["Old Profile Number"], inplace=True, errors='ignore')
        df_profiles_to_fill.to_csv(
            output_filename_csv,
            index=False,
            encoding='utf-8-sig',
        )

        print("Process complete. Master filled profiles CSV file has been created.")
        print(f"Profile data rounded to 5 decimal places for file size optimization.")

        return skipped_gen_ids

    def robust_validate_ror(self, gens_csv_path, profiles_csv_path, year_remapping, max_distance_km=20.0, corr_threshold=0.9):
        """
        Robust validation of RoR generator assignments with logging of problematic plants.

        NOTE: Bias correction has been removed - validation uses data directly from the dataset.
        """

        print("\n--- ROBUST VALIDATION RoR PROFILE ASSIGNMENTS ---")

        import ast
        import datetime
        import os

        # === NEW: Prepare log directory and file ===
        log_dir = Path(self.path_data_nexuse) / "validation_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        log_file = log_dir / f"ror_validation_issues_{timestamp}.txt"
        log_lines = []

        # Load generators and profiles from CSV
        df_gens = pd.read_csv(gens_csv_path, header=0)
        df_profiles = pd.read_csv(profiles_csv_path, header=0)

        # Filter for CH RoR only
        df_ror = df_gens[df_gens["Gen_ID"].str.startswith("CH_Hydro_RoR")].copy()

        if df_ror.empty:
            print("No CH_Hydro_RoR generators found. Nothing to validate.")
            return

        # Create year mapping
        if year_remapping:
            reverse_year_map = {v: k for k, v in year_remapping.items()}
        else:
            reverse_year_map = None

        # Load the dataset
        ds = self.ds_hydropower_generation.copy()
        ds["time"] = pd.to_datetime(ds["time"].values)

        problematic_count = 0
        total_count = 0

        for _, row_gen in df_ror.iterrows():
            total_count += 1

            # Ensure WASTANumber is a list
            wasta_val = row_gen.get("WASTANumber", None)
            if pd.isna(wasta_val) or wasta_val == "":
                msg = f"[MISSING DATA] Generator '{row_gen['name']}' has no WASTANumber. Skipping validation."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            if isinstance(wasta_val, str):
                wasta_val = wasta_val.strip()
                if wasta_val.startswith("["):
                    try:
                        wasta_number = ast.literal_eval(wasta_val)
                    except Exception as e:
                        msg = f"[PARSE ERROR] Failed to parse WASTANumber '{wasta_val}' for generator '{row_gen['name']}': {e}. Skipping."
                        print(msg)
                        log_lines.append(msg + "\n")
                        continue
                else:
                    wasta_number = [int(w.strip()) for w in wasta_val.split(',') if w.strip().isdigit()]
            elif isinstance(wasta_val, (int, float)):
                wasta_number = [int(wasta_val)]
            elif isinstance(wasta_val, list):
                wasta_number = [int(w) for w in wasta_val if str(w).strip().isdigit()]
            else:
                msg = f"[UNEXPECTED TYPE] Unexpected WASTANumber type for generator '{row_gen['name']}': {type(wasta_val)}. Skipping."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            if not wasta_number:
                msg = f"[EMPTY WASTA] Generator '{row_gen['name']}' resolved to empty WASTANumber list. Skipping."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            agg_str = f"Generator: {row_gen['name']}"
            if len(wasta_number) > 1:
                agg_str += f" | AGG of {len(wasta_number)} plants: {wasta_number}"

            # Extract target year from name
            try:
                target_year_str = row_gen['name'].split('_')[-1]
                if not target_year_str.isdigit() or len(target_year_str) != 4:
                    msg = f"[YEAR ERROR] Could not extract valid year from generator name '{row_gen['name']}'. Skipping."
                    print(msg)
                    log_lines.append(msg + "\n")
                    continue
                target_year = int(target_year_str)
            except IndexError:
                msg = f"[YEAR ERROR] Malformed generator name '{row_gen['name']}'. Skipping."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            # Map target year to source year
            if reverse_year_map:
                source_year = reverse_year_map.get(target_year, target_year)
            else:
                source_year = target_year

            # Get NetCDF data
            try:
                ds_sel = ds.sel(hydropower=wasta_number)
                year_mask = ds_sel.time.dt.year == source_year
                ds_year = ds_sel.where(year_mask, drop=True)

                if ds_year.time.size == 0:
                    msg = f"[NO DATA] {agg_str} | No data in NetCDF for year {source_year}. Skipping."
                    print(msg)
                    log_lines.append(msg + "\n")
                    continue

                nc_gen = ds_year.gen.sum("hydropower").to_numpy()
            except Exception as e:
                msg = f"[DATA ERROR] {agg_str} | Error reading NetCDF data: {e}. Skipping."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            # Get profile data
            try:
                profile_id = row_gen["idProfile"]
                profile_row = df_profiles[df_profiles["Profile Number"] == profile_id]
                if profile_row.empty:
                    msg = f"[PROFILE MISSING] {agg_str} | Profile {profile_id} not found in profiles sheet. Skipping."
                    print(msg)
                    log_lines.append(msg + "\n")
                    continue

                profile_data = profile_row.iloc[0, FIRST_HOUR_COL:FIRST_HOUR_COL + len(nc_gen)].to_numpy(dtype=float)
                capacity = float(row_gen["P_gen_max in 2015 (MW)"])

                if capacity == 0:
                    msg = f"[ZERO CAPACITY] {agg_str} | Capacity is zero. Cannot validate. Skipping."
                    print(msg)
                    log_lines.append(msg + "\n")
                    continue

                profile_gen = profile_data * capacity / 1e6
            except Exception as e:
                msg = f"[PROFILE ERROR] {agg_str} | Error reading profile data: {e}. Skipping."
                print(msg)
                log_lines.append(msg + "\n")
                continue

            # Compute correlation
            if len(nc_gen) != len(profile_gen):
                msg = f"[LENGTH MISMATCH] {agg_str} | NetCDF length={len(nc_gen)}, Profile length={len(profile_gen)}. Cannot correlate."
                print(msg)
                log_lines.append(msg + "\n")
                problematic_count += 1
                continue

            if nc_gen.sum() == 0 or profile_gen.sum() == 0:
                msg = f"[ZERO SUM] {agg_str} | One or both series sum to zero. Cannot compute correlation."
                print(msg)
                log_lines.append(msg + "\n")
                problematic_count += 1
                continue

            corr = np.corrcoef(nc_gen, profile_gen)[0, 1]

            if np.isnan(corr):
                msg = f"[NaN CORRELATION] {agg_str} | Correlation is NaN. Check data quality."
                print(msg)
                log_lines.append(msg + "\n")
                problematic_count += 1
            elif corr < corr_threshold:
                msg = f"[LOW CORRELATION] {agg_str} | ⚠️ correlation={corr:.3f} (below threshold {corr_threshold})"
                print(msg)
                log_lines.append(msg + "\n")
                problematic_count += 1
            else:
                print(f"{agg_str} | ✅ correlation={corr:.3f}")

        # === Save results to file ===
        with open(log_file, "w") as f:
            f.writelines(log_lines)

        print(f"\n--- Validation complete. {problematic_count}/{total_count} plants had issues. ---")
        print(f"Detailed log saved to: {log_file}\n")

    def check_zero_inflow_plants(
        self,
        ds_gen: xr.Dataset = None,
        threshold_mean: float = 1e-6,
        threshold_std: float = 1e-8,
        output_csv: bool = True,
        output_filename: str = "zero_inflow_check.csv",
    ) -> pd.DataFrame:
        """
        Automatically check which hydropower plants in the NetCDF file
        have zero or near-zero inflow values.

        Parameters
        ----------
        ds_gen : xr.Dataset, optional
            The hydropower generation dataset to analyze. If None, uses self.ds_hydropower_generation.
        threshold_mean : float, optional
            Plants with mean inflow below this threshold (in capacityFactor units)
            will be flagged as 'zero inflow'.
        threshold_std : float, optional
            Plants with standard deviation below this threshold are also flagged as 'constant'.
        output_csv : bool, optional
            Whether to save the results to a CSV file in the hydropower folder.
        output_filename : str, optional
            Name of the CSV file to export (if output_csv=True).

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: ['WASTANumber', 'year', 'mean_inflow', 'std_inflow', 'flag'].
        """

        print("\n--- Checking for Zero or Near-Zero Inflow Plants ---")
        import datetime

        ds = ds_gen if ds_gen is not None else self.ds_hydropower_generation

        if "gen" not in ds:
            raise KeyError("Dataset must contain a variable named 'gen' (hydropower generation).")

        # Ensure time coordinate is datetime
        ds["time"] = pd.to_datetime(ds.time.values)
        years = np.unique(ds.time.dt.year)
        plant_ids = ds.hydropower.values.astype(int)

        results = []

        for year in years:
            ds_year = ds.sel(time=ds.time.dt.year == year)
            gen_year = ds_year["gen"].load()

            mean_vals = gen_year.mean("time").to_numpy()
            std_vals = gen_year.std("time").to_numpy()

            flags = []
            for m, s in zip(mean_vals, std_vals):
                if np.isnan(m) or np.isnan(s):
                    flag = "NaN values"
                elif m < threshold_mean and s < threshold_std:
                    flag = "Zero inflow"
                elif m < threshold_mean:
                    flag = "Near-zero mean"
                elif s < threshold_std:
                    flag = "Constant inflow"
                else:
                    flag = ""
                flags.append(flag)

            df_year = pd.DataFrame({
                "WASTANumber": plant_ids,
                "year": year,
                "mean_inflow": mean_vals,
                "std_inflow": std_vals,
                "flag": flags
            })

            results.append(df_year)

        df_results = pd.concat(results, ignore_index=True)
        flagged = df_results[df_results["flag"] != ""]
        print(f"Found {len(flagged)} problematic inflow plant-year combinations out of {len(df_results)} total.")

        if not flagged.empty:
            print("\nExamples:")
            print(flagged.head(10).to_string(index=False))

        if output_csv:
            output_path = self.path_data_hydro / "hydropower_generation" / output_filename
            df_results.to_csv(output_path, index=False)
            print(f"\nFull report saved to: {output_path}")

        return df_results

              
def select_file_from_directory(directory: Path, pattern: str, file_type: str) -> str:
    """
    Scan a directory for files matching a pattern and prompt user to select one.
    
    Parameters
    ----------
    directory : Path
        Directory to scan
    pattern : str
        Glob pattern to match files (e.g., "*.xlsx", "*.nc")
    file_type : str
        Description of file type for user prompt (e.g., "Nexus-e database")
    
    Returns
    -------
    str
        Selected filename (not full path)
    """
    files = sorted(directory.glob(pattern))
    
    if not files:
        raise FileNotFoundError(f"No {file_type} files found in {directory} matching pattern '{pattern}'")
    
    print(f"\n{'='*60}")
    print(f"Available {file_type} files:")
    print('='*60)
    
    for i, f in enumerate(files, 1):
        print(f"  [{i}] {f.name}")
    
    print('='*60)
    
    while True:
        try:
            choice = input(f"Select {file_type} file (1-{len(files)}): ").strip()
            idx = int(choice) - 1
            if 0 <= idx < len(files):
                selected = files[idx].name
                print(f"✓ Selected: {selected}\n")
                return selected
            else:
                print(f"Please enter a number between 1 and {len(files)}")
        except ValueError:
            print("Please enter a valid number")


def get_output_filenames(base_filename: str) -> dict:
    """
    Generate all output filenames from the base input filename.
    
    Parameters
    ----------
    base_filename : str
        The input Nexus-e database filename (e.g., "Nexuse_DB-Input.xlsx")
    
    Returns
    -------
    dict
        Dictionary with keys: 'gens', 'profiles', 'gens_ror', 'profiles_ror'
    """
    base = base_filename.replace('.xlsx', '').replace('.xls', '')
    
    return {
        'gens': f"{base}_new_gens.csv",
        'profiles': f"{base}_multi.csv",
        'gens_ror': f"{base}_new_gens_RoRonly.csv",
        'profiles_ror': f"{base}_multi_RoRonly.csv",
    }


if __name__ == "__main__":
    
    print("\n" + "="*70)
    print("  WASTA-Nexuse RoR Hydropower Data Preprocessing")
    print("="*70)
    
    # ===== CONFIGURATION =====
    paths_file = "../paths.json"
    
    # Load paths to determine directories
    paths = json.load(open(paths_file))
    path_data = Path(paths["path_data"])
    path_data_nexuse = Path(paths["path_data_nexuse"])
    path_hydropower_gen = path_data / "hydropower" / "hydropower_generation"
    path_nexuse_db = path_data_nexuse / "database"
    
    # ===== FILE SELECTION =====
    # Select Nexus-e database file
    nexuse_db_filename = select_file_from_directory(
        path_nexuse_db, 
        "*.xlsx", 
        "Nexus-e database"
    )
    
    # Select NetCDF hydropower generation file
    hydropower_gen_filename = select_file_from_directory(
        path_hydropower_gen,
        "*.nc",
        "Hydropower generation (NetCDF)"
    )
    
    # Generate output filenames automatically
    output_files = get_output_filenames(nexuse_db_filename)
    print("Output files will be:")
    for key, fname in output_files.items():
        print(f"  - {key}: {fname}")
    
    # ===== YEAR CONFIGURATION =====
    years_to_run = None  # List of years to process as they are, or None for all
    # {climate year in the NetCDF: Nexus-e target year}; takes precedence over years_to_run.
    # Fill in before running (or use run_ror_scenarios.py with scenarios.json).
    year_remapping_dict = {}
    if not year_remapping_dict and years_to_run is None:
        raise SystemExit("Set year_remapping_dict (or years_to_run) in the YEAR CONFIGURATION section.")

    # ===== HYDRO CASCADE MODE =====
    print("\n" + "="*70)
    print("  Hydro Cascade Mode")
    print("="*70)
    print(
        "\n  Do you intend to run this dataset with the detailed hydro cascade\n"
        "  representation (CentIv/detailed cascade model)?\n\n"
        "  YES → The ~17 RoR plants belonging to cascade systems will be\n"
        "         excluded from all output CSVs (handled by the cascade model).\n"
        "  NO  → Those plants are kept and their profiles are generated from\n"
        "         the nc file like all other RoR plants.\n"
    )
    while True:
        _cascade_input = input("  Use detailed hydro cascade representation? [yes/no]: ").strip().lower()
        if _cascade_input in ("yes", "y"):
            use_detailed_hydrocascade = True
            print("  → Detailed hydro cascade mode selected. Cascade plants will be excluded.")
            break
        elif _cascade_input in ("no", "n"):
            use_detailed_hydrocascade = False
            print("  → Non-cascade mode selected. Cascade plants will be kept with nc profiles.")
            break
        else:
            print("  Please enter 'yes' or 'no'.")

    # ===== PLANTS TO EXCLUDE =====
    # cascade_no_dam: the 5 cascade RoR plants that have NO Dam generator in Nexus-e
    # accounting for their water. In non-cascade mode we attempt to generate standalone
    # RoR profiles for them; they are only excluded in cascade mode.
    cascade_no_dam = [300900, 601000, 300500, 300700, 600800]

    # cascade_with_dam: the remaining 12 cascade RoR plants that ARE already accounted
    # for by a Dam generator in Nexus-e. Including them as standalone RoR plants would
    # double-count their generation, so they are ALWAYS excluded regardless of mode.
    cascade_with_dam = [
        101400, 601100, 104300, 104400, 601500,
        100900, 506100, 103300, 103500, 600500, 400400, 400300
    ]

    if use_detailed_hydrocascade:
        # Cascade mode: exclude all 17
        plants_to_exclude = cascade_no_dam + cascade_with_dam
        cascade_ror_candidates = []
    else:
        # Non-cascade mode: always exclude the 12 with Dam coverage;
        # attempt RoR profiles for the 5 without Dam coverage
        plants_to_exclude = cascade_with_dam
        cascade_ror_candidates = cascade_no_dam
    
    # ===== INITIALIZE MATCHER =====
    print("\n" + "="*70)
    print("  Initializing...")
    print("="*70)
    
    match = MatchWastaNexuse(
        paths_file,
        hydropower_gen_filename,
        nexuse_db_filename,
    )
    
    # ===== CHECK FOR ZERO INFLOW PLANTS =====
    df_zero_inflow = match.check_zero_inflow_plants(
        threshold_mean=1e-6,
        threshold_std=1e-8,
        output_csv=True
    )

    # ===== STEP 1: CREATE GENERATOR LIST =====
    print("\n" + "="*70)
    print("  Step 1: Creating expanded generator list from WASTA...")
    print("="*70)
    
    df_nexuse_gens_ch_ror_updated = match.create_wasta_nexuse_ror_gens_db(
        years_to_process=years_to_run,
        plants_to_exclude=plants_to_exclude,
        year_remapping=year_remapping_dict,
        cascade_ror_candidates=cascade_ror_candidates,
    )
    
    if df_nexuse_gens_ch_ror_updated.empty and not plants_to_exclude:
        print("No RoR generators were created, and no plants were preserved. Exiting script.")
    else:
        # ===== STEP 2: UPDATE PROFILES =====
        print("\n" + "="*70)
        print("  Step 2: Updating profiles database...")
        print("="*70)
        
        df_nexuse_profiles_updated = match.update_profiles_db(
            df_nexuse_gens_ch_ror_updated, nexuse_db_filename
        )
        
        # ===== STEP 3: ASSIGN PROFILE NUMBERS =====
        print("\n" + "="*70)
        print("  Step 3: Assigning profile numbers to generators...")
        print("="*70)
        
        df_nexuse_gens_updated = match.update_gens_profile_number(
            df_nexuse_gens_ch_ror_updated, 
            df_nexuse_profiles_updated,
            plants_to_preserve_wasta_nums=plants_to_exclude if use_detailed_hydrocascade else []
        )

        print("Generator structure updated successfully.")

        # ===== STEP 4: FILL AND SAVE PROFILES =====
        print("\n" + "="*70)
        print("  Step 4: Calculating and saving filled profiles...")
        print("="*70)
        
        output_profiles_path = path_nexuse_db / output_files['profiles']

        skipped_gen_ids = match.create_and_save_filled_profiles(
            df_nexuse_gens_updated,
            df_nexuse_profiles_updated,
            df_nexuse_gens_ch_ror_updated,
            output_profiles_path,
            year_remapping=year_remapping_dict,
        )

        # ===== CASCADE RoR CANDIDATES OUTCOME (non-cascade mode only) =====
        if not use_detailed_hydrocascade and cascade_ror_candidates:
            print("\n  --- Cascade RoR candidates profile outcome ---")
            for wasta_num in cascade_ror_candidates:
                # Find all Gen_IDs for this WASTA number (one per year)
                matching = df_nexuse_gens_ch_ror_updated[
                    df_nexuse_gens_ch_ror_updated["WASTANumber"].apply(
                        lambda v: wasta_num in (v if isinstance(v, list) else [int(x) for x in str(v).split(", ")])
                    )
                ]
                name_match = match.gdf_hydropower_locations.loc[
                    match.gdf_hydropower_locations["WASTANumber"] == wasta_num, "Name"
                ]
                name = name_match.iloc[0] if not name_match.empty else f"WASTANumber {wasta_num}"
                if matching.empty:
                    print(f"  ✗ {name} ({wasta_num}): not found in generator list (dropped at spatial join / nc-file check)")
                else:
                    gen_ids = matching["Gen_ID"].tolist()
                    skipped = [g for g in gen_ids if g in skipped_gen_ids]
                    assigned = [g for g in gen_ids if g not in skipped_gen_ids]
                    if assigned and not skipped:
                        print(f"  ✓ {name} ({wasta_num}): nc profile assigned for {len(assigned)} year(s)")
                    elif assigned and skipped:
                        print(f"  ~ {name} ({wasta_num}): nc profile assigned for {len(assigned)} year(s), missing for {len(skipped)} year(s)")
                    else:
                        print(f"  ✗ {name} ({wasta_num}): no nc profile found — dropped for all {len(skipped)} year(s)")
            print()

        # ===== FILTER OUT SKIPPED GENERATORS =====
        # Plants with no nc data are always removed — a zero profile is not useful
        # in either mode.
        #   Cascade mode:     these are handled by the cascade model.
        #   Non-cascade mode: no nc data means no usable standalone profile.
        # Capacity of skipped plant-years, computed before they are filtered out below
        skipped_cap = df_nexuse_gens_ch_ror_updated[
            df_nexuse_gens_ch_ror_updated["Gen_ID"].isin(skipped_gen_ids or [])
        ]["P_gen_max in 2015 (MW)"].sum()

        if skipped_gen_ids:
            reason = "handled by cascade model" if use_detailed_hydrocascade else "no nc data available"
            print(f"\n  Removing {len(skipped_gen_ids)} generators from the generator table ({reason})...")
            df_nexuse_gens_updated = df_nexuse_gens_updated[
                ~df_nexuse_gens_updated['Gen_ID'].isin(skipped_gen_ids)
            ].reset_index(drop=True)
            df_nexuse_gens_ch_ror_updated = df_nexuse_gens_ch_ror_updated[
                ~df_nexuse_gens_ch_ror_updated['Gen_ID'].isin(skipped_gen_ids)
            ].reset_index(drop=True)
            print(f"  ✓ Generator table now has {len(df_nexuse_gens_updated)} rows.")

        final_ror_cap = df_nexuse_gens_updated[
            df_nexuse_gens_updated["Gen_ID"].str.startswith("CH_Hydro_RoR")]["P_gen_max in 2015 (MW)"].sum()
        n_skipped = len(skipped_gen_ids or [])
        print(f"  [9] Dropped (zero/missing inflow):     {skipped_cap:.1f} MW  ({n_skipped} plant-years)")
        print(f"  [10] FINAL installed RoR capacity:     {final_ror_cap:.1f} MW")
        print("="*60)

        # ===== STEP 5: SAVE GENERATOR LIST =====
        print("\n" + "="*70)
        print("  Step 5: Saving generator list...")
        print("="*70)
        
        gens_output_path = path_nexuse_db / output_files['gens']
        df_nexuse_gens_updated.to_csv(gens_output_path, index=False, encoding='utf-8-sig')
        print(f"✓ Generator list saved: {output_files['gens']}")

        # ===== STEP 6: CREATE RoR-ONLY SUBSET FILES =====
        print("\n" + "="*70)
        print("  Step 6: Creating RoR-only subset files...")
        print("="*70)

        # Filter for RoR generators only
        df_rors_all = df_nexuse_gens_updated[
            df_nexuse_gens_updated["Gen_ID"].str.startswith("CH_Hydro_RoR", na=False)
        ].copy()

        # Separate new WASTA RoRs and preserved RoRs
        new_ror_gen_ids = df_nexuse_gens_ch_ror_updated['Gen_ID'].tolist()
        df_rors_new = df_rors_all[df_rors_all['Gen_ID'].isin(new_ror_gen_ids)].copy()
        df_rors_preserved = df_rors_all[~df_rors_all['Gen_ID'].isin(new_ror_gen_ids)].copy()

        # In cascade mode, preserved plants are handled by the cascade model and
        # must not appear in the RoR-only file.
        if use_detailed_hydrocascade and not df_rors_preserved.empty:
            print(f"  [Cascade mode] Excluding {len(df_rors_preserved)} preserved cascade plants from RoR-only file.")
            df_rors_preserved = pd.DataFrame()

        # Reorder: New WASTA RoRs FIRST, then preserved RoRs (empty in cascade mode)
        df_rors_reordered = pd.concat([df_rors_new, df_rors_preserved], ignore_index=True)

        print(f"  Total RoR generators: {len(df_rors_all)}")
        print(f"    - New WASTA RoRs: {len(df_rors_new)}")
        print(f"    - Preserved RoRs: {len(df_rors_preserved)}")
        print(f"  Order in RoR-only file: New WASTA first, then preserved")
        print(f"  GenNum range in full file: {df_rors_all['GenNum'].min()}-{df_rors_all['GenNum'].max()}")
        print(f"  GenNum range in RoR-only file: {df_rors_reordered['GenNum'].min()}-{df_rors_reordered['GenNum'].max()}")
        print(f"  ✓ All original values (GenNum, idProfile, etc.) preserved")

        # Verification: Check that GenNum values match
        verification_passed = True
        for gen_id in df_rors_reordered['Gen_ID']:
            gennum_full = df_nexuse_gens_updated[df_nexuse_gens_updated['Gen_ID'] == gen_id]['GenNum'].values[0]
            gennum_ror = df_rors_reordered[df_rors_reordered['Gen_ID'] == gen_id]['GenNum'].values[0]
            if gennum_full != gennum_ror:
                print(f"  ⚠️  MISMATCH: {gen_id} has GenNum {gennum_full} in full file but {gennum_ror} in RoR-only")
                verification_passed = False

        if verification_passed:
            print(f"  ✓ Verification passed: All GenNum values match between full and RoR-only files")

        # Save RoR-only generators CSV (drop hydro-cascade columns not relevant to RoR)
        cols_to_drop = [
            'WASTANum', 'Qturbine (m3/s)', 'Qpump (m3/s)',
            'idRes_up', 'idRes_low', 'cascade_id',
            'HydroAggCH', 'HydroDetailCH', 'Kote (muM)', 'MaxNetHeight (m)',
            'Hydro Cascade ID', 'Expected Annual Gen (GWh)', 'Reservoir Name',
            'Reservoir Volume (m^3)', 'Assumed Flow Rate (m3/sec)',
            'Time to Empty (hr)', 'Notes Emax/Capacity or RampRate/Capacity',
            'RampRate (% Pmax per minute)',
        ]
        df_rors_reordered_out = df_rors_reordered.drop(
            columns=[c for c in cols_to_drop if c in df_rors_reordered.columns]
        )
        df_rors_reordered_out.to_csv(path_nexuse_db / output_files['gens_ror'], index=False, encoding='utf-8-sig')
        print(f"  ✓ Saved RoR-only generators: {output_files['gens_ror']}")

        # Get corresponding profiles for RoR generators
        ror_profile_ids = df_rors_reordered['idProfile'].tolist()

        # Read the full profiles file we just created
        df_profiles_full = pd.read_csv(output_profiles_path)

        print(f"\n  Filtering profiles for RoR generators...")
        print(f"  Total profile IDs requested: {len(ror_profile_ids)}")

        # Filter profiles matching RoR generators
        df_profiles_ror = df_profiles_full[
            df_profiles_full['Profile Number'].isin(ror_profile_ids)
        ].copy()

        # Check for non-RoR profiles in the filtered set
        if 'Name' in df_profiles_ror.columns:
            non_ror_profiles = df_profiles_ror[~df_profiles_ror['Name'].str.contains('_RoR_', na=False)]
            if not non_ror_profiles.empty:
                print(f"\n  ⚠️  WARNING: Found {len(non_ror_profiles)} non-RoR profiles in RoR-only file:")
                for _, profile in non_ror_profiles.iterrows():
                    profile_num = profile.get('Profile Number', 'N/A')
                    profile_name = profile.get('Name', 'N/A')
                    gen_using = df_rors_reordered[df_rors_reordered['idProfile'] == profile_num]
                    if not gen_using.empty:
                        gen_id = gen_using.iloc[0]['Gen_ID']
                        print(f"    - Profile {profile_num}: '{profile_name}' used by generator '{gen_id}'")
                    else:
                        print(f"    - Profile {profile_num}: '{profile_name}' (no matching RoR generator found!)")

                print(f"\n  Removing non-RoR profiles from RoR-only file...")
                df_profiles_ror = df_profiles_ror[df_profiles_ror['Name'].str.contains('_RoR_', na=False)]
                print(f"  Remaining RoR profiles: {len(df_profiles_ror)}")

        # Reorder profiles to match generator order
        remaining_profile_ids = df_rors_reordered['idProfile'].dropna().unique()
        profile_order = {pid: idx for idx, pid in enumerate(remaining_profile_ids)}
        df_profiles_ror['sort_order'] = df_profiles_ror['Profile Number'].map(profile_order)
        df_profiles_ror = df_profiles_ror.sort_values('sort_order').drop(columns=['sort_order'])

        # Save RoR-only profiles CSV
        df_profiles_ror.to_csv(path_nexuse_db / output_files['profiles_ror'], index=False, encoding='utf-8-sig')
        print(f"  ✓ Saved RoR-only profiles: {output_files['profiles_ror']}")
        print(f"    Total RoR profiles: {len(df_profiles_ror)}")

        # ===== STEP 7: VALIDATION =====
        print("\n" + "="*70)
        print("  Step 7: Validating RoR profile assignments...")
        print("="*70)
        
        match.robust_validate_ror(
            gens_csv_path=path_nexuse_db / output_files['gens'],
            profiles_csv_path=path_nexuse_db / output_files['profiles'],
            year_remapping=year_remapping_dict,
            max_distance_km=20.0
        )
        
        # ===== COMPLETE =====
        print("\n" + "="*70)
        print("  ✓ Processing complete!")
        print("="*70)
        print("\nOutput files created:")
        for key, fname in output_files.items():
            print(f"  - {path_nexuse_db / fname}")
        print()
