# Swiss Run-of-River Hydropower Data Preprocessing

A Python toolkit for integrating Swiss run-of-river (RoR) hydropower plant data between the WASTA statistics database and the Nexus-e energy systems modeling framework.

## Overview

This repository provides tools to:

- **Match and merge** hydropower plant records from WASTA (Swiss Federal Hydropower Statistics) with Nexus-e database entries
- **Generate capacity factor profiles** from climate-driven hydropower generation NetCDF datasets
- **Spatially assign** power plants to appropriate grid bus nodes using Swiss coordinate systems
- **Aggregate small plants** (< 5 MW) at the bus level for computational efficiency
- **Support multi-year scenarios** with flexible year remapping for climate projections

For the companion reservoir inflow (storage) preprocessing pipeline, see [hydro-storage-preprocessing](https://github.com/Energy-Science-Center/hydro-storage-preprocessing).

## Key Features

### Data Integration
- Merges plant metadata (capacity, location, operational dates) from WASTA Excel files
- Preserves existing Nexus-e database structure for Dam and Pump-Open plants
- Assigns unique generator IDs and profile numbers compatible with Nexus-e format

### Spatial Processing
- Uses Swiss coordinate reference systems (EPSG:2056 LV95, EPSG:21781 LV03)
- Performs nearest-neighbor spatial joins to assign plants to grid buses
- Handles coordinate transformations between Swiss reference frames

### Profile Generation
- Reads hourly generation data from NetCDF files (xarray)
- Normalizes generation to capacity factors (0-1 range)
- Supports year remapping for climate scenario analysis (a chosen climate year in the NetCDF → a Nexus-e target year)
- Plants for which no NetCDF data can be found are always removed from the profiles table — zero profiles are never written

> **⚠️ Important:** This code does **not** perform any bias correction. The input NetCDF data must already be bias-corrected before use. Ensure your hydropower generation data has been properly bias-corrected against historical observations prior to running this pipeline.

### Quality Assurance
- Validates profile-to-generator assignments via correlation checks
- Identifies plants with zero or anomalous inflow data
- Generates detailed validation logs

## Installation

### Dependencies

```bash
pip install pandas numpy xarray geopandas openpyxl netCDF4 matplotlib seaborn
```

Required packages:
- `pandas` - Data manipulation
- `numpy` - Numerical operations
- `xarray` - NetCDF file handling
- `geopandas` - Geospatial operations
- `openpyxl` - Excel file I/O
- `matplotlib` - Visualization (for validation script)
- `seaborn` - Statistical visualizations (for validation script)

### Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/Energy-Science-Center/hydro-ror-preprocessing.git
   cd hydro-ror-preprocessing
   ```

2. Install dependencies:
   ```bash
   pip install pandas numpy xarray geopandas openpyxl netCDF4 matplotlib seaborn
   ```

3. Create your configuration file:
   ```bash
   cp paths_example.json paths.json
   ```
   Then edit `paths.json` with your actual data paths.

4. Ensure required input data files are in place (see directory structure below)

## Configuration

Create a `paths.json` file in the **parent directory** of the scripts (the code references `../paths.json`):

```json
{
  "path_data": "./data",
  "path_data_nexuse": "./data/nexuse",
  "nexuse_db_filename": "Nexuse_DB-Input.xlsx"
}
```

- `path_data` — Path to the folder containing both `hydropower/` and `nexuse/` subdirectories
- `path_data_nexuse` — Path to the Nexus-e data folder (typically inside `path_data`)
- `nexuse_db_filename` — Nexus-e database file in `<path_data_nexuse>/database/`, used by `run_ror_scenarios.py` (the interactive script lets you pick the file instead)

### Required Directory Structure

```
project_root/
├── paths.json                         # Configuration file (one level up)
├── scenarios.json                     # Scenario table for run_ror_scenarios.py (git-ignored)
├── data/
│   ├── hydropower/
│   │   ├── stats_hydropower_ch/
│   │   │   └── wasta_2023_updated.xlsx
│   │   └── hydropower_generation/
│   │       └── ds_hydropower_ror_*.nc
│   └── nexuse/
│       └── database/
│           └── Nexuse_DB-Input_*.xlsx
└── scripts/                           # Or any subfolder name
    ├── match_wasta_nexuse.py
    ├── run_ror_scenarios.py           # Batch runs from scenarios.json
    ├── check_rcp_consistency.py       # Plant-by-plant check between two RCP files
    ├── scale_ror_profiles_to_bfe.py   # 2025 calibration only: scale profiles to BFE
    └── compare_ror_generation_wasta.py
```

With this structure, paths in `paths.json` are relative to where it sits:

```json
{
  "path_data": "./data",
  "path_data_nexuse": "./data/nexuse"
}
```

## Usage

### Running the Script

Simply run the main script - it will interactively prompt you to select files:

```bash
cd scripts/
python match_wasta_nexuse.py
```

The script will:
1. Scan for available Nexus-e database files (`.xlsx`) and prompt you to select one
2. Scan for available NetCDF generation files (`.nc`) and prompt you to select one
3. Ask whether to run in **detailed hydro cascade mode** or **non-cascade (aggregated) mode** (see [Detailed Cascade vs Aggregated Hydro](#detailed-cascade-vs-aggregated-hydro) below)
4. Automatically generate output filenames based on your selection
5. Process the data through all steps

Example interaction:
```
============================================================
Available Nexus-e database files:
============================================================
  [1] Nexuse_DB-Input_A.xlsx
  [2] Nexuse_DB-Input_B.xlsx
============================================================
Select Nexus-e database file (1-2): 1
✓ Selected: Nexuse_DB-Input_A.xlsx
```

### Programmatic Usage

For scripted/automated use, you can import the class directly:

```python
from match_wasta_nexuse import MatchWastaNexuse

# Initialize the matcher
match = MatchWastaNexuse(
    paths_file="../paths.json",
    hydropower_generation_filename="ds_hydropower_ror_<climate-model-chain>_<rcp>.nc",
    nexuse_db_filename="Nexuse_DB-Input.xlsx"
)

# Cascade RoR plants with no Dam generator in Nexus-e — in non-cascade mode
# these are given standalone RoR profiles rather than being excluded entirely.
cascade_ror_candidates = [300900, 601000, 300500, 300700, 600800]

# Plants always excluded (cascade RoR plants already accounted for by a Dam generator)
plants_to_exclude = [101400, 601100, 104300, 104400, 601500,
                     100900, 506100, 103300, 103500, 600500, 400400, 400300]

# Create updated generator database
df_gens = match.create_wasta_nexuse_ror_gens_db(
    years_to_process=[2030, 2040, 2050],
    plants_to_exclude=plants_to_exclude,
    cascade_ror_candidates=cascade_ror_candidates,  # omit or pass [] for cascade mode
)

# Update profiles database
df_profiles = match.update_profiles_db(df_gens, nexuse_db_filename)

# Assign profile numbers to generators
df_gens_final = match.update_gens_profile_number(df_gens, df_profiles)

# Fill profiles with generation data and save
skipped = match.create_and_save_filled_profiles(
    df_gens_final, df_profiles, df_gens,
    output_filename="profiles_output.csv"
)
```

### Batch Runs

`scripts/run_ror_scenarios.py` runs the pipeline non-interactively for one or more scenarios defined in `scenarios.json` in the repo root. Copy `scenarios_example.json` to `scenarios.json` (git-ignored) and set the NetCDF file, year remapping and hydro mode (`"cascade_mode"`, default `true`; see [Detailed Cascade vs Aggregated Hydro](#detailed-cascade-vs-aggregated-hydro)) per scenario:

```bash
cd scripts
python run_ror_scenarios.py              # all scenarios in scenarios.json
python run_ror_scenarios.py my_scenario  # selected scenario(s)
```

Each scenario is written to `data/nexuse/database/<scenario>_S2Z_HydroRoR/` (RoR-only gens and profiles, plus a zip) and `<scenario>_full_outputs/`.

### 2025 Calibration: Scaling to BFE Statistics

`scripts/scale_ror_profiles_to_bfe.py` is **only used for the 2025 calibration** of the CentIv model, never for the climate scenarios (2030, 2040, 2050). The profiles come from a climate-model run, so even the climate year that best matches 2025 is not the weather actually observed in 2025. To calibrate against the observed year, the RoR profiles of that climate year are scaled so that monthly RoR generation matches the BFE statistics of 2025.

- Target per month: BFE run-of-river generation (monthly electricity balance, [ogd35](https://www.bfe-ogd.ch/ogd35/ogd35_schweizerische_elektrizitaetsbilanz_monatswerte.csv), `Erzeugung_Laufwerk_GWh`) minus the generation of RoR units that are not in the profile file (e.g. the cascade units, given as a monthly CSV).
- One factor for all units, varying smoothly in time (mid-month values interpolated per day), iterated until every month matches; capacity factors are capped at 1.
- Input and output are RoR-only deliverable folders written by `run_ror_scenarios.py`; a table of the monthly targets and factors is written next to the output.

```bash
cd scripts
python scale_ror_profiles_to_bfe.py <in_dir> <out_dir> 2025 <bfe_ogd35.csv> [<other_ror_units_monthly.csv>]
```

### Detailed Cascade vs Aggregated Hydro

Nexus-e can represent Swiss hydropower in two ways. The `gens` sheet marks each unit with `HydroDetailCH` (used in the detailed representation) and `HydroAggCH` (used in the aggregated one):

- **Detailed cascade:** reservoirs and the plants between them are modelled as cascades. Units are linked to the reservoirs they draw from and release into (`idRes_up`, `idRes_low`), and the reservoirs get inflow time series from [hydro-storage-preprocessing](https://github.com/Energy-Science-Center/hydro-storage-preprocessing). The run-of-river plants that sit inside these cascades are part of the cascade model.
- **Aggregated:** hydropower without the cascade structure.

For this repository the choice only changes how the 17 run-of-river plants inside the cascades are treated. All other RoR plants get standalone profiles in both modes:

| Cascade RoR plants | Detailed cascade (default) | Aggregated |
|---|---|---|
| 12 with a Dam generator in Nexus-e | Excluded (their water is already counted by the Dam generator) | Excluded |
| 5 without a Dam generator | Excluded (modelled by the cascade submodel) | Standalone RoR profiles |

How to choose the mode:
- `match_wasta_nexuse.py` asks interactively.
- `run_ror_scenarios.py` reads `"cascade_mode"` per scenario in `scenarios.json`: `true` for detailed cascade (default), `false` for aggregated.
- In programmatic use, pass the 5 plants as `cascade_ror_candidates` for aggregated mode, or omit them for detailed cascade mode.

The plant lists are given in the next section. This choice is unrelated to [Plant Aggregation](#plant-aggregation) (small plants merged per bus), which happens in both modes.

### Cascade Mode and Plant Exclusion

The script distinguishes two categories of cascade RoR plants:

**`cascade_with_dam`** (12 plants) — cascade RoR plants that already have a corresponding Dam generator in Nexus-e. Including these as standalone RoR plants would double-count their generation. They are **always excluded** regardless of mode.

```python
cascade_with_dam = [
    101400, 601100, 104300, 104400, 601500,
    100900, 506100, 103300, 103500, 600500, 400400, 400300
]
```

**`cascade_no_dam`** (5 plants) — cascade RoR plants with **no** Dam generator in Nexus-e accounting for their water. Their treatment depends on mode:

| Mode | Behaviour |
|------|-----------|
| **Detailed hydro cascade mode** | Excluded entirely (handled by the cascade submodel) |
| **Non-cascade (aggregated) mode** | Passed as `cascade_ror_candidates`; the script attempts to assign standalone RoR profiles. Plants for which no NetCDF data is found are dropped cleanly rather than written with zero profiles. |

```python
cascade_no_dam = [300900, 601000, 300500, 300700, 600800]
```

### Year Remapping for Climate Scenarios

Map source years in the NetCDF data to target scenario years:

```python
# {climate year in the NetCDF: Nexus-e target year}; the climate years are a study choice
year_remapping = {
    source_year_2030: 2030,
    source_year_2040: 2040,
    source_year_2050: 2050,
}

df_gens = match.create_wasta_nexuse_ror_gens_db(
    year_remapping=year_remapping
)
```

### Data Quality Checks

Check for plants with zero or anomalous inflow:

```python
df_issues = match.check_zero_inflow_plants(
    threshold_mean=1e-6,
    threshold_std=1e-8,
    output_csv=True
)
```

Validate profile assignments:

```python
match.robust_validate_ror(
    gens_csv_path="path/to/generators.csv",
    profiles_csv_path="path/to/profiles.csv",
    year_remapping=year_remapping,
    max_distance_km=20.0,
    corr_threshold=0.9
)
```

## Validation Tools

### compare_ror_generation_wasta.py

A standalone validation script that compares calculated future generation profiles against WASTA expected annual generation values. This helps identify plants with anomalous model outputs.

**Features:**
- Reads CSV output files from the main processing script
- Compares against WASTA reported expected generation
- Flags plants exceeding deviation threshold (default: >20% difference)
- Handles both individual and aggregated plants
- Produces detailed Excel reports and visualization plots
- Uses the same `paths.json` configuration as the main script

**Usage:**

```bash
cd scripts/
python compare_ror_generation_wasta.py
```

The script will interactively prompt you to select:
1. A generators CSV file (`*_new_gens.csv`)
2. A profiles CSV file (`*_multi.csv`)

Configuration options at the top of the script:
```python
paths_file = "../paths.json"           # Path to configuration
years_to_process = [2030, 2040, 2050]  # Years to analyze
deviation_threshold_pct = 20           # Flag plants with >20% deviation
```

**Outputs** (saved to `data/nexuse/database/comparison_results/`):
- `generation_comparison_wasta_vs_future.csv` — Full comparison data
- `generation_comparison_wasta_vs_future.xlsx` — Multi-sheet Excel with summaries
- `generation_comparison_year_YYYY.png` — Visualization plots per year

**Visualizations include:**
- Scatter plot: Calculated vs Expected generation
- Histogram: Distribution of percentage differences
- Capacity factor comparison
- Box plot: Individual vs Aggregated plant deviations

## Output Files

### Main Pipeline Outputs

| File | Description |
|------|-------------|
| `*_new_gens.csv` | Complete generator list with updated RoR plants |
| `*_new_gens_RoRonly.csv` | RoR-only subset of generators |
| `*_multi.csv` | Full profiles database with filled generation data |
| `*_multi_RoRonly.csv` | RoR-only profiles |
| `validation_logs/*.txt` | Detailed validation reports |
| `zero_inflow_check.csv` | Plants with data quality issues |

### Comparison Script Outputs

Located in `data/nexuse/database/comparison_results/`:

| File | Description |
|------|-------------|
| `generation_comparison_wasta_vs_future.csv` | Per-plant comparison data |
| `generation_comparison_wasta_vs_future.xlsx` | Multi-sheet report with summaries |
| `generation_comparison_year_YYYY.png` | Visualization plots per scenario year |

## Technical Details

### Plant Aggregation

Plants below `MIN_CAPACITY` (default: 5 MW) are aggregated at the bus level (in both hydro modes; this is unrelated to the aggregated hydro representation):
- Capacities are summed
- Generation profiles are combined
- Names follow pattern: `Agg_{BusID}_{Year}`

### Coordinate Systems

- **WASTA data**: EPSG:2056 (Swiss LV95)
- **Nexus-e bus data**: EPSG:21781 (Swiss LV03) → converted to EPSG:2056

### Profile Data Format

Profiles follow Nexus-e conventions:
- Columns 0-6: Metadata (Profile Number, Name, year, type, resolution, unit)
- Columns 7-8766: Hourly values (8760 hours)
- Final columns: Statistics (SUM, MAX, MIN, AVG, Std Dev)

## Input Data Requirements

### WASTA Excel File

Required columns from `wasta_2023_updated.xlsx`:
- `ZE-Nr` - Plant identifier
- `ZE-Name` - Plant name
- `ZE-Koordinaten unscharf (Ost/Nord)` - Coordinates
- `WKA-Typ` - Plant type (L = run-of-river)
- `("LGENERATOR[MW]"/100)*"PROZ.ANTEILCH"` - Capacity (Swiss share)
- `ZE-Erste/Letzte Inbetriebnahme` - Operational dates

### NetCDF Generation Data

Required structure:
- Dimension: `hydropower` (WASTA plant IDs)
- Dimension: `time` (hourly timestamps)
- Variable: `gen` (generation in appropriate units)

> **Note:** Data must be bias-corrected prior to use. This tool reads the NetCDF data directly without any bias correction.

### Nexus-e Database

Required sheets in the Excel database:
- `bus` - Grid bus definitions with coordinates
- `gens` - Generator specifications
- `profiles` - Time series profiles

## Data Availability

The following data files are **not included** in this repository due to size or licensing:

- `paths.json` — User-specific configuration (create from `paths_example.json`)
- `Nexuse_DB-Input_*.xlsx` — Nexus-e database files
- `ds_hydropower_ror_*.nc` — NetCDF hydropower generation data

**Included:**
- `wasta_2023_updated.xlsx` — WASTA Swiss hydropower statistics

Contact the repository maintainer for information on obtaining the excluded datasets.

## Related Repositories

- [hydro-storage-preprocessing](https://github.com/Energy-Science-Center/hydro-storage-preprocessing) — Reservoir inflow time series preprocessing for hydropower storage plants (NetCDF → Nexus-e)

## Citation

If you use this code in your research, please cite:

```
Recent climate impacts on run-of-river hydropower and electricity systems planning in Switzerland
```

and the hydropower–catchment dataset the input data are based on:

```
Haddad, Y. Y., Raycheva, E., Savelsberg, J., Sieber, P., Gudmundsson, L., and Seneviratne, S. I.:
HP-CatCH: linking hydropower infrastructure to their hydrological catchments in Switzerland,
Earth Syst. Sci. Data Discuss. [preprint], https://doi.org/10.5194/essd-2026-448, in review, 2026.
```

## Contact

Yasser Haddad / Elena Raycheva @ ETHZ
