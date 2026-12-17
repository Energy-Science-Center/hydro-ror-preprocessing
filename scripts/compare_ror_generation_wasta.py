"""
Script to compare calculated future RoR generation with WASTA expected generation.

This script:
1. Calculates annual generation from capacity factor profiles (future scenarios)
2. Loads expected annual generation from WASTA database
3. Compares calculated vs expected generation for each plant
4. Identifies plants with significant deviations
5. Produces comparison reports and visualizations

Comparison metrics:
- Absolute difference (GWh)
- Relative difference (%)
- Ratio (calculated / expected)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import json

# ========== USER CONFIGURATION ==========
# Path to paths.json (same as used by match_wasta_nexuse.py)
paths_file = "../paths.json"

# Years to process
years_to_process = [2030, 2040, 2050]

# Threshold for flagging deviations
deviation_threshold_pct = 20  # Flag if difference > 20%

# ========================================


def select_file_from_directory(directory: Path, pattern: str, file_type: str) -> Path:
    """
    Scan a directory for files matching a pattern and prompt user to select one.
    
    Returns full Path to selected file.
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
                selected = files[idx]
                print(f"✓ Selected: {selected.name}\n")
                return selected
            else:
                print(f"Please enter a number between 1 and {len(files)}")
        except ValueError:
            print("Please enter a valid number")


def calculate_annual_generation(df_gens, df_profiles, year):
    """
    Calculate annual generation for RoR plants in a specific year.
    
    Returns DataFrame with: name, WASTANumber, P_max_MW, annual_generation_GWh, avg_capacity_factor
    """
    
    # Filter for RoR plants for this year
    df_ror = df_gens[df_gens['SubType'] == 'RoR'].copy()
    df_ror = df_ror[df_ror['name'].str.endswith(f'_{year}')]
    
    print(f"\nProcessing year {year}: {len(df_ror)} RoR plants")
    
    results = []
    
    for idx, gen in df_ror.iterrows():
        gen_name = gen['name']
        profile_id = gen['idProfile']
        p_max_mw = gen['P_gen_max in 2015 (MW)']
        wasta_num = gen.get('WASTANumber', None)
        
        # Skip if no capacity or WASTA number
        if pd.isna(p_max_mw) or p_max_mw == 0:
            continue
        
        # Find profile
        profile_row = df_profiles[df_profiles['Profile Number'] == profile_id]
        if profile_row.empty:
            continue
        
        try:
            # Extract hourly data (starts at column 7, after metadata columns)
            # Columns 0-6: Profile Number, Name, year, type, resolution, unit, (then hourly data)
            hourly_data = profile_row.iloc[0, 7:7+8760].values.astype(float)
            
            # Calculate annual generation
            # hourly_data = capacity factor (0-1), p_max_mw = MW
            # sum(CF * MW) = MWh, divide by 1000 to get GWh
            annual_generation_mwh = (hourly_data * p_max_mw).sum()
            annual_generation_gwh = annual_generation_mwh / 1000
            avg_capacity_factor = hourly_data.mean()
            
            # Parse WASTA number(s)
            if pd.notna(wasta_num):
                if isinstance(wasta_num, str):
                    # Handle list format "[123, 456]" or comma-separated "123, 456"
                    import ast
                    try:
                        if wasta_num.strip().startswith('['):
                            wasta_list = ast.literal_eval(wasta_num)
                        else:
                            wasta_list = [int(w.strip()) for w in wasta_num.split(',')]
                    except:
                        wasta_list = [wasta_num]
                elif isinstance(wasta_num, (int, float)):
                    wasta_list = [int(wasta_num)]
                elif isinstance(wasta_num, list):
                    wasta_list = wasta_num
                else:
                    wasta_list = []
            else:
                wasta_list = []
            
            results.append({
                'name': gen_name,
                'name_base': gen_name.rsplit('_', 1)[0],  # Name without year suffix
                'Gen_ID': gen['Gen_ID'],
                'year': year,
                'WASTANumber': wasta_list,
                'num_plants_aggregated': len(wasta_list) if len(wasta_list) > 1 else 1,
                'is_aggregated': len(wasta_list) > 1,
                'P_max_MW': p_max_mw,
                'annual_generation_GWh': annual_generation_gwh,
                'avg_capacity_factor': avg_capacity_factor,
                'full_load_hours': annual_generation_mwh / p_max_mw if p_max_mw > 0 else 0,
            })
            
        except Exception as e:
            print(f"  [ERROR] {gen_name}: {e}")
            continue
    
    return pd.DataFrame(results)


def load_wasta_expected_generation(wasta_path):
    """
    Load expected annual generation from WASTA database.
    
    Returns DataFrame with: ZE-Nr (WASTA number), expected_generation_GWh, plant_name
    """
    
    print("\nLoading WASTA expected generation data...")
    
    df_wasta = pd.read_excel(wasta_path)
    
    # Extract relevant columns
    # Column names from WASTA (using Swiss share columns to match main script):
    # - "ZE-Nr" = WASTA Number
    # - "ZE-Name" = Plant name
    # - '("PROD.OHNEUMWÄLZBETRIEB-J."/100)*"PROZ.ANTEILCH"' = Annual production (Swiss share, GWh)
    # - '("LGENERATOR[MW]"/100)*"PROZ.ANTEILCH"' = Installed capacity (Swiss share, MW)
    
    df_wasta_gen = df_wasta[[
        'ZE-Nr',
        'ZE-Name',
        '("PROD.OHNEUMWÄLZBETRIEB-J."/100)*"PROZ.ANTEILCH"',
        '("LGENERATOR[MW]"/100)*"PROZ.ANTEILCH"'
    ]].copy()
    
    df_wasta_gen.columns = ['WASTANumber', 'plant_name', 'expected_generation_GWh', 'wasta_capacity_MW']
    
    # Remove rows with missing generation data
    df_wasta_gen = df_wasta_gen[df_wasta_gen['expected_generation_GWh'].notna()]
    df_wasta_gen = df_wasta_gen[df_wasta_gen['expected_generation_GWh'] > 0]
    
    print(f"✓ Loaded {len(df_wasta_gen)} plants with expected generation data")
    
    return df_wasta_gen


def compare_generation(df_calculated, df_wasta):
    """
    Compare calculated future generation with WASTA expected generation.
    
    Handles both individual plants and aggregated plants.
    """
    
    print("\nComparing calculated vs expected generation...")
    
    comparisons = []
    
    for idx, calc in df_calculated.iterrows():
        wasta_numbers = calc['WASTANumber']
        
        if not wasta_numbers or len(wasta_numbers) == 0:
            print(f"  [WARNING] {calc['name']}: No WASTA number available")
            continue
        
        # Get expected generation from WASTA for this plant (or plants if aggregated)
        expected_total = 0
        wasta_capacity_total = 0
        plant_names = []
        
        for wasta_num in wasta_numbers:
            wasta_match = df_wasta[df_wasta['WASTANumber'] == wasta_num]
            
            if not wasta_match.empty:
                expected_gen = wasta_match.iloc[0]['expected_generation_GWh']
                wasta_cap = wasta_match.iloc[0]['wasta_capacity_MW']
                plant_name = wasta_match.iloc[0]['plant_name']
                
                expected_total += expected_gen
                wasta_capacity_total += wasta_cap if pd.notna(wasta_cap) else 0
                plant_names.append(plant_name)
        
        if expected_total == 0:
            print(f"  [WARNING] {calc['name']}: No expected generation found in WASTA")
            continue
        
        # Calculate differences
        calculated_gen = calc['annual_generation_GWh']
        diff_gwh = calculated_gen - expected_total
        diff_pct = (diff_gwh / expected_total) * 100
        ratio = calculated_gen / expected_total
        
        # Calculate expected capacity factor
        # expected_total is in GWh, convert to MWh by *1000 for CF calculation
        expected_cf = (expected_total * 1000) / (wasta_capacity_total * 8760) if wasta_capacity_total > 0 else np.nan
        
        comparisons.append({
            'name': calc['name'],
            'name_base': calc['name_base'],
            'year': calc['year'],
            'is_aggregated': calc['is_aggregated'],
            'num_plants': calc['num_plants_aggregated'],
            'WASTANumbers': wasta_numbers,
            'wasta_plant_names': ', '.join(plant_names) if plant_names else '',
            
            # Capacities
            'nexuse_capacity_MW': calc['P_max_MW'],
            'wasta_capacity_MW': wasta_capacity_total,
            'capacity_diff_MW': calc['P_max_MW'] - wasta_capacity_total,
            'capacity_diff_pct': ((calc['P_max_MW'] - wasta_capacity_total) / wasta_capacity_total * 100) if wasta_capacity_total > 0 else np.nan,
            
            # Generation
            'calculated_generation_GWh': calculated_gen,
            'expected_generation_GWh': expected_total,
            'diff_GWh': diff_gwh,
            'diff_pct': diff_pct,
            'ratio_calc_to_expected': ratio,
            
            # Capacity factors
            'calculated_CF': calc['avg_capacity_factor'],
            'expected_CF': expected_cf,
            'CF_diff': calc['avg_capacity_factor'] - expected_cf if pd.notna(expected_cf) else np.nan,
            
            # Full load hours (expected_total in GWh * 1000 = MWh, divided by MW = hours)
            'calculated_FLH': calc['full_load_hours'],
            'expected_FLH': (expected_total * 1000) / wasta_capacity_total if wasta_capacity_total > 0 else np.nan,
        })
    
    df_comparison = pd.DataFrame(comparisons)
    
    if df_comparison.empty:
        print("  ✗ No valid comparisons could be made")
        return df_comparison
    
    print(f"✓ Compared {len(df_comparison)} plants")
    
    # Flag significant deviations (only percentage threshold)
    df_comparison['flag_deviation'] = (
        abs(df_comparison['diff_pct']) > deviation_threshold_pct
    )
    
    num_flagged = df_comparison['flag_deviation'].sum()
    print(f"  ⚠️  {num_flagged} plants flagged with >{deviation_threshold_pct}% deviation")
    
    return df_comparison


def print_summary_statistics(df_comparison, year):
    """Print summary statistics for a given year."""
    
    print(f"\n{'=' * 70}")
    print(f"SUMMARY STATISTICS - YEAR {year}")
    print(f"{'=' * 70}")
    
    df_year = df_comparison[df_comparison['year'] == year]
    
    if df_year.empty:
        print("No data available")
        return
    
    print(f"\nTotal plants: {len(df_year)}")
    print(f"  Individual: {(~df_year['is_aggregated']).sum()}")
    print(f"  Aggregated: {df_year['is_aggregated'].sum()}")
    
    print(f"\n--- GENERATION COMPARISON ---")
    print(f"Total calculated generation: {df_year['calculated_generation_GWh'].sum():.2f} GWh")
    print(f"Total expected generation:   {df_year['expected_generation_GWh'].sum():.2f} GWh")
    print(f"Overall difference:          {df_year['diff_GWh'].sum():.2f} GWh ({df_year['diff_GWh'].sum() / df_year['expected_generation_GWh'].sum() * 100:.1f}%)")
    
    print(f"\n--- CAPACITY FACTORS ---")
    print(f"Average calculated CF: {df_year['calculated_CF'].mean():.3f}")
    print(f"Average expected CF:   {df_year['expected_CF'].mean():.3f}")
    
    print(f"\n--- DEVIATION ANALYSIS ---")
    print(f"Mean absolute difference:  {df_year['diff_GWh'].abs().mean():.2f} GWh")
    print(f"Mean percentage difference: {df_year['diff_pct'].abs().mean():.1f}%")
    print(f"Plants within ±10%:        {(abs(df_year['diff_pct']) <= 10).sum()} ({(abs(df_year['diff_pct']) <= 10).sum() / len(df_year) * 100:.1f}%)")
    print(f"Plants within ±20%:        {(abs(df_year['diff_pct']) <= 20).sum()} ({(abs(df_year['diff_pct']) <= 20).sum() / len(df_year) * 100:.1f}%)")
    print(f"Flagged deviations:        {df_year['flag_deviation'].sum()}")
    
    # Top overestimators and underestimators
    print(f"\n--- TOP 5 OVERESTIMATORS (calculated > expected) ---")
    top_over = df_year.nlargest(5, 'diff_pct')[['name', 'calculated_generation_GWh', 'expected_generation_GWh', 'diff_GWh', 'diff_pct']]
    print(top_over.to_string(index=False))
    
    print(f"\n--- TOP 5 UNDERESTIMATORS (calculated < expected) ---")
    top_under = df_year.nsmallest(5, 'diff_pct')[['name', 'calculated_generation_GWh', 'expected_generation_GWh', 'diff_GWh', 'diff_pct']]
    print(top_under.to_string(index=False))


def create_visualizations(df_comparison, output_dir):
    """Create comparison visualizations."""
    
    print("\nCreating visualizations...")
    
    output_path = Path(output_dir)
    
    # Set style
    sns.set_style("whitegrid")
    
    for year in df_comparison['year'].unique():
        df_year = df_comparison[df_comparison['year'] == year]
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'Generation Comparison - Year {year}', fontsize=16, fontweight='bold')
        
        # 1. Scatter plot: Calculated vs Expected
        ax1 = axes[0, 0]
        scatter = ax1.scatter(
            df_year['expected_generation_GWh'],
            df_year['calculated_generation_GWh'],
            c=df_year['diff_pct'],
            cmap='RdYlGn_r',
            s=50,
            alpha=0.6,
            edgecolors='black',
            linewidth=0.5
        )
        # Add diagonal line (perfect agreement)
        max_val = max(df_year['expected_generation_GWh'].max(), df_year['calculated_generation_GWh'].max())
        ax1.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Perfect agreement')
        ax1.set_xlabel('Expected Generation (GWh) - WASTA', fontsize=10)
        ax1.set_ylabel('Calculated Generation (GWh) - Future', fontsize=10)
        ax1.set_title('Calculated vs Expected Generation', fontsize=12)
        ax1.legend()
        plt.colorbar(scatter, ax=ax1, label='Difference (%)')
        
        # 2. Histogram of percentage differences
        ax2 = axes[0, 1]
        ax2.hist(df_year['diff_pct'], bins=30, edgecolor='black', alpha=0.7)
        ax2.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero difference')
        ax2.axvline(df_year['diff_pct'].mean(), color='blue', linestyle='--', linewidth=2, label=f'Mean: {df_year["diff_pct"].mean():.1f}%')
        ax2.set_xlabel('Percentage Difference (%)', fontsize=10)
        ax2.set_ylabel('Number of Plants', fontsize=10)
        ax2.set_title('Distribution of Percentage Differences', fontsize=12)
        ax2.legend()
        
        # 3. Capacity factor comparison
        ax3 = axes[1, 0]
        ax3.scatter(df_year['expected_CF'], df_year['calculated_CF'], alpha=0.6, edgecolors='black', linewidth=0.5)
        max_cf = max(df_year['expected_CF'].max(), df_year['calculated_CF'].max())
        ax3.plot([0, max_cf], [0, max_cf], 'k--', alpha=0.5, label='Perfect agreement')
        ax3.set_xlabel('Expected Capacity Factor - WASTA', fontsize=10)
        ax3.set_ylabel('Calculated Capacity Factor - Future', fontsize=10)
        ax3.set_title('Capacity Factor Comparison', fontsize=12)
        ax3.legend()
        
        # 4. Box plot: Individual vs Aggregated
        ax4 = axes[1, 1]
        data_to_plot = [
            df_year[~df_year['is_aggregated']]['diff_pct'].dropna(),
            df_year[df_year['is_aggregated']]['diff_pct'].dropna()
        ]
        bp = ax4.boxplot(data_to_plot, labels=['Individual', 'Aggregated'], patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        ax4.axhline(0, color='red', linestyle='--', linewidth=2)
        ax4.set_ylabel('Percentage Difference (%)', fontsize=10)
        ax4.set_title('Deviation by Plant Type', fontsize=12)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        fig_path = output_path / f'generation_comparison_year_{year}.png'
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  ✓ Saved: {fig_path}")


def main():
    """Main execution function."""
    
    print("=" * 70)
    print("RoR Generation Comparison: Future vs WASTA Expected")
    print("=" * 70)
    
    # Load paths configuration
    print("\nLoading paths configuration...")
    try:
        paths = json.load(open(paths_file))
        path_data = Path(paths["path_data"])
        path_data_nexuse = Path(paths["path_data_nexuse"])
        path_nexuse_db = path_data_nexuse / "database"
        path_wasta = path_data / "hydropower" / "stats_hydropower_ch"
        print(f"✓ Paths loaded from {paths_file}")
    except Exception as e:
        print(f"✗ Error loading paths: {e}")
        return
    
    # Create output directory
    output_path = path_nexuse_db / "comparison_results"
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"✓ Output directory: {output_path}")
    
    # ===== FILE SELECTION =====
    # Select generators CSV file
    gens_csv_path = select_file_from_directory(
        path_nexuse_db,
        "*_new_gens.csv",
        "Generators (CSV)"
    )
    
    # Select profiles CSV file
    profiles_csv_path = select_file_from_directory(
        path_nexuse_db,
        "*_multi.csv",
        "Profiles (CSV)"
    )
    
    # Load data
    print("\nLoading data files...")
    try:
        df_gens = pd.read_csv(gens_csv_path, header=0)
        print(f"✓ Loaded generators: {len(df_gens)} total")
    except Exception as e:
        print(f"✗ Error loading generators: {e}")
        return
    
    try:
        df_profiles = pd.read_csv(profiles_csv_path, header=0)
        print(f"✓ Loaded profiles: {len(df_profiles)} total")
    except Exception as e:
        print(f"✗ Error loading profiles: {e}")
        return
    
    # Load WASTA data (still Excel)
    wasta_file = path_wasta / "wasta_2023_updated.xlsx"
    try:
        df_wasta = load_wasta_expected_generation(wasta_file)
    except Exception as e:
        print(f"✗ Error loading WASTA data: {e}")
        return
    
    # Calculate generation for each year
    all_calculated = []
    all_comparisons = []
    
    for year in years_to_process:
        df_calc = calculate_annual_generation(df_gens, df_profiles, year)
        all_calculated.append(df_calc)
        
        df_comp = compare_generation(df_calc, df_wasta)
        all_comparisons.append(df_comp)
        
        if not df_comp.empty:
            print_summary_statistics(df_comp, year)
    
    # Combine all years
    df_all_calculated = pd.concat(all_calculated, ignore_index=True)
    df_all_comparisons = pd.concat(all_comparisons, ignore_index=True)
    
    if df_all_comparisons.empty:
        print("\n✗ No comparisons could be generated")
        return
    
    # Save results
    print(f"\n{'=' * 70}")
    print("Saving results...")
    
    # Save comparison to CSV
    csv_path = output_path / "generation_comparison_wasta_vs_future.csv"
    df_all_comparisons.to_csv(csv_path, index=False)
    print(f"✓ Saved CSV: {csv_path}")
    
    # Save to Excel with multiple sheets
    excel_path = output_path / "generation_comparison_wasta_vs_future.xlsx"
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # All comparisons
        df_all_comparisons.to_excel(writer, sheet_name='All_Comparisons', index=False)
        
        # Flagged deviations only
        df_flagged = df_all_comparisons[df_all_comparisons['flag_deviation']]
        df_flagged.to_excel(writer, sheet_name='Flagged_Deviations', index=False)
        
        # By year
        for year in years_to_process:
            df_year = df_all_comparisons[df_all_comparisons['year'] == year]
            if not df_year.empty:
                df_year.to_excel(writer, sheet_name=f'Year_{year}', index=False)
        
        # Summary statistics
        summary = df_all_comparisons.groupby('year').agg({
            'calculated_generation_GWh': 'sum',
            'expected_generation_GWh': 'sum',
            'diff_GWh': 'sum',
            'diff_pct': 'mean',
            'name': 'count',
            'flag_deviation': 'sum'
        }).rename(columns={'name': 'num_plants', 'flag_deviation': 'num_flagged'})
        summary['overall_diff_pct'] = (summary['diff_GWh'] / summary['expected_generation_GWh']) * 100
        summary.to_excel(writer, sheet_name='Summary_by_Year')
    
    print(f"✓ Saved Excel: {excel_path}")
    
    # Create visualizations
    try:
        create_visualizations(df_all_comparisons, output_path)
    except Exception as e:
        print(f"⚠️  Warning: Could not create visualizations: {e}")
    
    print(f"\n{'=' * 70}")
    print("Comparison complete!")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
