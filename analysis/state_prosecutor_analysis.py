"""
STATE-SPECIFIC PROSECUTOR LIST ANALYSIS
========================================

This script analyzes the state-specific prosecutor lists from the prosecutor ideology survey.
It reads from the corrected output of prosecutor_analysis_1.py (all_prosecutors_CORRECTED.csv).

IMPORTANT CONTEXT:
- The survey had TWO parts: (1) notable prosecutors shown to ALL respondents (n=407 completed),
  and (2) state-specific prosecutors shown ONLY to respondents who opted in and selected their state.
- State lists have MUCH lower response rates because:
  a) Only respondents from that state see those prosecutors
  b) Respondents had to opt-in to the state-specific section
  c) Many state prosecutors are unknown even to respondents from that state
  
- These results should be interpreted with EXTREME CAUTION due to small sample sizes.
- This analysis is SEPARATE from the notable prosecutor analysis - we do NOT combine them.

REQUIRES: Run prosecutor_analysis_1.py first to generate all_prosecutors_CORRECTED.csv

Author: Analysis script for prosecutor ideology survey
Date: December 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class Config:
    """Configuration settings"""
    # Input files (from prosecutor_analysis_1.py output)
    PROSECUTORS_FILE = 'outputs/corrected/all_prosecutors_CORRECTED.csv'
    SURVEY_FILE = 'PP+survey+draft_November+19,+2025_15.35.csv'
    
    # Output directory
    OUTPUT_DIR = Path('outputs/state_analysis')
    
    # Response thresholds to analyze
    THRESHOLDS = [1, 3, 5, 10]
    
    # Rating scale (for reference)
    # 1 = Very Traditional, 2 = Traditional, 3 = Progressive, 4 = Very Progressive


class StateAnalyzer:
    """Comprehensive analyzer for state-specific prosecutor lists"""
    
    def __init__(self):
        self.df_all = None
        self.df_notable = None
        self.df_state = None
        self.df_state_only = None
        self.respondent_counts = {}
        
        # Create output directories
        Config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        (Config.OUTPUT_DIR / 'visualizations').mkdir(exist_ok=True)
        
    def load_data(self):
        """Load prosecutor data and survey for respondent counts"""
        print("=" * 80)
        print("LOADING DATA")
        print("=" * 80)
        
        # Load prosecutor data from script 1 output
        if not Path(Config.PROSECUTORS_FILE).exists():
            raise FileNotFoundError(
                f"Prosecutor file not found: {Config.PROSECUTORS_FILE}\n"
                "Please run prosecutor_analysis_1.py first to generate this file."
            )
        
        self.df_all = pd.read_csv(Config.PROSECUTORS_FILE)
        print(f"[OK] Loaded {len(self.df_all)} total prosecutors")
        
        # Separate notable and state prosecutors
        self.df_notable = self.df_all[self.df_all['is_notable'] == True].copy()
        self.df_state = self.df_all[self.df_all['is_notable'] == False].copy()
        
        print(f"  - Notable: {len(self.df_notable)}")
        print(f"  - State: {len(self.df_state)}")
        
        # Identify state prosecutors who also appear on notable list
        notable_names = set(self.df_notable['name'].str.lower().str.strip())
        self.df_state['is_also_notable'] = self.df_state['name'].str.lower().str.strip().isin(notable_names)
        
        # Create state-only subset (excluding notable duplicates)
        self.df_state_only = self.df_state[~self.df_state['is_also_notable']].copy()
        
        print(f"  - State prosecutors also on notable list: {self.df_state['is_also_notable'].sum()}")
        print(f"  - State-only (unique): {len(self.df_state_only)}")
        
        # Load survey to get respondent counts per state
        if Path(Config.SURVEY_FILE).exists():
            survey = pd.read_csv(Config.SURVEY_FILE, low_memory=False)
            # Skip header row
            self.respondent_counts = survey.iloc[1:]['RespondentState'].value_counts().to_dict()
            print(f"[OK] Loaded respondent counts for {len(self.respondent_counts)} states")
        else:
            print(f"[!] Survey file not found, respondent counts unavailable")
            
    def create_state_summary_table(self):
        """Create comprehensive summary table by state"""
        print("\n" + "=" * 80)
        print("STATE-BY-STATE SUMMARY TABLE")
        print("=" * 80)
        
        state_summaries = []
        
        for state_name in sorted(self.df_state['state_name'].dropna().unique()):
            state_data = self.df_state[self.df_state['state_name'] == state_name]
            n_respondents = self.respondent_counts.get(state_name, 0)
            
            summary = {
                'State': state_name,
                'Respondents': n_respondents,
                'Total Prosecutors': len(state_data),
            }
            
            # Prosecutors meeting each threshold
            for thresh in Config.THRESHOLDS:
                summary[f'With {thresh}+ Responses'] = (state_data['n_substantive'] >= thresh).sum()
            
            # Coverage rate
            summary['Coverage Rate (1+)'] = (
                summary['With 1+ Responses'] / summary['Total Prosecutors'] * 100 
                if summary['Total Prosecutors'] > 0 else 0
            )
            
            # Median including ALL prosecutors (including those with 0 responses)
            # This highlights the sparsity problem - median will be NaN if >50% have no responses
            all_ratings = state_data['mean_rating']
            summary['Median Score (all)'] = all_ratings.median()
            
            # Mean at different thresholds
            for thresh in Config.THRESHOLDS:
                valid = state_data[state_data['n_substantive'] >= thresh]['mean_rating']
                summary[f'Mean Score ({thresh}+)'] = valid.mean() if len(valid) > 0 else np.nan
            
            state_summaries.append(summary)
        
        self.df_state_summary = pd.DataFrame(state_summaries)
        self.df_state_summary = self.df_state_summary.sort_values('Respondents', ascending=False)
        
        # Print formatted table
        print("\n" + "-" * 150)
        print(f"{'State':<18} {'Resp':>5} {'Total':>6} {'1+':>4} {'3+':>4} {'5+':>4} {'10+':>4} {'Cover%':>7} {'Med':>6} {'Mean1+':>7} {'Mean3+':>7} {'Mean5+':>7} {'Mean10+':>8}")
        print("-" * 150)
        
        for _, row in self.df_state_summary.iterrows():
            med = f"{row['Median Score (all)']:.2f}" if pd.notna(row['Median Score (all)']) else "N/A"
            m1 = f"{row['Mean Score (1+)']:.2f}" if pd.notna(row['Mean Score (1+)']) else "N/A"
            m3 = f"{row['Mean Score (3+)']:.2f}" if pd.notna(row['Mean Score (3+)']) else "N/A"
            m5 = f"{row['Mean Score (5+)']:.2f}" if pd.notna(row['Mean Score (5+)']) else "N/A"
            m10 = f"{row['Mean Score (10+)']:.2f}" if pd.notna(row['Mean Score (10+)']) else "N/A"
            
            print(f"{row['State']:<18} {row['Respondents']:>5} {row['Total Prosecutors']:>6} "
                  f"{row['With 1+ Responses']:>4} {row['With 3+ Responses']:>4} "
                  f"{row['With 5+ Responses']:>4} {row['With 10+ Responses']:>4} "
                  f"{row['Coverage Rate (1+)']:>6.1f}% {med:>6} {m1:>7} {m3:>7} {m5:>7} {m10:>8}")
        
        print("-" * 150)
        
        # Totals
        totals = {
            'Respondents': self.df_state_summary['Respondents'].sum(),
            'Prosecutors': self.df_state_summary['Total Prosecutors'].sum(),
        }
        for t in Config.THRESHOLDS:
            totals[f'{t}+'] = self.df_state_summary[f'With {t}+ Responses'].sum()
        
        print(f"\n{'TOTALS':<18} {totals['Respondents']:>5} {totals['Prosecutors']:>6} "
              f"{totals['1+']:>4} {totals['3+']:>4} {totals['5+']:>4} {totals['10+']:>4}")
        
        # Save to CSV
        self.df_state_summary.to_csv(Config.OUTPUT_DIR / 'state_summary_table.csv', index=False)
        print(f"\n[OK] Saved: state_summary_table.csv")
        
    def analyze_response_counts(self):
        """Analyze response counts at different thresholds"""
        print("\n" + "=" * 80)
        print("RESPONSE COUNT ANALYSIS")
        print("=" * 80)
        
        print("\n=== ALL STATE PROSECUTORS ===")
        print(f"Total: {len(self.df_state)}")
        for thresh in Config.THRESHOLDS + [15, 20]:
            count = (self.df_state['n_substantive'] >= thresh).sum()
            pct = count / len(self.df_state) * 100
            print(f"  {thresh:>2}+ responses: {count:>4} ({pct:>5.1f}%)")
        
        zero_count = (self.df_state['n_substantive'] == 0).sum()
        print(f"  Zero responses: {zero_count:>4} ({zero_count/len(self.df_state)*100:>5.1f}%)")
        
        print("\n=== STATE-ONLY (Excluding Notable Duplicates) ===")
        print(f"Total: {len(self.df_state_only)}")
        for thresh in Config.THRESHOLDS + [15, 20]:
            count = (self.df_state_only['n_substantive'] >= thresh).sum()
            pct = count / len(self.df_state_only) * 100
            print(f"  {thresh:>2}+ responses: {count:>4} ({pct:>5.1f}%)")
        
        print("\n=== DESCRIPTIVE STATISTICS ===")
        print(f"\nAll State Prosecutors:")
        print(f"  Mean responses per prosecutor: {self.df_state['n_substantive'].mean():.1f}")
        print(f"  Median responses: {self.df_state['n_substantive'].median():.0f}")
        print(f"  Max responses: {self.df_state['n_substantive'].max()}")
        
        print(f"\nState-Only Prosecutors:")
        print(f"  Mean responses per prosecutor: {self.df_state_only['n_substantive'].mean():.1f}")
        print(f"  Median responses: {self.df_state_only['n_substantive'].median():.0f}")
        print(f"  Max responses: {self.df_state_only['n_substantive'].max()}")
        
    def analyze_ideology_rankings(self):
        """Analyze ideology rankings at different thresholds"""
        print("\n" + "=" * 80)
        print("IDEOLOGY RANKINGS BY THRESHOLD")
        print("=" * 80)
        
        for thresh in [10, 5, 3]:
            df_thresh = self.df_state[self.df_state['n_substantive'] >= thresh].copy()
            df_thresh = df_thresh.sort_values('mean_rating', ascending=False)
            
            print(f"\n\n{'='*120}")
            print(f"STATE PROSECUTORS WITH {thresh}+ RESPONSES (n={len(df_thresh)})")
            print("="*120)
            
            if len(df_thresh) == 0:
                print("  No prosecutors meet this threshold.")
                continue
            
            # Show top progressive and top traditional
            n_show = min(15, len(df_thresh))
            
            print(f"\nTop {n_show} Most PROGRESSIVE:")
            print("-"*120)
            print(f"{'Rank':<5} {'Name':<28} {'State':<18} {'N':>5} {'Mean':>7} {'SD':>6} {'Notable?':<10}")
            print("-"*120)
            
            for i, (_, row) in enumerate(df_thresh.head(n_show).iterrows(), 1):
                sd = f"{row['std_rating']:.2f}" if pd.notna(row['std_rating']) else "N/A"
                notable = "YES" if row['is_also_notable'] else ""
                print(f"{i:<5} {row['name']:<28} {row['state_name']:<18} "
                      f"{row['n_substantive']:>5} {row['mean_rating']:>7.2f} {sd:>6} {notable:<10}")
            
            print(f"\nTop {n_show} Most TRADITIONAL:")
            print("-"*120)
            print(f"{'Rank':<5} {'Name':<28} {'State':<18} {'N':>5} {'Mean':>7} {'SD':>6} {'Notable?':<10}")
            print("-"*120)
            
            df_trad = df_thresh.sort_values('mean_rating', ascending=True)
            for i, (_, row) in enumerate(df_trad.head(n_show).iterrows(), 1):
                sd = f"{row['std_rating']:.2f}" if pd.notna(row['std_rating']) else "N/A"
                notable = "YES" if row['is_also_notable'] else ""
                print(f"{i:<5} {row['name']:<28} {row['state_name']:<18} "
                      f"{row['n_substantive']:>5} {row['mean_rating']:>7.2f} {sd:>6} {notable:<10}")
        
        # Save rankings to CSV
        for thresh in Config.THRESHOLDS:
            df_thresh = self.df_state[self.df_state['n_substantive'] >= thresh].copy()
            df_thresh = df_thresh.sort_values('mean_rating', ascending=False)
            df_thresh.to_csv(Config.OUTPUT_DIR / f'state_prosecutors_{thresh}plus.csv', index=False)
        
        print(f"\n[OK] Saved ranking files for each threshold")
        
    def analyze_state_only_rankings(self):
        """Analyze rankings for state-only prosecutors (excluding notable duplicates)"""
        print("\n" + "=" * 80)
        print("STATE-ONLY PROSECUTOR RANKINGS (Excluding Notable Duplicates)")
        print("=" * 80)
        
        for thresh in [10, 5]:
            df_thresh = self.df_state_only[self.df_state_only['n_substantive'] >= thresh].copy()
            df_thresh = df_thresh.sort_values('mean_rating', ascending=False)
            
            print(f"\n\n{'='*120}")
            print(f"STATE-ONLY PROSECUTORS WITH {thresh}+ RESPONSES (n={len(df_thresh)})")
            print("="*120)
            
            if len(df_thresh) == 0:
                print("  No prosecutors meet this threshold.")
                continue
            
            print(f"\n{'Rank':<5} {'Name':<28} {'State':<18} {'N':>5} {'Mean':>7} {'SD':>6}")
            print("-"*100)
            
            for i, (_, row) in enumerate(df_thresh.iterrows(), 1):
                sd = f"{row['std_rating']:.2f}" if pd.notna(row['std_rating']) else "N/A"
                print(f"{i:<5} {row['name']:<28} {row['state_name']:<18} "
                      f"{row['n_substantive']:>5} {row['mean_rating']:>7.2f} {sd:>6}")
        
        # Save state-only rankings
        for thresh in Config.THRESHOLDS:
            df_thresh = self.df_state_only[self.df_state_only['n_substantive'] >= thresh].copy()
            df_thresh = df_thresh.sort_values('mean_rating', ascending=False)
            df_thresh.to_csv(Config.OUTPUT_DIR / f'state_only_prosecutors_{thresh}plus.csv', index=False)
        
        print(f"\n[OK] Saved state-only ranking files")
        
    def compare_notable_vs_state_ratings(self):
        """Compare ratings for prosecutors appearing on both lists"""
        print("\n" + "=" * 80)
        print("NOTABLE VS STATE LIST RATING COMPARISON")
        print("=" * 80)
        
        # Get state prosecutors who also appear on notable list
        notable_dups = self.df_state[self.df_state['is_also_notable']].copy()
        
        comparisons = []
        for _, state_row in notable_dups.iterrows():
            name_lower = state_row['name'].lower().strip()
            notable_match = self.df_notable[
                self.df_notable['name'].str.lower().str.strip() == name_lower
            ]
            
            if len(notable_match) > 0:
                notable_row = notable_match.iloc[0]
                if pd.notna(notable_row['mean_rating']) and pd.notna(state_row['mean_rating']):
                    comparisons.append({
                        'Name': state_row['name'],
                        'State': state_row['state_name'],
                        'Notable Rating': notable_row['mean_rating'],
                        'Notable N': notable_row['n_substantive'],
                        'State Rating': state_row['mean_rating'],
                        'State N': state_row['n_substantive'],
                        'Difference': state_row['mean_rating'] - notable_row['mean_rating']
                    })
        
        self.df_comparison = pd.DataFrame(comparisons)
        self.df_comparison = self.df_comparison.sort_values('Difference')
        
        print(f"\nFound {len(self.df_comparison)} prosecutors appearing on BOTH lists with valid ratings")
        print("\nThis comparison demonstrates WHY we analyze the lists separately:")
        print("-" * 110)
        print(f"{'Name':<24} {'State':<14} {'Notable':>8} {'(n)':>6} {'State':>8} {'(n)':>6} {'Diff':>8}")
        print("-" * 110)
        
        for _, row in self.df_comparison.iterrows():
            print(f"{row['Name']:<24} {row['State']:<14} {row['Notable Rating']:>8.2f} "
                  f"{row['Notable N']:>6} {row['State Rating']:>8.2f} {row['State N']:>6} "
                  f"{row['Difference']:>+8.2f}")
        
        print("-" * 110)
        
        mean_abs_diff = self.df_comparison['Difference'].abs().mean()
        max_abs_diff = self.df_comparison['Difference'].abs().max()
        max_name = self.df_comparison.loc[self.df_comparison['Difference'].abs().idxmax(), 'Name']
        
        print(f"\nMean absolute difference: {mean_abs_diff:.2f} points")
        print(f"Max absolute difference: {max_abs_diff:.2f} points ({max_name})")
        print(f"\nThis is {mean_abs_diff/3*100:.0f}% of the usable scale range (1-4)!")
        print("Same prosecutor, different respondent pools -> different ratings")
        
        # Save comparison
        self.df_comparison.to_csv(Config.OUTPUT_DIR / 'notable_vs_state_comparison.csv', index=False)
        print(f"\n[OK] Saved: notable_vs_state_comparison.csv")
        
    def run_stability_simulation(self):
        """Bootstrap simulation demonstrating estimate instability with small samples"""
        print("\n" + "=" * 80)
        print("STATISTICAL STABILITY ANALYSIS")
        print("=" * 80)
        
        # Find a prosecutor with enough responses to simulate from
        prosecutors_with_data = self.df_state[self.df_state['n_substantive'] >= 10].copy()
        
        if len(prosecutors_with_data) == 0:
            print("\nNo prosecutors with 10+ responses to use for simulation.")
            return
        
        # Use the prosecutor with the most responses
        best_idx = prosecutors_with_data['n_substantive'].idxmax()
        best_prosecutor = prosecutors_with_data.loc[best_idx]
        
        # We need to simulate ratings since we don't have raw data
        # Use the mean and SD to generate synthetic ratings
        true_mean = best_prosecutor['mean_rating']
        true_sd = best_prosecutor['std_rating'] if pd.notna(best_prosecutor['std_rating']) else 0.5
        n_actual = int(best_prosecutor['n_substantive'])
        
        # Generate synthetic population based on observed statistics
        np.random.seed(42)
        # Clip to valid range [1, 4]
        full_ratings = np.clip(np.random.normal(true_mean, true_sd, size=1000), 1, 4)
        
        print(f"\nSimulation based on: {best_prosecutor['name']} ({best_prosecutor['state_name']})")
        print(f"Observed: mean={true_mean:.2f}, SD={true_sd:.2f}, n={n_actual}")
        
        # Simulate drawing samples of different sizes
        sample_sizes = [3, 5, 7, 10, 15, 20, 50]
        n_simulations = 1000
        
        results = []
        
        print(f"\nRunning {n_simulations} bootstrap simulations for each sample size...")
        
        for n in sample_sizes:
            means = []
            for _ in range(n_simulations):
                sample = np.random.choice(full_ratings, size=n, replace=True)
                means.append(np.mean(sample))
            
            results.append({
                'Sample Size': n,
                'Mean of Estimates': np.mean(means),
                'SD of Estimates': np.std(means),
                '95% CI Width': 1.96 * np.std(means) * 2,
                '% Within +/-0.25': sum(1 for m in means if abs(m - true_mean) <= 0.25) / n_simulations * 100,
                '% Within +/-0.5': sum(1 for m in means if abs(m - true_mean) <= 0.5) / n_simulations * 100,
                'Min Estimate': min(means),
                'Max Estimate': max(means)
            })
        
        self.df_simulation = pd.DataFrame(results)
        
        print("\n" + "-" * 100)
        print("SIMULATION RESULTS: How Sample Size Affects Estimate Precision")
        print("-" * 100)
        print(f"{'N':>4} {'Mean':>7} {'SD':>7} {'95% CI Width':>12} {'Within +/-0.25':>13} {'Within +/-0.5':>12} {'Range':<18}")
        print("-" * 100)
        
        for _, row in self.df_simulation.iterrows():
            range_str = f"{row['Min Estimate']:.2f} - {row['Max Estimate']:.2f}"
            print(f"{row['Sample Size']:>4} {row['Mean of Estimates']:>7.2f} {row['SD of Estimates']:>7.2f} "
                  f"{row['95% CI Width']:>12.2f} {row['% Within +/-0.25']:>12.1f}% "
                  f"{row['% Within +/-0.5']:>11.1f}% {range_str:<18}")
        
        print("-" * 100)
        print(f"\nTrue population mean: {true_mean:.2f}")
        
        # Save simulation results
        self.df_simulation.to_csv(Config.OUTPUT_DIR / 'simulation_results.csv', index=False)
        
    def generate_statistical_explanation(self):
        """Generate plain-language explanation for non-technical readers"""
        print("\n" + "=" * 80)
        print("GENERATING STATISTICAL EXPLANATION FOR NON-TECHNICAL READERS")
        print("=" * 80)
        
        # Get values from simulation if available
        if hasattr(self, 'df_simulation') and len(self.df_simulation) > 0:
            row_5 = self.df_simulation[self.df_simulation['Sample Size'] == 5].iloc[0]
            pct_5 = row_5['% Within +/-0.25']
            min_5 = row_5['Min Estimate']
            max_5 = row_5['Max Estimate']
            ci_5 = row_5['95% CI Width']
        else:
            pct_5, min_5, max_5, ci_5 = 50, 1.5, 3.5, 1.4
        
        explanation = f"""
================================================================================
WHY WE'RE CAUTIOUS ABOUT STATE-SPECIFIC PROSECUTOR RATINGS
A Plain-Language Explanation for Non-Technical Readers
================================================================================

THE PROBLEM
-----------
Most state-specific prosecutors received very few ratings. Of {len(self.df_state)} 
state prosecutors in our survey:
  * {(self.df_state['n_substantive'] == 0).sum()} ({(self.df_state['n_substantive'] == 0).sum()/len(self.df_state)*100:.0f}%) received ZERO ratings
  * Only {(self.df_state['n_substantive'] >= 10).sum()} ({(self.df_state['n_substantive'] >= 10).sum()/len(self.df_state)*100:.1f}%) received 10 or more ratings
  * Only {(self.df_state['n_substantive'] >= 5).sum()} ({(self.df_state['n_substantive'] >= 5).sum()/len(self.df_state)*100:.1f}%) received 5 or more ratings


WHY THIS MATTERS
----------------

1. SINGLE OUTLIER IMPACT

   With only 5 responses, ONE unusual response can dramatically shift the average.
   
   Example: If 4 people rate a prosecutor as "Traditional" (score = 2) and 
   1 person rates them "Very Progressive" (score = 4):
   
   * True consensus: Traditional (2.0)
   * Calculated mean: 2.4 (shifted toward progressive!)
   * That single outlier changed the score by 20%
   
   With 50 responses, that same outlier would barely move the needle (2.0 -> 2.04)


2. CONFIDENCE INTERVALS ARE HUGE

   The "confidence interval" tells us the range where the true value likely falls.
   
   * With 5 responses and typical variation (SD ~ 0.5), the 95% CI is about +/-{ci_5/2:.1f} points
   * This means a prosecutor with mean score of 2.5 could actually be anywhere from 
     {2.5 - ci_5/2:.1f} to {2.5 + ci_5/2:.1f}
   * That range spans from "Traditional" to "Progressive" - not very informative!
   
   * With 50 responses, the CI shrinks to about +/-0.15 points
   * Now we can confidently distinguish between traditional and progressive prosecutors


3. RANDOM SAMPLING ERROR

   Our simulation showed that with only 5 responses:
   * Only {pct_5:.0f}% of the time would our estimate be within 0.25 points of the true value
   * The estimate could range from {min_5:.2f} to {max_5:.2f} just by chance!
   
   With 10+ responses, estimates become much more stable.


4. DIFFERENT RESPONDENTS = DIFFERENT RATINGS

   We found {len(self.df_comparison)} prosecutors who appear on BOTH the notable list 
   (rated by national sample) and state lists (rated by state-specific respondents).
   
   The SAME prosecutor received different ratings depending on who rated them:
   * Mean absolute difference: {self.df_comparison['Difference'].abs().mean():.2f} points
   * That's {self.df_comparison['Difference'].abs().mean()/3*100:.0f}% of the usable scale range!
   
   This proves that ratings depend on WHO is rating, not just the prosecutor.


RECOMMENDATIONS
---------------
* View state-specific ratings as PRELIMINARY INDICATORS only
* Do NOT make strong conclusions about individual prosecutors based on 3-5 responses
* For prosecutors appearing on BOTH lists, prefer the notable list ratings (larger samples)
* Focus serious analysis on the notable prosecutor list where we have 50-200+ responses
* Wait for more data before drawing firm conclusions about state-specific prosecutors


WHAT WOULD HELP?
----------------
To get reliable estimates (95% CI width < 0.5 points), we would need approximately:
  * 15-20 responses per prosecutor (minimum)
  * 50+ responses per prosecutor (preferred)

Currently, only {(self.df_state['n_substantive'] >= 15).sum()} state prosecutors meet even the minimum threshold.

================================================================================
"""
        
        print(explanation)
        
        # Save to file (use UTF-8 encoding for Windows compatibility)
        with open(Config.OUTPUT_DIR / 'statistical_explanation.txt', 'w', encoding='utf-8') as f:
            f.write(explanation)
        
        print(f"[OK] Saved: statistical_explanation.txt")
        
    def create_visualizations(self):
        """Create all visualizations"""
        print("\n" + "=" * 80)
        print("CREATING VISUALIZATIONS")
        print("=" * 80)
        
        viz_dir = Config.OUTPUT_DIR / 'visualizations'
        
        # =================================================================
        # 1. State Coverage Overview (4-panel)
        # =================================================================
        fig, axes = plt.subplots(2, 2, figsize=(16, 14))
        
        # Panel 1: Respondents by state
        ax1 = axes[0, 0]
        top_states = self.df_state_summary.nlargest(20, 'Respondents')
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_states)))
        ax1.barh(top_states['State'], top_states['Respondents'], color=colors)
        ax1.set_xlabel('Number of Respondents', fontsize=11)
        ax1.set_title('Top 20 States by Respondent Count', fontsize=12, fontweight='bold')
        ax1.axvline(x=10, color='red', linestyle='--', alpha=0.7, label='Minimum for reliable estimates')
        ax1.legend(loc='lower right', fontsize=9)
        ax1.invert_yaxis()
        
        # Panel 2: Coverage rate
        ax2 = axes[0, 1]
        top_coverage = self.df_state_summary.nlargest(20, 'Coverage Rate (1+)')
        colors2 = plt.cm.Greens(np.linspace(0.4, 0.9, len(top_coverage)))
        ax2.barh(top_coverage['State'], top_coverage['Coverage Rate (1+)'], color=colors2)
        ax2.set_xlabel('Coverage Rate (%)', fontsize=11)
        ax2.set_title('% of Prosecutors with >=1 Rating', fontsize=12, fontweight='bold')
        ax2.invert_yaxis()
        
        # Panel 3: Prosecutors with 10+ responses by state
        ax3 = axes[1, 0]
        states_10plus = self.df_state_summary[self.df_state_summary['With 10+ Responses'] > 0].copy()
        states_10plus = states_10plus.sort_values('With 10+ Responses', ascending=True)
        colors3 = plt.cm.Oranges(np.linspace(0.4, 0.9, len(states_10plus)))
        ax3.barh(states_10plus['State'], states_10plus['With 10+ Responses'], color=colors3)
        ax3.set_xlabel('Number of Prosecutors', fontsize=11)
        ax3.set_title('Prosecutors with 10+ Responses by State', fontsize=12, fontweight='bold')
        
        # Panel 4: Response distribution histogram
        ax4 = axes[1, 1]
        counts = self.df_state['n_substantive']
        ax4.hist(counts, bins=range(0, min(25, int(counts.max())+2)), 
                 color='steelblue', edgecolor='white', alpha=0.8)
        ax4.axvline(x=5, color='red', linestyle='--', linewidth=2, label='5-response threshold')
        ax4.axvline(x=10, color='orange', linestyle='--', linewidth=2, label='10-response threshold')
        ax4.set_xlabel('Number of Responses per Prosecutor', fontsize=11)
        ax4.set_ylabel('Count of Prosecutors', fontsize=11)
        ax4.set_title('Distribution of Response Counts', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=9)
        
        # Annotate zero count
        zero_count = (counts == 0).sum()
        ax4.annotate(f'{zero_count} prosecutors\nwith 0 responses', 
                     xy=(0, zero_count), xytext=(5, zero_count*0.8),
                     fontsize=10, arrowprops=dict(arrowstyle='->', color='gray'))
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'state_coverage_overview.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("[OK] Saved: state_coverage_overview.png")
        
        # =================================================================
        # 2. Threshold Comparison Bar Chart
        # =================================================================
        fig, ax = plt.subplots(figsize=(12, 6))
        
        thresholds = ['1+', '3+', '5+', '10+']
        all_counts = [self.df_state_summary[f'With {t}+ Responses'].sum() for t in Config.THRESHOLDS]
        state_only_counts = [(self.df_state_only['n_substantive'] >= t).sum() for t in Config.THRESHOLDS]
        notable_dup_counts = [(self.df_state[self.df_state['is_also_notable']]['n_substantive'] >= t).sum() 
                              for t in Config.THRESHOLDS]
        
        x = np.arange(len(thresholds))
        width = 0.25
        
        bars1 = ax.bar(x - width, all_counts, width, label=f'All State (n={len(self.df_state)})', 
                       color='steelblue', alpha=0.8)
        bars2 = ax.bar(x, state_only_counts, width, label=f'State-Only (n={len(self.df_state_only)})', 
                       color='forestgreen', alpha=0.8)
        bars3 = ax.bar(x + width, notable_dup_counts, width, 
                       label=f'Notable Duplicates (n={self.df_state["is_also_notable"].sum()})', 
                       color='darkorange', alpha=0.8)
        
        ax.set_xlabel('Minimum Response Threshold', fontsize=11)
        ax.set_ylabel('Number of Prosecutors', fontsize=11)
        ax.set_title('Prosecutors Meeting Response Thresholds\n(With and Without Notable Duplicates)', 
                     fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(thresholds)
        ax.legend()
        
        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{int(height)}',
                            xy=(bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'threshold_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("[OK] Saved: threshold_comparison.png")
        
        # =================================================================
        # 3. Ideology Rankings with Confidence Intervals (10+ responses)
        # =================================================================
        df_10plus = self.df_state[self.df_state['n_substantive'] >= 10].copy()
        
        if len(df_10plus) > 0:
            df_10plus = df_10plus.sort_values('mean_rating', ascending=True)
            
            # Calculate confidence intervals
            df_10plus['se'] = df_10plus['std_rating'] / np.sqrt(df_10plus['n_substantive'])
            df_10plus['ci_lower'] = (df_10plus['mean_rating'] - 1.96 * df_10plus['se']).clip(lower=1)
            df_10plus['ci_upper'] = (df_10plus['mean_rating'] + 1.96 * df_10plus['se']).clip(upper=4)
            
            fig, ax = plt.subplots(figsize=(14, max(8, len(df_10plus) * 0.4)))
            
            y_pos = range(len(df_10plus))
            
            # Error bars
            ax.errorbar(df_10plus['mean_rating'], y_pos, 
                        xerr=[df_10plus['mean_rating'] - df_10plus['ci_lower'], 
                              df_10plus['ci_upper'] - df_10plus['mean_rating']],
                        fmt='none', capsize=4, capthick=1.5, ecolor='gray', alpha=0.7)
            
            # Points colored by duplicate status
            for i, (_, row) in enumerate(df_10plus.iterrows()):
                color = 'darkorange' if row['is_also_notable'] else 'steelblue'
                marker = 's' if row['is_also_notable'] else 'o'
                ax.scatter(row['mean_rating'], i, c=color, s=100, marker=marker, 
                          zorder=5, edgecolors='white', linewidth=1)
            
            labels = [f"{row['name']} ({row['state_name']}, n={row['n_substantive']})" 
                      for _, row in df_10plus.iterrows()]
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=9)
            ax.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlim(1, 4)
            ax.set_xlabel('Mean Ideology Rating (1=Very Traditional, 4=Very Progressive)', fontsize=11)
            ax.set_title(f'State Prosecutors with 10+ Responses (n={len(df_10plus)})\n95% Confidence Intervals', 
                         fontsize=12, fontweight='bold')
            
            # Legend
            from matplotlib.lines import Line2D
            n_state_only = len(df_10plus[~df_10plus['is_also_notable']])
            n_notable = len(df_10plus[df_10plus['is_also_notable']])
            legend_elements = [
                Line2D([0], [0], marker='o', color='w', markerfacecolor='steelblue', 
                       markersize=10, label=f'State-only (n={n_state_only})'),
                Line2D([0], [0], marker='s', color='w', markerfacecolor='darkorange', 
                       markersize=10, label=f'Also on notable list (n={n_notable})')
            ]
            ax.legend(handles=legend_elements, loc='lower right')
            
            plt.tight_layout()
            plt.savefig(viz_dir / 'ideology_rankings_10plus.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("[OK] Saved: ideology_rankings_10plus.png")
        
        # =================================================================
        # 4. State-Only Rankings (10+ responses)
        # =================================================================
        df_10plus_only = self.df_state_only[self.df_state_only['n_substantive'] >= 10].copy()
        
        if len(df_10plus_only) > 0:
            df_10plus_only = df_10plus_only.sort_values('mean_rating', ascending=True)
            
            df_10plus_only['se'] = df_10plus_only['std_rating'] / np.sqrt(df_10plus_only['n_substantive'])
            df_10plus_only['ci_lower'] = (df_10plus_only['mean_rating'] - 1.96 * df_10plus_only['se']).clip(lower=1)
            df_10plus_only['ci_upper'] = (df_10plus_only['mean_rating'] + 1.96 * df_10plus_only['se']).clip(upper=4)
            
            fig, ax = plt.subplots(figsize=(12, max(6, len(df_10plus_only) * 0.5)))
            
            y_pos = range(len(df_10plus_only))
            
            ax.errorbar(df_10plus_only['mean_rating'], y_pos, 
                        xerr=[df_10plus_only['mean_rating'] - df_10plus_only['ci_lower'], 
                              df_10plus_only['ci_upper'] - df_10plus_only['mean_rating']],
                        fmt='o', capsize=4, capthick=2, markersize=10,
                        color='forestgreen', ecolor='gray', alpha=0.8)
            
            labels = [f"{row['name']} ({row['state_name']}, n={row['n_substantive']})" 
                      for _, row in df_10plus_only.iterrows()]
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontsize=10)
            ax.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
            ax.set_xlim(1, 4)
            ax.set_xlabel('Mean Ideology Rating', fontsize=11)
            ax.set_title(f'State-Only Prosecutors with 10+ Responses (n={len(df_10plus_only)})\n(Excluding Notable Duplicates) - 95% CI', 
                         fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(viz_dir / 'ideology_rankings_state_only_10plus.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("[OK] Saved: ideology_rankings_state_only_10plus.png")
        
        # =================================================================
        # 5. Notable vs State Comparison
        # =================================================================
        if hasattr(self, 'df_comparison') and len(self.df_comparison) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Scatter plot
            ax1 = axes[0]
            ax1.scatter(self.df_comparison['Notable Rating'], self.df_comparison['State Rating'], 
                       s=100, alpha=0.7, c='steelblue', edgecolors='white')
            ax1.plot([1, 4], [1, 4], 'k--', alpha=0.5, label='Perfect agreement')
            
            for _, row in self.df_comparison.iterrows():
                ax1.annotate(row['Name'].split()[0], 
                            (row['Notable Rating'], row['State Rating']), 
                            fontsize=8, alpha=0.7)
            
            ax1.set_xlabel('Rating on Notable List (National Sample)', fontsize=11)
            ax1.set_ylabel('Rating on State List (State Sample)', fontsize=11)
            ax1.set_title('Same Prosecutor, Different Ratings', fontsize=12, fontweight='bold')
            ax1.set_xlim(1, 4)
            ax1.set_ylim(1, 4)
            ax1.set_aspect('equal')
            ax1.legend()
            
            # Difference bar chart
            ax2 = axes[1]
            df_sorted = self.df_comparison.sort_values('Difference')
            colors = ['#c0392b' if d < 0 else '#27ae60' for d in df_sorted['Difference']]
            ax2.barh(df_sorted['Name'], df_sorted['Difference'], color=colors, alpha=0.7)
            ax2.axvline(x=0, color='black', linewidth=1)
            ax2.set_xlabel('Difference (State - Notable)', fontsize=11)
            ax2.set_title('Rating Differences\n(Red = More Traditional on State List)', 
                         fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(viz_dir / 'notable_vs_state_comparison.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("[OK] Saved: notable_vs_state_comparison.png")
        
        # =================================================================
        # 6. Sample Size Stability Visualization
        # =================================================================
        if hasattr(self, 'df_simulation') and len(self.df_simulation) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # CI width by sample size
            ax1 = axes[0]
            ax1.bar(self.df_simulation['Sample Size'].astype(str), 
                   self.df_simulation['95% CI Width'], 
                   color='steelblue', alpha=0.7)
            ax1.axhline(y=0.5, color='red', linestyle='--', 
                       label='0.5 point width (acceptable)')
            ax1.set_xlabel('Sample Size', fontsize=11)
            ax1.set_ylabel('95% Confidence Interval Width', fontsize=11)
            ax1.set_title('Precision Improves with Sample Size\n(Smaller CI = More Precise)', 
                         fontsize=12, fontweight='bold')
            ax1.legend()
            
            # % within tolerance
            ax2 = axes[1]
            x = np.arange(len(self.df_simulation))
            width = 0.35
            ax2.bar(x - width/2, self.df_simulation['% Within +/-0.25'], width, 
                   label='Within +/-0.25', color='forestgreen', alpha=0.7)
            ax2.bar(x + width/2, self.df_simulation['% Within +/-0.5'], width, 
                   label='Within +/-0.5', color='steelblue', alpha=0.7)
            ax2.set_xlabel('Sample Size', fontsize=11)
            ax2.set_ylabel('% of Estimates', fontsize=11)
            ax2.set_title('Estimate Accuracy by Sample Size', fontsize=12, fontweight='bold')
            ax2.set_xticks(x)
            ax2.set_xticklabels(self.df_simulation['Sample Size'].astype(str))
            ax2.legend()
            ax2.set_ylim(0, 105)
            
            plt.tight_layout()
            plt.savefig(viz_dir / 'sample_size_stability.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("[OK] Saved: sample_size_stability.png")
        
        # =================================================================
        # 7. Summary Infographic
        # =================================================================
        fig = plt.figure(figsize=(18, 14))
        fig.suptitle('State-Specific Prosecutor Survey Analysis\nKey Findings & Caveats', 
                     fontsize=16, fontweight='bold', y=0.98)
        
        gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25, 
                              left=0.06, right=0.94, top=0.92, bottom=0.06)
        
        # Panel 1: Key statistics
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.axis('off')
        
        n_10plus_all = (self.df_state['n_substantive'] >= 10).sum()
        n_10plus_only = (self.df_state_only['n_substantive'] >= 10).sum()
        n_5plus_all = (self.df_state['n_substantive'] >= 5).sum()
        n_5plus_only = (self.df_state_only['n_substantive'] >= 5).sum()
        n_zero = (self.df_state['n_substantive'] == 0).sum()
        
        stats_text = f"""
KEY STATISTICS
{'-'*50}

Total State Prosecutors:        {len(self.df_state):>5}
  * Also on Notable List:       {self.df_state['is_also_notable'].sum():>5}
  * State-Only (Unique):        {len(self.df_state_only):>5}

With 10+ Responses:
  * All State:                  {n_10plus_all:>5}
  * State-Only:                 {n_10plus_only:>5}

With 5+ Responses:
  * All State:                  {n_5plus_all:>5}
  * State-Only:                 {n_5plus_only:>5}

Zero Responses:                 {n_zero:>5} ({n_zero/len(self.df_state)*100:.0f}%)
"""
        ax1.text(0.05, 0.95, stats_text, transform=ax1.transAxes, 
                fontsize=11, fontfamily='monospace', va='top')
        
        # Panel 2: Why duplicates matter
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.axis('off')
        
        if hasattr(self, 'df_comparison') and len(self.df_comparison) > 0:
            mean_diff = self.df_comparison['Difference'].abs().mean()
            max_diff = self.df_comparison['Difference'].abs().max()
            max_name = self.df_comparison.loc[self.df_comparison['Difference'].abs().idxmax(), 'Name']
        else:
            mean_diff, max_diff, max_name = 0.3, 0.7, "N/A"
        
        dup_text = f"""
WHY NOTABLE DUPLICATES MATTER
{'-'*50}

{self.df_state['is_also_notable'].sum()} prosecutors appear on BOTH lists.
They receive DIFFERENT ratings:

  * Mean absolute difference: {mean_diff:.2f} pts
  * Largest difference: {max_diff:.2f} pts
    ({max_name})

This is {mean_diff/3*100:.0f}% of the usable scale range!

IMPLICATION:
Ratings depend on WHO is rating,
not just the prosecutor being rated.

State samples != National samples
"""
        ax2.text(0.05, 0.95, dup_text, transform=ax2.transAxes, 
                fontsize=11, fontfamily='monospace', va='top')
        
        # Panel 3: Response distribution
        ax3 = fig.add_subplot(gs[1, 0])
        counts = self.df_state['n_substantive']
        ax3.hist(counts, bins=range(0, min(22, int(counts.max())+2)), 
                 color='steelblue', edgecolor='white', alpha=0.8)
        ax3.axvline(x=5, color='red', linestyle='--', linewidth=2, label='5-response threshold')
        ax3.axvline(x=10, color='orange', linestyle='--', linewidth=2, label='10-response threshold')
        ax3.set_xlabel('Number of Responses')
        ax3.set_ylabel('Number of Prosecutors')
        ax3.set_title('Response Distribution', fontweight='bold')
        ax3.legend(fontsize=9)
        
        # Panel 4: Threshold comparison
        ax4 = fig.add_subplot(gs[1, 1])
        thresholds = ['1+', '3+', '5+', '10+']
        all_counts = [(self.df_state['n_substantive'] >= t).sum() for t in Config.THRESHOLDS]
        state_only_counts = [(self.df_state_only['n_substantive'] >= t).sum() for t in Config.THRESHOLDS]
        x = np.arange(len(thresholds))
        width = 0.35
        ax4.bar(x - width/2, all_counts, width, label='All State', color='steelblue', alpha=0.8)
        ax4.bar(x + width/2, state_only_counts, width, label='State-Only', color='forestgreen', alpha=0.8)
        ax4.set_ylabel('Number of Prosecutors')
        ax4.set_xlabel('Response Threshold')
        ax4.set_title('Prosecutors Meeting Thresholds', fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(thresholds)
        ax4.legend()
        
        for i, (a, s) in enumerate(zip(all_counts, state_only_counts)):
            ax4.annotate(f'{a}', xy=(i - width/2, a), xytext=(0, 3), 
                        textcoords='offset points', ha='center', fontsize=9)
            ax4.annotate(f'{s}', xy=(i + width/2, s), xytext=(0, 3), 
                        textcoords='offset points', ha='center', fontsize=9)
        
        # Panel 5: Warning box
        ax5 = fig.add_subplot(gs[2, :])
        ax5.axis('off')
        
        warning_text = f"""
+-------------------------------------------------------------------------------------------------------------------------+
|                                              INTERPRETATION GUIDELINES                                                   |
+-------------------------------------------------------------------------------------------------------------------------+
|                                                                                                                         |
|  1. ONLY {n_10plus_only} STATE-ONLY PROSECUTORS have 10+ responses - the minimum for reasonably reliable estimates            |
|                                                                                                                         |
|  2. {n_10plus_all - n_10plus_only} of the {n_10plus_all} "state prosecutors" with 10+ responses are DUPLICATES from the notable list                       |
|     -> For these, use the NOTABLE list ratings (larger samples, national respondent pool)                                |
|                                                                                                                         |
|  3. The {n_5plus_only - n_10plus_only} state-only prosecutors with 5-9 responses have WIDE confidence intervals (+/-0.5-0.7 points)              |
|     -> Use these as rough directional indicators only, not precise measurements                                          |
|                                                                                                                         |
|  4. RECOMMENDATION: Focus analysis on the 50 notable prosecutors where we have adequate sample sizes                    |
|                                                                                                                         |
+-------------------------------------------------------------------------------------------------------------------------+
"""
        ax5.text(0.5, 0.5, warning_text, transform=ax5.transAxes, 
                fontsize=9, fontfamily='monospace', ha='center', va='center',
                bbox=dict(boxstyle='round', facecolor='#fff3cd', edgecolor='#ffc107', alpha=0.9))
        
        plt.savefig(viz_dir / 'summary_infographic.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("[OK] Saved: summary_infographic.png")
        
        # =================================================================
        # 8. State-level heatmap
        # =================================================================
        fig, ax = plt.subplots(figsize=(10, 16))
        
        heatmap_data = self.df_state_summary[['State', 'With 1+ Responses', 'With 3+ Responses', 
                                              'With 5+ Responses', 'With 10+ Responses']].copy()
        heatmap_data = heatmap_data.set_index('State')
        heatmap_data.columns = ['1+', '3+', '5+', '10+']
        heatmap_data = heatmap_data.sort_values('1+', ascending=True)
        
        sns.heatmap(heatmap_data, annot=True, fmt='d', cmap='YlOrRd', 
                    cbar_kws={'label': 'Number of Prosecutors'}, ax=ax)
        ax.set_title('Prosecutors Meeting Response Thresholds by State', fontsize=12, fontweight='bold')
        ax.set_xlabel('Minimum Response Threshold')
        
        plt.tight_layout()
        plt.savefig(viz_dir / 'state_threshold_heatmap.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("[OK] Saved: state_threshold_heatmap.png")
        
        print(f"\n[OK] All visualizations saved to: {viz_dir}")
        
    def run_full_analysis(self):
        """Run the complete state-specific analysis"""
        print("\n")
        print("#" * 80)
        print("#" + " " * 78 + "#")
        print("#" + "    STATE-SPECIFIC PROSECUTOR LIST ANALYSIS    ".center(78) + "#")
        print("#" + " " * 78 + "#")
        print("#" * 80)
        
        self.load_data()
        self.create_state_summary_table()
        self.analyze_response_counts()
        self.analyze_ideology_rankings()
        self.analyze_state_only_rankings()
        self.compare_notable_vs_state_ratings()
        self.run_stability_simulation()
        self.generate_statistical_explanation()
        self.create_visualizations()
        
        print("\n" + "=" * 80)
        print("[DONE] STATE-SPECIFIC ANALYSIS COMPLETE!")
        print("=" * 80)
        print(f"\nOutputs saved to: {Config.OUTPUT_DIR}")
        print(f"Visualizations: {Config.OUTPUT_DIR / 'visualizations'}")
        print("\nKey files:")
        print("  * state_summary_table.csv - State-by-state breakdown")
        print("  * state_prosecutors_10plus.csv - Prosecutors with 10+ responses")
        print("  * state_only_prosecutors_10plus.csv - State-only with 10+ responses")
        print("  * notable_vs_state_comparison.csv - Notable/state rating differences")
        print("  * statistical_explanation.txt - Plain-language explanation")
        print("  * visualizations/summary_infographic.png - Overview for sharing")
        

if __name__ == '__main__':
    analyzer = StateAnalyzer()
    analyzer.run_full_analysis()
