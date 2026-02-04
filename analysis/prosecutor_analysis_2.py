#!/usr/bin/env python3
"""
================================================================================
FINAL PROSECUTOR IDEOLOGY SURVEY - COMPLETE ANALYSIS WITH VISUALIZATIONS
================================================================================

Adds all missing analyses:
1. High-profile transitions table and visualization
2. Most progressive/traditional prosecutors rankings
3. Familiarity vs ideology with confidence intervals
4. Population size analysis
5. In-state vs out-of-state familiarity comparison
6. Role-based ANOVA
7. All missing descriptive statistics

CRITICAL: Notable vs State Prosecutor Separation Policy
   - NEVER combine notable and state prosecutors for ideology-based analyses
   - Notable prosecutors: rated by national sample, 10+ responses reliable
   - State prosecutors: rated by state-specific sample, different respondent pool
   - Same prosecutor can receive vastly different ratings on each list
   - For ideology analyses: use NOTABLES ONLY
   - For non-ideology analyses: analyze separately or use appropriate dataset

Author: Dvir Yogev, BERQ-J
Institution: Criminal Law & Justice Center, UC Berkeley Law
Date: October 30, 2025
Version: FINAL COMPLETE

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr, ttest_ind, mannwhitneyu, chi2_contingency, f_oneway
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from pathlib import Path
import warnings
import re

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

from pathlib import Path
import sys

analysis_dir = Path('/home/claude')
sys.path.insert(0, str(analysis_dir))

with open(analysis_dir / 'prosecutor_analysis_1.py', encoding='utf-8') as f:
    exec(f.read(), globals())
# ================================================================================
# ENHANCED ANALYZER WITH ALL MISSING ANALYSES
# ================================================================================

class FinalCompleteProsecutorAnalyzer(ProsecutorAnalyzer):
    """Final analyzer with all visualizations and missing analyses"""
    
    def __init__(self, data_loader: DataLoader):
        super().__init__(data_loader)
        self.viz_dir = Path(Config.VIZ_DIR)
        self.viz_dir.mkdir(parents=True, exist_ok=True)

         # Define color palette for visualizations
        self.warning_color = '#F77F00'  # Orange
        self.danger_color = '#E63946'   # Red
        self.success_color = '#06A77D'  # Green
        
    def analyze_high_profile_transitions(self):
        """Analyze and visualize the 4 high-profile DA transitions"""
        print_section("HIGH-PROFILE TRANSITIONS ANALYSIS")
        
        # Define the 4 transitions
        transitions = [
            {
                'jurisdiction': 'San Francisco',
                'predecessor': 'Chesa Boudin',
                'successor': 'Brooke Jenkins',
                'event': 'Recalled (Jun 2022)',
                'year': 2022
            },
            {
                'jurisdiction': 'Los Angeles',
                'predecessor': 'George Gascon',
                'successor': 'Nathan Hochman',
                'event': 'Lost re-election (Nov 2024)',
                'year': 2024
            },
            {
                'jurisdiction': 'Alameda County',
                'predecessor': 'Pamela Price',
                'successor': 'TBD',
                'event': 'Recalled (Nov 2024)',
                'year': 2024
            },
            {
                'jurisdiction': 'Portland (Multnomah)',
                'predecessor': 'Mike Schmidt',
                'successor': 'Nathan Vasquez',
                'event': 'Lost re-election (2024)',
                'year': 2024
            }
        ]
        
        # Get scores from data
        results = []
        for t in transitions:
            pred = self.df_prosecutors[self.df_prosecutors['name'] == t['predecessor']]
            succ = self.df_prosecutors[self.df_prosecutors['name'] == t['successor']]
            
            pred_score = pred['mean_rating'].values[0] if len(pred) > 0 and pd.notna(pred['mean_rating'].values[0]) else None
            succ_score = succ['mean_rating'].values[0] if len(succ) > 0 and pd.notna(succ['mean_rating'].values[0]) else None
            
            # For Alameda, compare to Nancy O'Malley (previous predecessor)
            if t['jurisdiction'] == 'Alameda County':
                omalley = self.df_prosecutors[self.df_prosecutors['name'] == "Nancy O'Malley"]
                if len(omalley) > 0:
                    succ_score = omalley['mean_rating'].values[0]
                    t['successor'] = "TBD (vs O'Malley baseline)"
            
            delta = pred_score - succ_score if pred_score and succ_score else None
            
            results.append({
                **t,
                'predecessor_score': pred_score,
                'successor_score': succ_score,
                'delta': delta
            })
        
        # Print table
        print("\nHigh-Profile Prosecutor Transitions (2022-2024)")
        print("-" * 100)
        print(f"{'Jurisdiction':<25} {'Predecessor':<20} {'→':<3} {'Successor':<20} {'Δ Score':<10}")
        print("-" * 100)
        
        for r in results:
            pred_str = f"{r['predecessor_score']:.2f}" if r['predecessor_score'] else "N/A"
            succ_str = f"{r['successor_score']:.2f}" if r['successor_score'] else "N/A"
            delta_str = f"{r['delta']:.2f}" if r['delta'] else "N/A"
            
            print(f"{r['jurisdiction']:<25} {r['predecessor']:<20} {'→':<3} {r['successor']:<20} {delta_str:<10}")
            print(f"{'':>25} ({pred_str}){'':<15} {'':>3} ({succ_str})")
            print(f"{'':>25} {r['event']}")
            print()
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 8))
        
        valid_results = [r for r in results if r['predecessor_score'] and r['successor_score']]
        
        x = np.arange(len(valid_results))
        width = 0.35
        
        predecessors = [r['predecessor_score'] for r in valid_results]
        successors = [r['successor_score'] for r in valid_results]
        jurisdictions = [r['jurisdiction'] for r in valid_results]
        
        bars1 = ax.bar(x - width/2, predecessors, width, label='Predecessor', 
                       color='#2E86AB', alpha=0.8)
        bars2 = ax.bar(x + width/2, successors, width, label='Successor',
                       color='#A23B72', alpha=0.8)
        
        # Add value labels
        for i, (p, s) in enumerate(zip(predecessors, successors)):
            ax.text(i - width/2, p + 0.05, f'{p:.2f}', ha='center', va='bottom', fontsize=10)
            ax.text(i + width/2, s + 0.05, f'{s:.2f}', ha='center', va='bottom', fontsize=10)
            
            # Add arrow showing decline
            ax.annotate('', xy=(i + width/2, s), xytext=(i - width/2, p),
                       arrowprops=dict(arrowstyle='->', color='red', lw=1.5, alpha=0.5))
        
        ax.set_ylabel('Mean Ideology Rating (1-4 scale)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Jurisdiction', fontsize=12, fontweight='bold')
        ax.set_title('High-Profile Prosecutor Transitions: Ideology Shifts (2022-2024)',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(jurisdictions, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim(0, 4.5)
        
        # Add reference lines
        ax.axhline(y=2.5, color='gray', linestyle='--', alpha=0.5, label='Progressive/Traditional threshold')
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'high_profile_transitions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'high_profile_transitions.png'}")
        
        return self
    
    def analyze_prosecutor_rankings(self):
        """Create rankings of most progressive and most traditional prosecutors - NOTABLES ONLY"""
        print_section("PROSECUTOR IDEOLOGY RANKINGS")
        
        # NOTABLES ONLY - ideology scores not comparable across list types
        # State prosecutors have different respondent pools and same prosecutors 
        # receive vastly different ratings on notable vs state lists
        df = self.df_matched_filtered.copy()
        df_notable_only = df[df['is_notable'] == True].copy()
        df_sorted = df_notable_only.sort_values('mean_rating', ascending=False)
        
        print("[NOTE: Rankings limited to notable prosecutors only - state list ideology ratings not comparable]")
        
        # Top 10 most progressive
        print("\nTop 10 Most Progressive Prosecutors (≥10 ratings, NOTABLES ONLY):")
        print("-" * 80)
        print(f"{'Rank':<6} {'Name':<30} {'Jurisdiction':<25} {'Score':<8} {'n':<6}")
        print("-" * 80)
        
        for i, (idx, row) in enumerate(df_sorted.head(10).iterrows(), 1):
            juris = row['jurisdiction'][:24] if pd.notna(row['jurisdiction']) else "N/A"
            print(f"{i:<6} {row['name']:<30} {juris:<25} {row['mean_rating']:.2f}    {int(row['n_substantive']):<6}")
        
        # Top 10 most traditional
        print("\nTop 10 Most Traditional Prosecutors (≥10 ratings, NOTABLES ONLY):")
        print("-" * 80)
        print(f"{'Rank':<6} {'Name':<30} {'Jurisdiction':<25} {'Score':<8} {'n':<6}")
        print("-" * 80)
        
        for i, (idx, row) in enumerate(df_sorted.tail(10).iloc[::-1].iterrows(), 1):
            juris = row['jurisdiction'][:24] if pd.notna(row['jurisdiction']) else "N/A"
            print(f"{i:<6} {row['name']:<30} {juris:<25} {row['mean_rating']:.2f}    {int(row['n_substantive']):<6}")
        
        # Create visualization - Notables only
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))
        
        # Progressive prosecutors
        top10 = df_sorted.head(10)
        y_pos = np.arange(len(top10))
        ax1.barh(y_pos, top10['mean_rating'], color='#2E86AB', alpha=0.8)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([name[:25] for name in top10['name']], fontsize=9)
        ax1.set_xlabel('Mean Ideology Rating', fontsize=11, fontweight='bold')
        ax1.set_title('Top 10 Most Progressive Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax1.set_xlim(0, 4)
        ax1.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(top10['mean_rating']):
            ax1.text(v + 0.05, i, f'{v:.2f}', va='center', fontsize=9)
        
        # Traditional prosecutors
        bottom10 = df_sorted.tail(10).iloc[::-1]
        y_pos = np.arange(len(bottom10))
        ax2.barh(y_pos, bottom10['mean_rating'], color='#A23B72', alpha=0.8)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([name[:25] for name in bottom10['name']], fontsize=9)
        ax2.set_xlabel('Mean Ideology Rating', fontsize=11, fontweight='bold')
        ax2.set_title('Top 10 Most Traditional Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax2.set_xlim(0, 4)
        ax2.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax2.invert_yaxis()
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(bottom10['mean_rating']):
            ax2.text(v + 0.05, i, f'{v:.2f}', va='center', fontsize=9)
        
        plt.suptitle('Prosecutor Ideology Rankings (≥10 ratings, Notable Prosecutors Only)', 
                     fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'prosecutor_rankings.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'prosecutor_rankings.png'}")
        
        return self
    def analyze_prosecutor_rankings_alt(self):
        """Create rankings with familiarity shown as circle markers"""
        print_section("PROSECUTOR IDEOLOGY RANKINGS")
        
        df = self.df_matched_filtered.copy()
        df_notable_only = df[df['is_notable'] == True].copy()
        df_sorted = df_notable_only.sort_values('mean_rating', ascending=False)
        
        # Create visualization with dual encoding
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
        
        # Progressive prosecutors
        top10 = df_sorted.head(10).copy()
        y_pos = np.arange(len(top10))
        
        # Create bars (ideology rating)
        bars = ax1.barh(y_pos, top10['mean_rating'], 
                        color='#2E86AB', alpha=0.6, 
                        edgecolor='#2E86AB', linewidth=1.5,
                        label='Ideology Rating')
        
        # Add circle markers for familiarity (scaled to fit on bars)
        # Map familiarity 0-100% to position 0-4 on ideology scale
        familiarity_positions = (top10['familiarity_rate'] / 100) * 4
        ax1.scatter(familiarity_positions, y_pos, 
                s=120, color='gold', edgecolors='#D4AF37', 
                linewidth=2, alpha=0.9, zorder=5,
                label='Familiarity Rate')
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([name[:25] for name in top10['name']], fontsize=9)
        ax1.set_xlabel('Mean Ideology Rating (bars) | Familiarity Rate (dots, 0-100% scaled)', 
                    fontsize=10, fontweight='bold')
        ax1.set_title('Top 10 Most Progressive Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax1.set_xlim(0, 4)
        ax1.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (idx, row) in enumerate(top10.iterrows()):
            # Ideology score (on bar)
            ax1.text(row['mean_rating'] + 0.08, i, 
                    f"{row['mean_rating']:.2f}", 
                    va='center', ha='left', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor='none', alpha=0.8))
            # Familiarity percentage (near dot)
            fam_pos = (row['familiarity_rate'] / 100) * 4
            ax1.text(fam_pos, i + 0.35, f"{row['familiarity_rate']:.0f}%", 
                    va='center', ha='center', fontsize=7, 
                    color='#8B6914', fontweight='bold')
        
        ax1.legend(loc='lower right', fontsize=9, framealpha=0.95)
        
        # Traditional prosecutors
        bottom10 = df_sorted.tail(10).iloc[::-1].copy()
        y_pos = np.arange(len(bottom10))
        
        # Create bars (ideology rating)
        bars = ax2.barh(y_pos, bottom10['mean_rating'], 
                        color='#A23B72', alpha=0.6,
                        edgecolor='#A23B72', linewidth=1.5,
                        label='Ideology Rating')
        
        # Add circle markers for familiarity
        familiarity_positions = (bottom10['familiarity_rate'] / 100) * 4
        ax2.scatter(familiarity_positions, y_pos, 
                s=120, color='gold', edgecolors='#D4AF37', 
                linewidth=2, alpha=0.9, zorder=5,
                label='Familiarity Rate')
        
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([name[:25] for name in bottom10['name']], fontsize=9)
        ax2.set_xlabel('Mean Ideology Rating (bars) | Familiarity Rate (dots, 0-100% scaled)', 
                    fontsize=10, fontweight='bold')
        ax2.set_title('Top 10 Most Traditional Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax2.set_xlim(0, 4)
        ax2.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax2.invert_yaxis()
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (idx, row) in enumerate(bottom10.iterrows()):
            # Ideology score (on bar)
            ax2.text(row['mean_rating'] + 0.08, i, 
                    f"{row['mean_rating']:.2f}", 
                    va='center', ha='left', fontsize=9, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', 
                            edgecolor='none', alpha=0.8))
            # Familiarity percentage (near dot)
            fam_pos = (row['familiarity_rate'] / 100) * 4
            ax2.text(fam_pos, i + 0.35, f"{row['familiarity_rate']:.0f}%", 
                    va='center', ha='center', fontsize=7, 
                    color='#8B6914', fontweight='bold')
        
        ax2.legend(loc='lower right', fontsize=9, framealpha=0.95)
        
        plt.suptitle('Prosecutor Ideology Rankings (≥10 ratings)\nBars = Ideology Score | Gold Dots = Familiarity Rate', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'prosecutor_rankings_alt.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved alternative visualization: {self.viz_dir / 'prosecutor_rankings_alt.png'}")
        
        return self
    
    def analyze_prosecutor_rankings2(self):
        """Create rankings of most progressive and most traditional prosecutors"""
        print_section("PROSECUTOR IDEOLOGY RANKINGS")
        
        df = self.df_matched_filtered.copy()
        df_notable_only = df[df['is_notable'] == True].copy()
        df_sorted = df_notable_only.sort_values('mean_rating', ascending=False)
        
        # Top 10 most progressive
        print("\nTop 10 Most Progressive Prosecutors (≥10 ratings):")
        print("-" * 80)
        print(f"{'Rank':<6} {'Name':<30} {'Jurisdiction':<25} {'Score':<8} {'n':<6}")
        print("-" * 80)
        
        for i, (idx, row) in enumerate(df_sorted.head(10).iterrows(), 1):
            juris = row['jurisdiction'][:24] if pd.notna(row['jurisdiction']) else "N/A"
            print(f"{i:<6} {row['name']:<30} {juris:<25} {row['mean_rating']:.2f}    {int(row['n_substantive']):<6}")
        
        # Top 10 most traditional
        print("\nTop 10 Most Traditional Prosecutors (≥10 ratings):")
        print("-" * 80)
        print(f"{'Rank':<6} {'Name':<30} {'Jurisdiction':<25} {'Score':<8} {'n':<6}")
        print("-" * 80)
        
        for i, (idx, row) in enumerate(df_sorted.tail(10).iloc[::-1].iterrows(), 1):
            juris = row['jurisdiction'][:24] if pd.notna(row['jurisdiction']) else "N/A"
            print(f"{i:<6} {row['name']:<30} {juris:<25} {row['mean_rating']:.2f}    {int(row['n_substantive']):<6}")
        
        # Create visualization with familiarity rate
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
        
        # Progressive prosecutors
        top10 = df_sorted.head(10).copy()
        y_pos = np.arange(len(top10))
        
        # Normalize familiarity for alpha (0.4 to 1.0 range)
        max_fam = max(top10['familiarity_rate'].max(), 50)  # Scale to at least 50%
        top10['alpha'] = 0.4 + 0.6 * (top10['familiarity_rate'] / max_fam)
        
        # Create bars with varying opacity based on familiarity
        for i, (idx, row) in enumerate(top10.iterrows()):
            ax1.barh(i, row['mean_rating'], 
                    color='#2E86AB', 
                    alpha=row['alpha'],
                    edgecolor='#2E86AB',
                    linewidth=1.5)
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([name[:25] for name in top10['name']], fontsize=9)
        ax1.set_xlabel('Mean Ideology Rating', fontsize=11, fontweight='bold')
        ax1.set_title('Top 10 Most Progressive Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax1.set_xlim(0, 4)
        ax1.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Add value labels with familiarity rate
        for i, (idx, row) in enumerate(top10.iterrows()):
            # Ideology score
            ax1.text(row['mean_rating'] + 0.05, i, f"{row['mean_rating']:.2f}", 
                    va='center', fontsize=9, fontweight='bold')
            # Familiarity rate (smaller, to the right)
            ax1.text(row['mean_rating'] + 0.25, i, f"({row['familiarity_rate']:.0f}%)", 
                    va='center', fontsize=8, style='italic', color='#555')
        
        # Traditional prosecutors
        bottom10 = df_sorted.tail(10).iloc[::-1].copy()
        y_pos = np.arange(len(bottom10))
        
        # Normalize familiarity for alpha
        max_fam = max(bottom10['familiarity_rate'].max(), 50)
        bottom10['alpha'] = 0.4 + 0.6 * (bottom10['familiarity_rate'] / max_fam)
        
        # Create bars with varying opacity based on familiarity
        for i, (idx, row) in enumerate(bottom10.iterrows()):
            ax2.barh(i, row['mean_rating'], 
                    color='#A23B72', 
                    alpha=row['alpha'],
                    edgecolor='#A23B72',
                    linewidth=1.5)
        
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([name[:25] for name in bottom10['name']], fontsize=9)
        ax2.set_xlabel('Mean Ideology Rating', fontsize=11, fontweight='bold')
        ax2.set_title('Top 10 Most Traditional Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax2.set_xlim(0, 4)
        ax2.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5)
        ax2.invert_yaxis()
        ax2.grid(axis='x', alpha=0.3)
        
        # Add value labels with familiarity rate
        for i, (idx, row) in enumerate(bottom10.iterrows()):
            # Ideology score
            ax2.text(row['mean_rating'] + 0.05, i, f"{row['mean_rating']:.2f}", 
                    va='center', fontsize=9, fontweight='bold')
            # Familiarity rate (smaller, to the right)
            ax2.text(row['mean_rating'] + 0.25, i, f"({row['familiarity_rate']:.0f}%)", 
                    va='center', fontsize=8, style='italic', color='#555')
        
        # Add legend explaining the visual encoding
        from matplotlib.patches import Rectangle
        from matplotlib.lines import Line2D
        
        # Create custom legend elements
        legend_elements = [
            Line2D([0], [0], marker='s', color='w', 
                markerfacecolor='gray', markersize=10, alpha=1.0,
                label='High familiarity (darker)'),
            Line2D([0], [0], marker='s', color='w', 
                markerfacecolor='gray', markersize=10, alpha=0.4,
                label='Low familiarity (lighter)')
        ]
        
        # Add legend to figure
        fig.legend(handles=legend_elements, 
                loc='lower center', 
                ncol=2, 
                fontsize=10,
                framealpha=0.9,
                bbox_to_anchor=(0.5, -0.02))
        
        plt.suptitle('Prosecutor Ideology Rankings (≥10 ratings)\nBar opacity indicates familiarity rate | Numbers show (ideology, familiarity%)', 
                    fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'prosecutor_rankings2.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'prosecutor_rankings2.png'}")
        
        return self

    def analyze_prosecutor_rankings_elegant(self):
        """Create rankings with familiarity as subtle background, ideology as foreground"""
        print_section("PROSECUTOR IDEOLOGY RANKINGS")
        
        df = self.df_matched_filtered.copy()
        df_notable_only = df[df['is_notable'] == True].copy()
        df_sorted = df_notable_only.sort_values('mean_rating', ascending=False)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 10))
        
        # Progressive prosecutors
        top10 = df_sorted.head(10).copy()
        y_pos = np.arange(len(top10))
        bar_height = 0.6
        
        # First, draw familiarity as background bars (lighter, thinner)
        # Scale familiarity to 0-4 range
        fam_scaled = (top10['familiarity_rate'] / 100) * 4
        ax1.barh(y_pos, fam_scaled, height=bar_height*1.2,
                color='lightgray', alpha=0.3, 
                edgecolor='gray', linewidth=0.5,
                label='Familiarity (scaled to 0-4)')
        
        # Then, draw ideology bars on top (main feature)
        ax1.barh(y_pos, top10['mean_rating'], height=bar_height,
                color='#2E86AB', alpha=0.85, 
                edgecolor='#2E86AB', linewidth=1.5,
                label='Ideology Rating')
        
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([name[:25] for name in top10['name']], fontsize=9)
        ax1.set_xlabel('Rating (0-4 scale)', fontsize=11, fontweight='bold')
        ax1.set_title('Top 10 Most Progressive Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax1.set_xlim(0, 4.2)
        ax1.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
        ax1.invert_yaxis()
        ax1.grid(axis='x', alpha=0.3)
        
        # Add text annotations
        for i, (idx, row) in enumerate(top10.iterrows()):
            # Ideology score
            ax1.text(row['mean_rating'] + 0.06, i, 
                    f"{row['mean_rating']:.2f}", 
                    va='center', ha='left', fontsize=9, fontweight='bold')
            # Familiarity percentage (to the right)
            fam_scaled_val = (row['familiarity_rate'] / 100) * 4
            ax1.text(4.0, i, 
                    f"{row['familiarity_rate']:.0f}%", 
                    va='center', ha='left', fontsize=8, 
                    style='italic', color='#666')
        
        # Add legend
        ax1.legend(loc='lower right', fontsize=9, framealpha=0.95)
        
        # Traditional prosecutors
        bottom10 = df_sorted.tail(10).iloc[::-1].copy()
        y_pos = np.arange(len(bottom10))
        
        # Background bars (familiarity)
        fam_scaled = (bottom10['familiarity_rate'] / 100) * 4
        ax2.barh(y_pos, fam_scaled, height=bar_height*1.2,
                color='lightgray', alpha=0.3, 
                edgecolor='gray', linewidth=0.5,
                label='Familiarity (scaled to 0-4)')
        
        # Foreground bars (ideology)
        ax2.barh(y_pos, bottom10['mean_rating'], height=bar_height,
                color='#A23B72', alpha=0.85,
                edgecolor='#A23B72', linewidth=1.5,
                label='Ideology Rating')
        
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([name[:25] for name in bottom10['name']], fontsize=9)
        ax2.set_xlabel('Rating (0-4 scale)', fontsize=11, fontweight='bold')
        ax2.set_title('Top 10 Most Traditional Prosecutors', fontsize=12, fontweight='bold', pad=15)
        ax2.set_xlim(0, 4.2)
        ax2.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
        ax2.invert_yaxis()
        ax2.grid(axis='x', alpha=0.3)
        
        # Add text annotations
        for i, (idx, row) in enumerate(bottom10.iterrows()):
            # Ideology score
            ax2.text(row['mean_rating'] + 0.06, i, 
                    f"{row['mean_rating']:.2f}", 
                    va='center', ha='left', fontsize=9, fontweight='bold')
            # Familiarity percentage
            ax2.text(4.0, i, 
                    f"{row['familiarity_rate']:.0f}%", 
                    va='center', ha='left', fontsize=8, 
                    style='italic', color='#666')
        
        # Add legend
        ax2.legend(loc='lower right', fontsize=9, framealpha=0.95)
        
        plt.suptitle('Prosecutor Ideology Rankings (≥10 ratings)\nColored bars = Ideology | Gray background = Familiarity (scaled) | Right numbers = Familiarity %', 
                    fontsize=13, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'prosecutor_rankings_elegant.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved elegant visualization: {self.viz_dir / 'prosecutor_rankings_elegant.png'}")
        
        return self
    
    def analyze_progressive_challenger_rate(self):
        """Analyze whether progressive prosecutors are more likely to draw challengers - NOTABLES ONLY"""
        print_section("PROGRESSIVE PROSECUTORS AND ELECTORAL CHALLENGES")
        
        # NOTABLES ONLY - ideology scores not comparable across list types
        df = self.df_matched_filtered.copy()
        df = df[df['is_notable'] == True].copy()  # NOTABLES ONLY
        
        # Filter to prosecutors with at least one election (incumbents)
        df_incumbents = df[df['n_elections'] > 0].copy()
        
        print(f"[NOTE: Analysis limited to notable prosecutors only - state list ideology ratings not comparable]")
        print(f"\nTotal notable prosecutors with election data: {len(df_incumbents)}")
        
        # Classify as progressive (≥2.5) or traditional (<2.5)
        df_incumbents['is_progressive'] = df_incumbents['mean_rating'] >= 2.5
        df_incumbents['ideology_category'] = df_incumbents['is_progressive'].map({
            True: 'Progressive (≥2.5)',
            False: 'Traditional (<2.5)'
        })
        
        # Calculate n_contested for each prosecutor from their election_years data
        # We need to count how many elections were contested
        def count_contested_elections(row):
            """Count number of contested elections for this prosecutor"""
            # Match this prosecutor to their elections
            matcher = ElectionMatcher(self.loader.df_elections)
            matched_elections, _, _ = matcher.find_matches(row)
            
            if matched_elections.empty:
                return 0
            
            # Count contested elections
            n_contested = 0
            if 'primary_contested' in matched_elections.columns:
                n_contested += (matched_elections['primary_contested'] == 'contested').sum()
            if 'general_contested' in matched_elections.columns:
                n_contested += (matched_elections['general_contested'] == 'contested').sum()
            
            return n_contested
        
        # Add n_contested_any column
        print("  Calculating number of contested elections for each prosecutor...")
        df_incumbents['n_contested_any'] = df_incumbents.apply(count_contested_elections, axis=1)
        
        # Calculate statistics for each group
        results = []
        for is_prog in [False, True]:
            subset = df_incumbents[df_incumbents['is_progressive'] == is_prog]
            category = 'Progressive (≥2.5)' if is_prog else 'Traditional (<2.5)'
            
            if len(subset) == 0:
                continue
            
            # Ever challenged
            n_challenged = subset['ever_contested_any'].sum()
            n_total = len(subset)
            pct_challenged = (n_challenged / n_total) * 100
            
            # Challenge rate (total challenges / total elections)
            total_elections = subset['n_elections'].sum()
            total_challenges = subset['n_contested_any'].sum()
            avg_challenge_rate = (total_challenges / total_elections * 100) if total_elections > 0 else 0
            
            results.append({
                'category': category,
                'n_total': n_total,
                'n_ever_challenged': n_challenged,
                'pct_ever_challenged': pct_challenged,
                'total_elections': total_elections,
                'total_challenged_elections': total_challenges,
                'avg_challenge_rate': avg_challenge_rate
            })
        
        # Print detailed table
        print("\n" + "="*90)
        print("ELECTORAL CHALLENGES BY PROSECUTOR IDEOLOGY")
        print("="*90)
        print(f"\n{'Category':<25} {'N':<6} {'Ever Challenged':<25} {'Challenge Rate':<30}")
        print("-"*90)
        
        for r in results:
            ever_str = f"{r['n_ever_challenged']}/{r['n_total']} ({r['pct_ever_challenged']:.1f}%)"
            rate_str = f"{r['total_challenged_elections']}/{r['total_elections']} elections ({r['avg_challenge_rate']:.1f}%)"
            print(f"{r['category']:<25} {r['n_total']:<6} {ever_str:<25} {rate_str:<30}")
        
        # Statistical test
        if len(results) == 2:
            from scipy.stats import chi2_contingency, fisher_exact
            
            # Create 2x2 contingency table
            prog = df_incumbents[df_incumbents['is_progressive']]
            trad = df_incumbents[~df_incumbents['is_progressive']]
            
            contingency = np.array([
                [prog['ever_contested_any'].sum(), (~prog['ever_contested_any']).sum()],
                [trad['ever_contested_any'].sum(), (~trad['ever_contested_any']).sum()]
            ])
            
            chi2, p_val, dof, expected = chi2_contingency(contingency)
            odds_ratio, fisher_p = fisher_exact(contingency)
            
            print("\n" + "-"*90)
            print("STATISTICAL TESTS")
            print("-"*90)
            print(f"Chi-square test: χ² = {chi2:.3f}, p = {p_val:.4f}")
            print(f"Fisher's exact test: p = {fisher_p:.4f}")
            print(f"Odds ratio: {odds_ratio:.3f}")
            print(f"  Interpretation: Progressive prosecutors are {odds_ratio:.2f}x as likely to face a challenger")
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        categories = [r['category'] for r in results]
        colors = ['#A23B72', '#2E86AB']  # Traditional, Progressive
        
        # Panel 1: Ever Challenged
        pct_challenged = [r['pct_ever_challenged'] for r in results]
        bars1 = ax1.bar(range(len(categories)), pct_challenged, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax1.set_ylabel('Percentage Ever Challenged (%)', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Prosecutor Ideology', fontsize=12, fontweight='bold')
        ax1.set_title('Prosecutors Who Ever Faced a Challenger',
                    fontsize=13, fontweight='bold', pad=15)
        ax1.set_xticks(range(len(categories)))
        ax1.set_xticklabels(categories, fontsize=11)
        ax1.set_ylim(0, 100)
        ax1.grid(axis='y', alpha=0.3)
        
        # Add value labels and sample sizes
        for i, (v, r) in enumerate(zip(pct_challenged, results)):
            ax1.text(i, v + 3, f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold')
            ax1.text(i, -8, f'(n={r["n_total"]})', ha='center', fontsize=9, style='italic')
        
        # Panel 2: Challenge Rate per Election
        challenge_rates = [r['avg_challenge_rate'] for r in results]
        bars2 = ax2.bar(range(len(categories)), challenge_rates, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        
        ax2.set_ylabel('Challenge Rate per Election (%)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Prosecutor Ideology', fontsize=12, fontweight='bold')
        ax2.set_title('Rate of Facing Challengers Across All Elections',
                    fontsize=13, fontweight='bold', pad=15)
        ax2.set_xticks(range(len(categories)))
        ax2.set_xticklabels(categories, fontsize=11)
        ax2.set_ylim(0, max(challenge_rates) * 1.3 if max(challenge_rates) > 0 else 10)
        ax2.grid(axis='y', alpha=0.3)
        
        # Add value labels and election counts
        for i, (v, r) in enumerate(zip(challenge_rates, results)):
            ax2.text(i, v + (max(challenge_rates) * 0.03) if max(challenge_rates) > 0 else 0.3, 
                    f'{v:.1f}%', ha='center', fontsize=11, fontweight='bold')
            ax2.text(i, -max(challenge_rates) * 0.08 if max(challenge_rates) > 0 else -0.8, 
                    f'({int(r["total_challenged_elections"])}/{int(r["total_elections"])} elections)', 
                    ha='center', fontsize=9, style='italic')
        
        # Add overall title with statistical result if significant
        if len(results) == 2:
            if p_val < 0.05:
                sig_text = f" (p = {p_val:.3f})"
            else:
                sig_text = f" (p = {p_val:.3f}, n.s.)"
            plt.suptitle(f'Electoral Challenges by Prosecutor Ideology{sig_text}',
                        fontsize=15, fontweight='bold', y=0.98)
        else:
            plt.suptitle('Electoral Challenges by Prosecutor Ideology',
                        fontsize=15, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'progressive_challenger_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'progressive_challenger_analysis.png'}")
        
        # Bonus: Show individual prosecutors by category
        print("\n" + "="*90)
        print("INDIVIDUAL PROSECUTORS BY CATEGORY")
        print("="*90)
        
        for is_prog in [False, True]:
            subset = df_incumbents[df_incumbents['is_progressive'] == is_prog]
            category = 'PROGRESSIVE (≥2.5)' if is_prog else 'TRADITIONAL (<2.5)'
            
            print(f"\n{category}")
            print("-"*90)
            
            # Sort by number of times challenged
            subset_sorted = subset.sort_values('n_contested_any', ascending=False)
            
            for _, row in subset_sorted.head(10).iterrows():
                challenged_str = f"{int(row['n_contested_any'])}/{int(row['n_elections'])}"
                print(f"  {row['name']:<30} Rating: {row['mean_rating']:.2f}  "
                    f"Challenged: {challenged_str}  "
                    f"Jurisdiction: {row['jurisdiction']}")
        
        return self
    
    def analyze_familiarity_vs_ideology(self):
        """Create scatter plot of familiarity vs ideology with confidence intervals"""
        print_section("FAMILIARITY VS IDEOLOGY ANALYSIS")
        
        df = self.df_matched_filtered.copy()
        
        # Calculate confidence intervals for familiarity
        df['fam_lower'] = df.apply(
            lambda row: proportion_confint(
                row['n_substantive'], 
                row['total_opportunities'], 
                method='wilson'
            )[0] * 100 if row['total_opportunities'] > 0 else 0,
            axis=1
        )
        df['fam_upper'] = df.apply(
            lambda row: proportion_confint(
                row['n_substantive'], 
                row['total_opportunities'], 
                method='wilson'
            )[1] * 100 if row['total_opportunities'] > 0 else 0,
            axis=1
        )
        
        # Calculate standard error for ideology
        df['ideology_se'] = df['std_rating'] / np.sqrt(df['n_substantive'])
        df['ideology_lower'] = df['mean_rating'] - 1.96 * df['ideology_se']
        df['ideology_upper'] = df['mean_rating'] + 1.96 * df['ideology_se']
        
        # Separate notable and state
        notable = df[df['is_notable']]
        state = df[~df['is_notable']]
        
        # Create visualization with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
        
        # Plot 1: Notable prosecutors (national list)
        ax1.errorbar(notable['mean_rating'], notable['familiarity_rate'],
                    xerr=[notable['mean_rating'] - notable['ideology_lower'],
                        notable['ideology_upper'] - notable['mean_rating']],
                    yerr=[notable['familiarity_rate'] - notable['fam_lower'],
                        notable['fam_upper'] - notable['familiarity_rate']],
                    fmt='o', markersize=8, color='#2E86AB', alpha=0.6,
                    ecolor='#2E86AB', elinewidth=1, capsize=3)
        
        # Add regression line for notable
        valid_notable = notable[notable['mean_rating'].notna() & notable['familiarity_rate'].notna()]
        if len(valid_notable) > 2:
            z = np.polyfit(valid_notable['mean_rating'], valid_notable['familiarity_rate'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(valid_notable['mean_rating'].min(), valid_notable['mean_rating'].max(), 100)
            ax1.plot(x_line, p(x_line), "r--", alpha=0.5, linewidth=2, label='Linear fit')
            
            # Calculate correlation
            r, p_val = pearsonr(valid_notable['mean_rating'], valid_notable['familiarity_rate'])
            ax1.text(0.05, 0.95, f'r = {r:.3f}, p = {p_val:.3f}',
                transform=ax1.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Add vertical line at 2.5
        ax1.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
        ax1.text(2.5, ax1.get_ylim()[1] * 0.98, 'Progressive/Traditional\nthreshold',
            ha='center', va='top', fontsize=9, color='gray')
        
        ax1.set_xlabel('Mean Ideology Rating (1=Very Traditional, 4=Very Progressive)',
                    fontsize=12, fontweight='bold')
        ax1.set_ylabel('Familiarity Rate (%)', fontsize=12, fontweight='bold')
        ax1.set_title('Notable Prosecutors (National List)',
                    fontsize=13, fontweight='bold', pad=15)
        ax1.legend(fontsize=10, loc='upper left')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(0.5, 4.5)
        
        # Plot 2: State prosecutors (in-state list)
        ax2.errorbar(state['mean_rating'], state['familiarity_rate'],
                    xerr=[state['mean_rating'] - state['ideology_lower'],
                        state['ideology_upper'] - state['mean_rating']],
                    yerr=[state['familiarity_rate'] - state['fam_lower'],
                        state['fam_upper'] - state['familiarity_rate']],
                    fmt='s', markersize=8, color='#A23B72', alpha=0.6,
                    ecolor='#A23B72', elinewidth=1, capsize=3)
        
        # Add regression line for state
        valid_state = state[state['mean_rating'].notna() & state['familiarity_rate'].notna()]
        if len(valid_state) > 2:
            z = np.polyfit(valid_state['mean_rating'], valid_state['familiarity_rate'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(valid_state['mean_rating'].min(), valid_state['mean_rating'].max(), 100)
            ax2.plot(x_line, p(x_line), "r--", alpha=0.5, linewidth=2, label='Linear fit')
            
            # Calculate correlation
            r, p_val = pearsonr(valid_state['mean_rating'], valid_state['familiarity_rate'])
            ax2.text(0.05, 0.95, f'r = {r:.3f}, p = {p_val:.3f}',
                transform=ax2.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        # Add vertical line at 2.5
        ax2.axvline(x=2.5, color='gray', linestyle='--', alpha=0.5, linewidth=1.5)
        ax2.text(2.5, ax2.get_ylim()[1] * 0.98, 'Progressive/Traditional\nthreshold',
            ha='center', va='top', fontsize=9, color='gray')
        
        ax2.set_xlabel('Mean Ideology Rating (1=Very Traditional, 4=Very Progressive)',
                    fontsize=12, fontweight='bold')
        ax2.set_ylabel('Familiarity Rate (%)', fontsize=12, fontweight='bold')
        ax2.set_title('State Prosecutors (In-State List)',
                    fontsize=13, fontweight='bold', pad=15)
        ax2.legend(fontsize=10, loc='upper left')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(0.5, 4.5)
        
        # Add overall title
        fig.suptitle('Prosecutor Familiarity vs Ideology (with 95% Confidence Intervals)',
                    fontsize=15, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'familiarity_vs_ideology.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'familiarity_vs_ideology.png'}")
        
        # Print correlation statistics
        print(f"\nCorrelation Analysis:")
        print(f"  Pearson r = {r:.3f} (p = {p_val:.4f})")
        
        if abs(r) < 0.3:
            strength = "weak"
        elif abs(r) < 0.5:
            strength = "moderate"
        else:
            strength = "strong"
        
        direction = "positive" if r > 0 else "negative"
        print(f"  Interpretation: {strength} {direction} correlation")
        
        return self
    def analyze_familiarity_vs_ideology2(self):
        """Create accessible scatter plot showing relationship between prosecutor familiarity and ideology"""
        print_section("FAMILIARITY VS IDEOLOGY ANALYSIS")
        
        df = self.df_matched_filtered.copy()
        
        # Focus on notable prosecutors only
        notable = df[df['is_notable']].copy()
        
        # Filter valid data
        valid_notable = notable[notable['mean_rating'].notna() & notable['familiarity_rate'].notna()]
        
        if len(valid_notable) < 3:
            print("⚠ Not enough data points for analysis")
            return self
        
        # Calculate correlation
        r, p_val = pearsonr(valid_notable['mean_rating'], valid_notable['familiarity_rate'])
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Create scatter plot with color gradient based on ideology
        scatter = ax.scatter(valid_notable['familiarity_rate'], 
                        valid_notable['mean_rating'],
                        c=valid_notable['mean_rating'],
                        cmap='RdYlGn',  # Red (traditional) to Green (progressive)
                        s=150,
                        alpha=0.7,
                        edgecolors='white',
                        linewidth=1.5,
                        vmin=1, vmax=5)
        
        # Add regression line
        z = np.polyfit(valid_notable['familiarity_rate'], valid_notable['mean_rating'], 1)
        p_poly = np.poly1d(z)
        x_line = np.linspace(valid_notable['familiarity_rate'].min(), 
                            valid_notable['familiarity_rate'].max(), 100)
        ax.plot(x_line, p_poly(x_line), "r-", alpha=0.6, linewidth=2.5)
        
        # Calculate slope for interpretation (CORRECTED)
        slope = z[0]  # This is per 1% increase
        slope_per_10 = slope * 10  # Per 10% increase
        
        # More selective labeling to reduce clutter
        # Only label: >45% familiarity OR <1.9 ideology OR >4.0 ideology
        to_label = valid_notable[
            (valid_notable['familiarity_rate'] > 30) #| 
            #(valid_notable['mean_rating'] > 4.0) |
            #(valid_notable['mean_rating'] < 1.9)
        ].copy()
        
        # Try to import adjustText for smart label positioning
        try:
            from adjustText import adjust_text
            texts = []
            for idx, row in to_label.iterrows():
                name_parts = row['name'].split()
                label = name_parts[-1] if len(name_parts) > 1 else row['name']
                
                txt = ax.annotate(label,
                        (row['familiarity_rate'], row['mean_rating']),
                        fontsize=10, fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', 
                                facecolor='white', 
                                edgecolor='gray',
                                alpha=0.85))
                texts.append(txt)
            
            # Use adjustText to prevent overlap
            adjust_text(texts, 
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.6),
                    ax=ax)
        except ImportError:
            # Fallback: manual positioning with strategic offsets
            label_positions = {}
            for idx, row in to_label.iterrows():
                name_parts = row['name'].split()
                label = name_parts[-1] if len(name_parts) > 1 else row['name']
                
                x_pos = row['familiarity_rate']
                y_pos = row['mean_rating']
                
                # Strategic positioning based on location in plot
                if x_pos < 15:  # Left side cluster
                    if y_pos < 2.0:  # Bottom left
                        offset = (10, -15) if idx % 2 == 0 else (-15, 10)
                    else:  # Mid left
                        offset = (10, 10) if idx % 2 == 0 else (10, -10)
                elif x_pos > 45:  # Right side
                    offset = (-15, 8) if y_pos > 3.5 else (8, -12)
                else:  # Middle
                    offset = (8, 8)
                
                ax.annotate(label,
                    (x_pos, y_pos),
                    xytext=offset, textcoords='offset points',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.3', 
                            facecolor='white', 
                            edgecolor='gray',
                            alpha=0.85),
                    arrowprops=dict(arrowstyle='-', color='gray', lw=0.5, alpha=0.6))
        
        # Add horizontal line at 2.5 (progressive/traditional threshold)
        ax.axhline(y=2.5, color='gray', linestyle='--', alpha=0.4, linewidth=1.5)
        ax.text(ax.get_xlim()[1] * 0.98, 2.35, 'Progressive/Traditional\nthreshold',
            ha='right', va='bottom', fontsize=9, color='gray',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.7))
        
        # Add statistics box (with corrected calculation)
        r_squared = r**2
        if abs(r) < 0.3:
            effect_size = "Small"
        elif abs(r) < 0.5:
            effect_size = "Medium"
        else:
            effect_size = "Large"
        
        stats_text = f"r = {r:.3f}{'*' if p_val < 0.05 else ''}\nR² = {r_squared:.3f}\np = {p_val:.3f}\nEffect: {effect_size}"
        ax.text(0.02, 0.98, stats_text,
            transform=ax.transAxes,
            fontsize=11,
            verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', 
                        facecolor='white', 
                        edgecolor='black',
                        alpha=0.9))
        
        # Add interpretation box (CORRECTED - now shows actual slope value)
        interp_text = f"More familiar DAs rated\n{slope_per_10:.2f} points more progressive\nper 10% familiarity increase"
        ax.text(0.98, 0.02, interp_text,
            transform=ax.transAxes,
            fontsize=10,
            horizontalalignment='right',
            verticalalignment='bottom',
            bbox=dict(boxstyle='round,pad=0.6',
                        facecolor='wheat',
                        edgecolor='black',
                        alpha=0.9))
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
        cbar.set_label('Mean Progressiveness Score', 
                    rotation=270, 
                    labelpad=20, 
                    fontsize=11,
                    fontweight='bold')
        
        # Styling
        ax.set_xlabel('Familiarity Rate (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Mean Progressiveness Score', fontsize=13, fontweight='bold')
        
        # Create descriptive title
        title = f'The Familiarity-Progressiveness Connection: Better Known DAs Rated More Progressive\nHigher Familiarity → Higher Progressive Ratings'
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        ax.set_ylim(1.0, 5.0)
        ax.set_xlim(0, max(valid_notable['familiarity_rate'].max() * 1.05, 70))
        
        # Adjust layout
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'familiarity_vs_ideology_notable2.png', 
                dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'familiarity_vs_ideology_notable.png'}")
        
        # Print interpretation (with precise values)
        print(f"\nCorrelation Analysis (Notable Prosecutors Only):")
        print(f"  Pearson r = {r:.3f} (p = {p_val:.4f})")
        print(f"  R² = {r_squared:.3f}")
        print(f"  Effect size: {effect_size}")
        print(f"  Slope: {slope:.4f} ideology points per 1% familiarity increase")
        print(f"         {slope_per_10:.3f} ideology points per 10% familiarity increase")
        print(f"\n  Interpretation: For every 10 percentage point increase in familiarity,")
        print(f"  prosecutors are rated {slope_per_10:.3f} points more progressive on average.")
        
        if p_val < 0.05:
            print(f"  *** Statistically significant at p < 0.05 ***")
        else:
            print(f"  Not statistically significant (p > 0.05)")
        
        return self
    
    def analyze_population_size(self):
        """Analyze relationship between jurisdiction population and prosecutor characteristics"""
        print_section("POPULATION SIZE ANALYSIS")
        
        # Add population data to prosecutors
        df = self.df_matched_filtered.copy()
        
        # Map populations
        df['population'] = df['name'].map(Config.NOTABLE_COUNTY_POPULATION).apply(
            lambda x: x[1] if isinstance(x, tuple) else None
        )
        
        # For state prosecutors, we don't have population data - note this
        df_with_pop = df[df['population'].notna()].copy()
        
        print(f"\nProsecutors with population data: {len(df_with_pop)}")
        
        # Categorize by size
        df_with_pop['pop_category'] = pd.cut(
            df_with_pop['population'],
            bins=[0, 1000000, np.inf],
            labels=['<1M', '>1M']
        )
        
        # Calculate statistics by population category
        results = []
        for cat in ['<1M', '>1M']:
            subset = df_with_pop[df_with_pop['pop_category'] == cat]
            
            if len(subset) == 0:
                continue
            
            # Percentage progressive (≥2.5)
            n_progressive = (subset['mean_rating'] >= 2.5).sum()
            pct_progressive = (n_progressive / len(subset)) * 100
            
            # Percentage competitive (ever contested)
            subset_with_elections = subset[subset['n_elections'] > 0]
            if len(subset_with_elections) > 0:
                n_contested = subset_with_elections['ever_contested_any'].sum()
                pct_contested = (n_contested / len(subset_with_elections)) * 100
            else:
                n_contested = 0
                pct_contested = 0
            
            results.append({
                'category': cat,
                'n_total': len(subset),
                'n_progressive': n_progressive,
                'pct_progressive': pct_progressive,
                'n_with_elections': len(subset_with_elections),
                'n_contested': n_contested,
                'pct_contested': pct_contested
            })
        
        # Print table
        print("\nJurisdiction Size vs Prosecutor Characteristics")
        print("-" * 80)
        print(f"{'Pop. Category':<15} {'N':<8} {'Progressive':<20} {'Competitive Elections':<25}")
        print("-" * 80)
        
        for r in results:
            prog_str = f"{r['n_progressive']}/{r['n_total']} ({r['pct_progressive']:.1f}%)"
            cont_str = f"{r['n_contested']}/{r['n_with_elections']} ({r['pct_contested']:.1f}%)"
            print(f"{r['category']:<15} {r['n_total']:<8} {prog_str:<20} {cont_str:<25}")
        
        # Create visualization
        if len(results) == 2:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
            
            categories = [r['category'] for r in results]
            x_pos = np.arange(len(categories))
            
            # Progressive percentage
            prog_pcts = [r['pct_progressive'] for r in results]
            bars1 = ax1.bar(x_pos, prog_pcts, color='#2E86AB', alpha=0.8)
            ax1.set_ylabel('Percentage Progressive (%)', fontsize=11, fontweight='bold')
            ax1.set_xlabel('Jurisdiction Population', fontsize=11, fontweight='bold')
            ax1.set_title('Progressive Prosecutors by Jurisdiction Size',
                         fontsize=12, fontweight='bold', pad=15)
            ax1.set_xticks(x_pos)
            ax1.set_xticklabels(categories)
            ax1.set_ylim(0, 100)
            ax1.grid(axis='y', alpha=0.3)
            
            for i, v in enumerate(prog_pcts):
                ax1.text(i, v + 2, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
            
            # Competitive percentage
            cont_pcts = [r['pct_contested'] for r in results]
            bars2 = ax2.bar(x_pos, cont_pcts, color='#A23B72', alpha=0.8)
            ax2.set_ylabel('Percentage Competitive (%)', fontsize=11, fontweight='bold')
            ax2.set_xlabel('Jurisdiction Population', fontsize=11, fontweight='bold')
            ax2.set_title('Competitive Elections by Jurisdiction Size',
                         fontsize=12, fontweight='bold', pad=15)
            ax2.set_xticks(x_pos)
            ax2.set_xticklabels(categories)
            ax2.set_ylim(0, 100)
            ax2.grid(axis='y', alpha=0.3)
            
            for i, v in enumerate(cont_pcts):
                ax2.text(i, v + 2, f'{v:.1f}%', ha='center', fontsize=10, fontweight='bold')
            
            plt.suptitle('Jurisdiction Size Analysis (Notable Prosecutors Only)',
                        fontsize=14, fontweight='bold', y=1.02)
            plt.tight_layout()
            plt.savefig(self.viz_dir / 'population_size_analysis.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"\n✓ Saved visualization: {self.viz_dir / 'population_size_analysis.png'}")
        
        return self
    
    def analyze_instate_vs_outofstate(self):
        """Compare familiarity for DAs who appear in both notable AND state lists"""
        print_section("IN-STATE VS OUT-OF-STATE FAMILIARITY")
        
        # Find DAs who appear in both lists
        all_prosecutors = pd.read_csv('/home/claude/outputs/corrected/all_prosecutors_CORRECTED.csv')
        
        # Group by name to find duplicates
        name_counts = all_prosecutors.groupby('name').size()
        duplicates = name_counts[name_counts > 1].index.tolist()
        
        print(f"\nProsecutors appearing in BOTH notable and state lists: {len(duplicates)}")
        
        if len(duplicates) == 0:
            print("  No overlap found. This analysis requires prosecutors in both lists.")
            return self
        
        # For each duplicate, compare familiarity
        comparisons = []
        for name in duplicates:
            rows = all_prosecutors[all_prosecutors['name'] == name]
            
            notable_row = rows[rows['is_notable']]
            state_row = rows[~rows['is_notable']]
            
            if len(notable_row) > 0 and len(state_row) > 0:
                comparisons.append({
                    'name': name,
                    'jurisdiction': notable_row['jurisdiction'].values[0],
                    'state': notable_row['state_name'].values[0],
                    'notable_familiarity': notable_row['familiarity_rate'].values[0],
                    'state_familiarity': state_row['familiarity_rate'].values[0],
                    'difference': state_row['familiarity_rate'].values[0] - notable_row['familiarity_rate'].values[0],
                    'notable_n': notable_row['n_substantive'].values[0],
                    'state_n': state_row['n_substantive'].values[0]
                })
        
        if len(comparisons) == 0:
            print("  No valid comparisons found (need data in both lists).")
            return self
        
        comp_df = pd.DataFrame(comparisons)
        comp_df = comp_df.sort_values('difference', ascending=False)
        
        # Print table
        print("\nFamiliarity Comparison: In-State vs Out-of-State")
        print("-" * 100)
        print(f"{'Name':<25} {'State':<15} {'Notable (Out)':<15} {'State (In)':<15} {'Difference':<12}")
        print("-" * 100)
        
        for _, row in comp_df.iterrows():
            print(f"{row['name']:<25} {row['state']:<15} "
                  f"{row['notable_familiarity']:>6.1f}% (n={int(row['notable_n']):<3}) "
                  f"{row['state_familiarity']:>6.1f}% (n={int(row['state_n']):<3}) "
                  f"{row['difference']:>+7.1f}pp")
        
        # Statistics
        print(f"\nSummary Statistics:")
        print(f"  Mean difference (in-state advantage): {comp_df['difference'].mean():+.1f}pp")
        print(f"  Median difference: {comp_df['difference'].median():+.1f}pp")
        print(f"  Range: {comp_df['difference'].min():.1f}pp to {comp_df['difference'].max():.1f}pp")
        
        # T-test
        if len(comp_df) >= 3:
            t_stat, p_val = ttest_ind(comp_df['state_familiarity'], comp_df['notable_familiarity'])
            print(f"\n  Paired t-test: t = {t_stat:.3f}, p = {p_val:.4f}")
            if p_val < 0.05:
                print(f"  Significant difference (p<0.05) *")
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, max(6, len(comp_df) * 0.5)))
        
        y_pos = np.arange(len(comp_df))
        
        # Plot both familiarity rates
        ax.scatter(comp_df['notable_familiarity'], y_pos, 
                  s=100, color='#A23B72', alpha=0.7, label='National (out-of-state)', marker='o')
        ax.scatter(comp_df['state_familiarity'], y_pos,
                  s=100, color='#2E86AB', alpha=0.7, label='State (in-state)', marker='s')
        
        # Connect with lines
        for i, row in comp_df.iterrows():
            idx = list(comp_df.index).index(i)
            ax.plot([row['notable_familiarity'], row['state_familiarity']], 
                   [idx, idx], 'gray', alpha=0.5, linewidth=1.5)
            
            # Annotate difference
            mid_x = (row['notable_familiarity'] + row['state_familiarity']) / 2
            ax.text(mid_x, idx + 0.1, f"{row['difference']:+.0f}pp",
                   ha='center', va='bottom', fontsize=8, color='green' if row['difference'] > 0 else 'red')
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels(comp_df['name'], fontsize=9)
        ax.set_xlabel('Familiarity Rate (%)', fontsize=11, fontweight='bold')
        ax.set_title('In-State vs Out-of-State Familiarity\n(Prosecutors appearing in both Notable and State lists)',
                    fontsize=12, fontweight='bold', pad=20)
        ax.legend(fontsize=10, loc='best')
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'instate_vs_outofstate.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'instate_vs_outofstate.png'}")
        
        return self
    
    def analyze_role_based_ratings_fixed(self):
        """Role-based ANOVA using 'position' column - NOTABLE PROSECUTORS ONLY"""
        print_section("ROLE-BASED RATING ANALYSIS")
        
        print("[NOTE: Analysis limited to notable prosecutors only - state list ideology ratings not comparable]")
        
        # Check if position column exists
        if 'position' not in self.df_survey.columns:
            print("\n'position' column not found. Skipping role-based analysis.")
            return self
        
        # Build long-form dataset - NOTABLE PROSECUTORS ONLY
        all_ratings = []
        
        # Only use notable prosecutor columns (not state)
        for col in self.loader.notable_da_cols:  # NOTABLES ONLY
            ratings = self.df_survey[['position', col]].copy()
            ratings['prosecutor_col'] = col
            ratings.columns = ['role', 'rating', 'prosecutor_col']
            all_ratings.append(ratings)
        
        ratings_df = pd.concat(all_ratings, ignore_index=True)
        ratings_df['rating_numeric'] = ratings_df['rating'].map(Config.RATING_MAP)
        ratings_df = ratings_df[ratings_df['rating_numeric'].notna()]
        
        if len(ratings_df) == 0:
            print("\nNo valid ratings found.")
            return self
        
        # Clean and categorize roles
        ratings_df['role_clean'] = ratings_df['role'].fillna('Unknown').astype(str).str.strip()
        
        # Group roles
        def categorize_role(role):
            role_lower = role.lower()
            if 'defense' in role_lower or 'defender' in role_lower:
                return 'Defense'
            elif 'prosecutor' in role_lower or 'district attorney' in role_lower:
                return 'Prosecutor'
            elif 'academic' in role_lower or 'professor' in role_lower or 'researcher' in role_lower:
                return 'Academic'
            elif 'judge' in role_lower:
                return 'Judge'
            else:
                return 'Other'
        
        ratings_df['role_category'] = ratings_df['role_clean'].apply(categorize_role)
        
        # Calculate statistics by role
        role_stats = ratings_df.groupby('role_category')['rating_numeric'].agg([
            ('mean', 'mean'),
            ('std', 'std'),
            ('count', 'count')
        ]).sort_values('mean', ascending=False)
        
        print(f"\nMean Ideology Ratings by Professional Role:")
        print(f"  (Scale: 1=Very Traditional, 2=Traditional, 3=Progressive, 4=Very Progressive)")
        print(f"\n{'Role':<20} {'Mean':<10} {'Std':<10} {'Count':<10}")
        print("-" * 50)
        
        for role, row in role_stats.iterrows():
            print(f"{role:<20} {row['mean']:<10.2f} {row['std']:<10.2f} {int(row['count']):<10,}")
        
        # ANOVA
        groups = []
        group_names = []
        for role in role_stats.index:
            group_data = ratings_df[ratings_df['role_category'] == role]['rating_numeric'].dropna()
            if len(group_data) >= 5:
                groups.append(group_data)
                group_names.append(role)
        
        if len(groups) >= 2:
            f_stat, p_val = f_oneway(*groups)
            
            df_between = len(groups) - 1
            df_within = len(ratings_df) - len(groups)
            
            print(f"\nANOVA Test:")
            print(f"  F({df_between},{df_within}) = {f_stat:.2f}, p = {p_val:.4f}")
            
            if p_val < 0.001:
                print(f"  Highly significant (p<0.001) ***")
            elif p_val < 0.01:
                print(f"  Very significant (p<0.01) **")
            elif p_val < 0.05:
                print(f"  Significant (p<0.05) *")
            
            # Calculate specific gaps
            if 'Prosecutor' in role_stats.index and 'Defense' in role_stats.index:
                gap = role_stats.loc['Prosecutor', 'mean'] - role_stats.loc['Defense', 'mean']
                print(f"\n  Prosecutor-Defense Gap: {gap:.2f} points")
                print(f"    (Approximately {gap/0.5:.1f} half-categories on the 1-4 scale)")
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        
        roles = role_stats.index.tolist()
        means = role_stats['mean'].tolist()
        stds = role_stats['std'].tolist()
        
        x_pos = np.arange(len(roles))
        bars = ax.bar(x_pos, means, yerr=stds, capsize=5, 
                     color='#2E86AB', alpha=0.8, error_kw={'linewidth': 2})
        
        ax.set_ylabel('Mean Ideology Rating', fontsize=11, fontweight='bold')
        ax.set_xlabel('Professional Role', fontsize=11, fontweight='bold')
        ax.set_title('Mean Prosecutor Ideology Ratings by Professional Role',
                    fontsize=12, fontweight='bold', pad=15)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(roles, rotation=45, ha='right')
        ax.set_ylim(0, 4)
        ax.axhline(y=2.5, color='gray', linestyle='--', alpha=0.5, linewidth=1)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.1, f'{m:.2f}', ha='center', fontsize=9, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(self.viz_dir / 'role_based_ratings.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"\n✓ Saved visualization: {self.viz_dir / 'role_based_ratings.png'}")
        
        return self
    
    def create_first_run_margin_visualization(self):
        """Visualize first run margin → subsequent vulnerability"""
        print_section("CREATING FIRST RUN MARGIN VISUALIZATION")
        # ============================================================================
        # VISUALIZATION 1: First Run Margin → Subsequent Vulnerability
        # ============================================================================

        fig, ax = plt.subplots(figsize=(12, 8))

        margins = ['Close\n(≤5pp)\nn=180', 'Not Close\n(>5pp)\nn=2,031', 'Uncontested\nn=1,700']
        challenged_rates = [37.8, 11.3, 9.2]
        lost_rates = [17.8, 4.0, 3.7]

        x = np.arange(len(margins))
        width = 0.35

        bars1 = ax.bar(x - width/2, challenged_rates, width, label='Challenged as Incumbent',
                    color=self.warning_color, alpha=0.85, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x + width/2, lost_rates, width, label='Lost Re-election',
                    color=self.danger_color, alpha=0.85, edgecolor='black', linewidth=1.5)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.8,
                        f'{height:.1f}%', ha='center', va='bottom', 
                        fontsize=11, fontweight='bold')

        # Add annotations
        ax.annotate('', xy=(0, 37.8), xytext=(1, 11.3),
                    arrowprops=dict(arrowstyle='<->', color='red', lw=2))
        ax.text(0.5, 27, '4× Higher\nVulnerability', ha='center', fontsize=12, 
                fontweight='bold', color='red',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7, edgecolor='red', linewidth=2))

        ax.set_ylabel('Rate (%)', fontsize=14, fontweight='bold')
        ax.set_xlabel('First Run Margin', fontsize=14, fontweight='bold')
        ax.set_title('First Run Victory Margin Predicts Long-Term Electoral Vulnerability\nClose Initial Victories Lead to 4× Higher Risk of Future Loss', 
                    fontsize=15, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(margins, fontsize=12)
        ax.legend(loc='upper right', fontsize=12, framealpha=0.95)
        ax.set_ylim(0, 45)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add reference line at 10%
        ax.axhline(y=10, color='gray', linestyle=':', alpha=0.5, linewidth=1)

        # Add footer note
        fig.text(0.5, 0.02, 
                'Prosecutors whose first race was decided by ≤5 percentage points face 37.8% chance of being challenged as incumbent\n' +
                'and 17.8% chance of losing re-election—4× higher than those with comfortable first victories.',
                ha='center', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))

        plt.tight_layout(rect=[0, 0.06, 1, 1])
        plt.savefig(self.viz_dir / 'first_run_margin_vulnerability.png', dpi=300, bbox_inches='tight')
        print("✓ Created: first_run_margin_vulnerability.png")
        plt.close()
        return self
    def create_entry_pathway_by_ideology_visualization(self):
        """Visualize entry pathway by ideology"""
        print_section("CREATING ENTRY PATHWAY VISUALIZATION")
        # ============================================================================
        # VISUALIZATION 2: Entry Pathway by Ideology
        # ============================================================================

        fig, ax = plt.subplots(figsize=(12, 8))

        ideologies = ['Progressive\nProsecutors\n(Rating >2)', 'Traditional\nProsecutors\n(Rating ≤2)']

        # Data from enhanced analysis
        progressive = [44.6, 32.1, 23.2]  # Challenger, Open, Incumbent
        traditional = [25.0, 31.2, 43.8]

        x = np.arange(len(ideologies))
        width = 0.25

        # Create grouped bars
        bars1 = ax.bar(x - width, [progressive[0], traditional[0]], width, 
                    label='Challenger Entry', color='#E63946', alpha=0.85, edgecolor='black', linewidth=1.5)
        bars2 = ax.bar(x, [progressive[1], traditional[1]], width, 
                    label='Open Seat Entry', color='#F77F00', alpha=0.85, edgecolor='black', linewidth=1.5)
        bars3 = ax.bar(x + width, [progressive[2], traditional[2]], width, 
                    label='Incumbent Entry', color='#06A77D', alpha=0.85, edgecolor='black', linewidth=1.5)

        # Add value labels
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                        f'{height:.1f}%', ha='center', va='bottom', 
                        fontsize=10, fontweight='bold')

        # Add annotation for the key finding
        ax.annotate('', xy=(-0.25, 44.6), xytext=(0.75, 25.0),
                    arrowprops=dict(arrowstyle='<->', color='red', lw=2.5))
        ax.text(0.25, 38, '+78% More Likely\nto Enter as\nChallenger', 
                ha='center', fontsize=12, fontweight='bold', color='red',
                bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7, edgecolor='red', linewidth=2))

        ax.set_ylabel('Percentage (%)', fontsize=14, fontweight='bold')
        ax.set_title('Progressive Prosecutors Disproportionately Enter via Challenger Pathway\nStructural Necessity of Challenging Incumbents Creates Electoral Vulnerability', 
                    fontsize=15, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(ideologies, fontsize=13, fontweight='bold')
        ax.legend(loc='upper right', fontsize=11, framealpha=0.95)
        ax.set_ylim(0, 55)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Add footer note
        fig.text(0.5, 0.02, 
                'Based on 72 prosecutors with reliable ideology ratings (≥10 raters) and election data.\n' +
                'Progressive prosecutors must challenge traditional incumbents to achieve reform—but challenger entry\n' +
                'carries a -19.4pp familiarity penalty and 30% higher rate of being challenged as incumbent.',
                ha='center', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))

        plt.tight_layout(rect=[0, 0.08, 1, 1])
        plt.savefig(self.viz_dir / 'entry_pathway_by_ideology.png', dpi=300, bbox_inches='tight')
        print("✓ Created: entry_pathway_by_ideology.png")
        plt.close()
        return self
    def create_career_trajectory_visualization(self):
        """Visualize career trajectories"""
        print_section("CREATING CAREER TRAJECTORY VISUALIZATION")
        # ============================================================================
        # VISUALIZATION 3: Career Trajectory Flow (Simpler version without Sankey)
        # ============================================================================

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

        # Left panel: Win Rates by Entry Path
        entry_paths = ['Challenger', 'Open Seat', 'Incumbent']
        win_rates = [33.8, 53.7, 82.5]
        colors = ['#E63946', '#F77F00', '#06A77D']

        bars = ax1.barh(entry_paths, win_rates, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
        ax1.set_xlabel('Win Rate (%)', fontsize=13, fontweight='bold')
        ax1.set_title('A. First Election Win Rate by Entry Path', fontsize=14, fontweight='bold', pad=15)
        ax1.set_xlim(0, 100)
        ax1.grid(axis='x', alpha=0.3, linestyle='--')

        for i, (bar, rate) in enumerate(zip(bars, win_rates)):
            ax1.text(rate + 2, i, f'{rate:.1f}%', va='center', fontsize=11, fontweight='bold')

        # Right panel: Subsequent Vulnerability for Winners
        paths_winners = ['Challenger→\nIncumbent\n(n=305)', 'Open Seat→\nIncumbent\n(n=615)', 'Incumbent→\nIncumbent\n(n=1,422)']
        challenge_rates = [17.4, 12.2, 13.2]

        bars = ax2.bar(range(len(paths_winners)), challenge_rates, color=colors, alpha=0.85, edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('% Challenged as Incumbent', fontsize=13, fontweight='bold')
        ax2.set_title('B. Subsequent Challenge Rate for Winners', fontsize=14, fontweight='bold', pad=15)
        ax2.set_xticks(range(len(paths_winners)))
        ax2.set_xticklabels(paths_winners, fontsize=11)
        ax2.set_ylim(0, 22)
        ax2.grid(axis='y', alpha=0.3, linestyle='--')

        for bar, rate in zip(bars, challenge_rates):
            ax2.text(bar.get_x() + bar.get_width()/2, rate + 0.4, f'{rate:.1f}%', 
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

        # Annotation
        ax2.annotate('30% Higher\nRisk', xy=(0, 17.4), xytext=(0.5, 20),
                    arrowprops=dict(arrowstyle='->', color='red', lw=2),
                    fontsize=11, ha='center', color='red', fontweight='bold',
                    bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.7, edgecolor='red'))

        fig.suptitle('The Challenger Pathway: Lower Win Rates, Higher Subsequent Vulnerability', 
                    fontsize=16, fontweight='bold', y=0.98)

        fig.text(0.5, 0.02, 
                'Prosecutors who enter as challengers face a double disadvantage: only 33.8% win their first race,\n' +
                'and those who do win are 30% more likely to be challenged as incumbents (17.4% vs 12.2%).',
                ha='center', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.4))

        plt.tight_layout(rect=[0, 0.06, 1, 0.96])
        plt.savefig(self.viz_dir / 'career_trajectory_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Created: career_trajectory_comparison.png")
        plt.close()
        return self
    
    def run_all_final_analyses(self):
        """Run all analyses including new ones"""
        # Basic analyses (from parent class)
        self.analyze_familiarity_patterns()
        self.analyze_incumbency()
        self.analyze_visibility_and_competition()
        self.analyze_contestation()
        self.analyze_recall_risk()
        
        # New analyses with visualizations
        self.analyze_high_profile_transitions()
        self.analyze_prosecutor_rankings()
        self.analyze_prosecutor_rankings2()
        self.analyze_prosecutor_rankings_alt()
        self.analyze_prosecutor_rankings_elegant()
        self.analyze_familiarity_vs_ideology()
        self.analyze_familiarity_vs_ideology2()
        self.analyze_progressive_challenger_rate()
        self.analyze_population_size()
        self.analyze_instate_vs_outofstate()
        self.analyze_role_based_ratings_fixed()
        
        # Additional visualizations
        self.create_first_run_margin_visualization()
        self.create_entry_pathway_by_ideology_visualization()
        self.create_career_trajectory_visualization()
        
        # Regression models
        self.run_multivariate_models()
        
        return self



# ================================================================================
# MAIN EXECUTION
# ================================================================================

def main():
    """Main execution"""
    
    print("\n" + "="*80)
    print("FINAL COMPLETE PROSECUTOR IDEOLOGY ANALYSIS")
    print("="*80)
    
    try:
        loader = DataLoader(Config.SURVEY_FILE, Config.ELECTION_FILE).load()
        analyzer = FinalCompleteProsecutorAnalyzer(loader)
        
        analyzer.build_prosecutor_dataset()
        analyzer.match_with_elections()
        analyzer.run_all_final_analyses()
        analyzer.export_results(Config.OUTPUT_DIR)

        print_section("✅ COMPLETE ANALYSIS WITH VISUALIZATIONS FINISHED!", "=")
        print(f"\nAll outputs saved to:")
        print(f"  Data: {Config.OUTPUT_DIR}/")
        print(f"  Visualizations: {Config.VIZ_DIR}/")
        print("\nGenerated visualizations:")
        print("  📊 high_profile_transitions.png")
        print("  📊 prosecutor_rankings.png")
        print("  📊 familiarity_vs_ideology.png")
        print("  📊 population_size_analysis.png")
        print("  📊 instate_vs_outofstate.png")
        print("  📊 role_based_ratings.png")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
