"""
TRANSPARENCY-BASED VISUALIZATION VERSIONS
==========================================

Two new versions based on VERSION 7 (Modified Favorite) that use 
transparency/opacity to represent familiarity rates.

Version 8A: Continuous transparency (100 - familiarity × 2)
Version 8B: Binned transparency with 5 levels

Author: Created for prosecutor research analysis
Date: December 2024
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import numpy as np
import re
from typing import Tuple, Optional


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def clean_jurisdiction(jurisdiction: str) -> str:
    """Clean jurisdiction to show only city name when both city and county are present."""
    match = re.search(r'\(([^)]+)\)', jurisdiction)
    if match:
        city_name = match.group(1)
        state_match = re.search(r',\s*([A-Z]{2})$', jurisdiction)
        if state_match:
            state = state_match.group(1)
            return f"{city_name}, {state}"
    return jurisdiction


def load_and_filter_data(filepath: str, min_rating: float = 2.5) -> pd.DataFrame:
    """Load CSV data and filter for ratings above threshold."""
    df = pd.read_csv(filepath)
    df['jurisdiction_clean'] = df['jurisdiction'].apply(clean_jurisdiction)
    df_filtered = df[df['mean_rating'] >= min_rating].copy()
    df_filtered = df_filtered.sort_values('mean_rating', ascending=False)
    return df_filtered.reset_index(drop=True)


def print_summary_statistics(df: pd.DataFrame) -> None:
    """Print summary statistics for the filtered dataset."""
    print("\n" + "="*60)
    print("SUMMARY STATISTICS")
    print("="*60)
    print(f"Total prosecutors displayed: {len(df)}")
    print(f"\nMean Rating Range: {df['mean_rating'].min():.2f} - {df['mean_rating'].max():.2f}")
    print(f"Average Mean Rating: {df['mean_rating'].mean():.2f}")
    print(f"\nFamiliarity Rate Range: {df['familiarity_rate'].min():.1f}% - {df['familiarity_rate'].max():.1f}%")
    print(f"Average Familiarity Rate: {df['familiarity_rate'].mean():.1f}%")
    print("="*60 + "\n")


# ============================================================================
# TRANSPARENCY CALCULATION FUNCTIONS
# ============================================================================

def get_continuous_alpha(familiarity_rate: float) -> float:
    """
    Calculate alpha (opacity) using continuous formula.
    
    Formula: alpha = familiarity × 2 / 100
    - 50%+ familiarity → alpha = 1.0 (100% opacity, 0% transparency)
    - 35% familiarity → alpha = 0.70 (70% opacity, 30% transparency)
    - 25% familiarity → alpha = 0.50 (50% opacity, 50% transparency)
    - 5% familiarity → alpha = 0.10 (10% opacity, 90% transparency)
    
    Minimum alpha of 0.10 to ensure bars are still visible.
    """
    alpha = (familiarity_rate * 2) / 100
    # Cap at 1.0 for 50%+ familiarity, floor at 0.10 for visibility
    return max(0.10, min(1.0, alpha))


def get_binned_alpha(familiarity_rate: float) -> Tuple[float, str]:
    """
    Calculate alpha (opacity) using 5-bin system.
    
    Returns:
        Tuple of (alpha value, bin label)
    
    Bins:
    - 40%+ familiarity → alpha = 1.0 (0% transparency)
    - 30-39% familiarity → alpha = 0.8 (20% transparency)
    - 20-29% familiarity → alpha = 0.6 (40% transparency)
    - 10-19% familiarity → alpha = 0.4 (60% transparency)
    - 0-9% familiarity → alpha = 0.2 (80% transparency)
    """
    if familiarity_rate >= 40:
        return 1.0, "40%+ (full opacity)"
    elif familiarity_rate >= 30:
        return 0.8, "30-39% (20% transparent)"
    elif familiarity_rate >= 20:
        return 0.6, "20-29% (40% transparent)"
    elif familiarity_rate >= 10:
        return 0.4, "10-19% (60% transparent)"
    else:
        return 0.2, "0-9% (80% transparent)"


# ============================================================================
# VERSION 8A: Continuous Transparency
# ============================================================================

def create_visualization_v8a_continuous_transparency(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (13, 17),
    show_plot: bool = True,
    primary_color: str = '#2563eb'  # Professional blue
) -> plt.Figure:
    """
    Version 8A: Continuous transparency based on familiarity rate.
    
    - Uses one primary color
    - 50%+ familiarity = 100% opacity (0% transparency)
    - Lower familiarity = transparency of 100 - (familiarity × 2)
    - Bars have outlines for visibility of light bars
    
    Args:
        df: DataFrame with prosecutor data
        output_path: Path to save the figure (optional)
        figsize: Figure size tuple
        show_plot: Whether to display the plot
        primary_color: Hex color for all bars (default: professional blue)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Reverse for highest at top
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    
    # Calculate alpha values for each bar
    alphas = [get_continuous_alpha(fr) for fr in familiarity_rates]
    
    # Draw bars one by one with individual alpha values
    for i, (y, rating, alpha) in enumerate(zip(y_positions, mean_ratings, alphas)):
        ax.barh(y, rating, color=primary_color, 
                edgecolor='#1e40af', linewidth=1.0,  # Darker blue outline
                alpha=alpha, height=0.75)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=10, fontweight='bold')
    ax.set_xlabel('Progressive Rating (Higher Score = More Progressive)', 
                  fontsize=13, fontweight='bold')
    
    # X-axis starts at 2 (like VERSION 7)
    ax.set_xlim(2.0, 4.0)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    
    # Add labels
    for i, (rating, fam_rate, jur, alpha) in enumerate(zip(mean_ratings, familiarity_rates, jurisdictions, alphas)):
        # Rating badge
        ax.text(2.05, i, f'{rating:.2f}', 
                va='center', ha='left', fontsize=11, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8, edgecolor='none'))
        
        # Jurisdiction
        ax.text(rating + 0.03, i, f'{jur}', 
                va='center', ha='left', fontsize=9, fontweight='bold', color='#222222')
        
        # Familiarity with opacity info
        opacity_pct = int(alpha * 100)
        ax.text(rating + 0.03, i - 0.25, f'{fam_rate:.0f}% familiar ({opacity_pct}% opacity)', 
                va='center', ha='left', fontsize=8, style='italic', color='#555555')
    
    # Create legend showing transparency scale
    legend_elements = []
    sample_alphas = [1.0, 0.7, 0.5, 0.3, 0.1]
    sample_labels = ['50%+ (full)', '35%', '25%', '15%', '5%']
    
    for alpha, label in zip(sample_alphas, sample_labels):
        # Create a color with the specified alpha for the legend
        rgba = mcolors.to_rgba(primary_color, alpha=alpha)
        patch = mpatches.Patch(facecolor=rgba, edgecolor='#1e40af', 
                               linewidth=1, label=f'{label} familiarity')
        legend_elements.append(patch)
    
    ax.legend(handles=legend_elements, loc='lower right',
              title='Familiarity → Opacity\n(Continuous Scale)',
              fontsize=9, title_fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    ax.set_title('How Progressive Are District Attorneys? And How Well Do People Know Them?\n(Opacity = Familiarity Rate × 2)', 
                 fontsize=14, fontweight='bold', pad=20)
    
    fig.text(0.5, 0.02, 
             'Note: Bar opacity directly represents familiarity (darker = more well-known). Formula: opacity = familiarity% × 2',
             ha='center', fontsize=9, style='italic', color='#666666')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 8A (Continuous Transparency) saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 8B: Binned Transparency (5 levels)
# ============================================================================

def create_visualization_v8b_binned_transparency(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (13, 17),
    show_plot: bool = True,
    primary_color: str = '#2563eb'  # Professional blue
) -> plt.Figure:
    """
    Version 8B: Binned transparency with 5 discrete levels.
    
    Transparency levels:
    - 40%+ familiarity = 0% transparency (alpha 1.0)
    - 30-39% familiarity = 20% transparency (alpha 0.8)
    - 20-29% familiarity = 40% transparency (alpha 0.6)
    - 10-19% familiarity = 60% transparency (alpha 0.4)
    - 0-9% familiarity = 80% transparency (alpha 0.2)
    
    Args:
        df: DataFrame with prosecutor data
        output_path: Path to save the figure (optional)
        figsize: Figure size tuple
        show_plot: Whether to display the plot
        primary_color: Hex color for all bars (default: professional blue)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Reverse for highest at top
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    
    # Calculate alpha values and bin labels for each bar
    alphas_and_labels = [get_binned_alpha(fr) for fr in familiarity_rates]
    alphas = [al[0] for al in alphas_and_labels]
    
    # Draw bars one by one with individual alpha values
    for i, (y, rating, alpha) in enumerate(zip(y_positions, mean_ratings, alphas)):
        ax.barh(y, rating, color=primary_color, 
                edgecolor='#1e40af', linewidth=1.0,  # Darker blue outline
                alpha=alpha, height=0.75)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=10, fontweight='bold')
    ax.set_xlabel('Progressive Rating (Higher Score = More Progressive)', 
                  fontsize=13, fontweight='bold')
    
    # X-axis starts at 2 (like VERSION 7)
    ax.set_xlim(2.0, 4.0)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    
    # Add labels
    for i, (rating, fam_rate, jur, alpha) in enumerate(zip(mean_ratings, familiarity_rates, jurisdictions, alphas)):
        # Rating badge
        ax.text(2.05, i, f'{rating:.2f}', 
                va='center', ha='left', fontsize=11, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8, edgecolor='none'))
        
        # Jurisdiction
        ax.text(rating + 0.03, i, f'{jur}', 
                va='center', ha='left', fontsize=9, fontweight='bold', color='#222222')
        
        # Familiarity
        ax.text(rating + 0.03, i - 0.25, f'{fam_rate:.0f}% familiar', 
                va='center', ha='left', fontsize=8, style='italic', color='#555555')
    
    # Create legend showing the 5 bins
    bin_info = [
        (1.0, '40%+ familiarity', '0% transparent'),
        (0.8, '30-39% familiarity', '20% transparent'),
        (0.6, '20-29% familiarity', '40% transparent'),
        (0.4, '10-19% familiarity', '60% transparent'),
        (0.2, '0-9% familiarity', '80% transparent'),
    ]
    
    legend_elements = []
    for alpha, fam_label, trans_label in bin_info:
        rgba = mcolors.to_rgba(primary_color, alpha=alpha)
        patch = mpatches.Patch(facecolor=rgba, edgecolor='#1e40af', 
                               linewidth=1, label=f'{fam_label}')
        legend_elements.append(patch)
    
    ax.legend(handles=legend_elements, loc='lower right',
              title='Familiarity Bins\n(5 Transparency Levels)',
              fontsize=9, title_fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    ax.set_title('How Progressive Are District Attorneys? And How Well Do People Know Them?', 
                 fontsize=14, fontweight='bold', pad=20)
    
    fig.text(0.5, 0.02, 
             'Note: Progressive scores reflect legal professionals\' perspectives. Familiarity shows the proportion of legal professionals rating each DA.',
             ha='center', fontsize=9, style='italic', color='#666666')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 8B (Binned Transparency) saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function - creates both transparency versions."""
    # Configuration
    INPUT_FILE = 'notables.csv'
    OUTPUT_DIR = './'
    MIN_RATING = 2.5
    
    print("="*70)
    print("TRANSPARENCY-BASED VISUALIZATION VERSIONS")
    print("="*70)
    
    print("\nLoading and processing data...")
    df = load_and_filter_data(INPUT_FILE, MIN_RATING)
    
    print_summary_statistics(df)
    
    # Show familiarity distribution for context
    print("\nFamiliarity Rate Distribution:")
    print(f"  40%+: {len(df[df['familiarity_rate'] >= 40])} prosecutors")
    print(f"  30-39%: {len(df[(df['familiarity_rate'] >= 30) & (df['familiarity_rate'] < 40)])} prosecutors")
    print(f"  20-29%: {len(df[(df['familiarity_rate'] >= 20) & (df['familiarity_rate'] < 30)])} prosecutors")
    print(f"  10-19%: {len(df[(df['familiarity_rate'] >= 10) & (df['familiarity_rate'] < 20)])} prosecutors")
    print(f"  0-9%: {len(df[df['familiarity_rate'] < 10])} prosecutors")
    
    print("\n" + "-" * 70)
    
    # Version 8A: Continuous transparency
    print("\nCreating Version 8A (Continuous Transparency)...")
    create_visualization_v8a_continuous_transparency(
        df, 
        output_path=OUTPUT_DIR + 'prosecutor_viz_v8a_continuous_transparency.png',
        show_plot=False
    )
    
    # Version 8B: Binned transparency
    print("\nCreating Version 8B (Binned Transparency)...")
    create_visualization_v8b_binned_transparency(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v8b_binned_transparency.png',
        show_plot=False
    )
    
    print("\n" + "="*70)
    print("✓ BOTH TRANSPARENCY VERSIONS COMPLETED!")
    print("="*70)
    print("\nGenerated files:")
    print("  • prosecutor_viz_v8a_continuous_transparency.png")
    print("    (Opacity = familiarity × 2, continuous scale)")
    print("  • prosecutor_viz_v8b_binned_transparency.png")
    print("    (5 discrete transparency levels)")
    print("\nBoth saved to:", OUTPUT_DIR)
    print("="*70)


if __name__ == "__main__":
    main()
