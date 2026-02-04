"""
ULTIMATE MASTER VISUALIZATION SCRIPT - ALL 8 VERSIONS
======================================================

Complete visualization suite for prosecutor notables dataset.
Includes original version + 6 variations + 1 modified favorite.

Author: Created for prosecutor research analysis
Date: November 2024
Version: 8.0 (Complete Collection)
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import re
from typing import Tuple, Optional


# ============================================================================
# UTILITY FUNCTIONS (Shared across all versions)
# ============================================================================

def clean_jurisdiction(jurisdiction: str) -> str:
    """
    Clean jurisdiction to show only city name when both city and county are present.
    
    Args:
        jurisdiction: Original jurisdiction string
        
    Returns:
        Cleaned jurisdiction string
        
    Examples:
        "Cook County (Chicago), IL" -> "Chicago, IL"
        "Philadelphia, PA" -> "Philadelphia, PA"
        "Alameda County, CA" -> "Alameda County, CA"
    """
    # Check if there's a city in parentheses
    match = re.search(r'\(([^)]+)\)', jurisdiction)
    if match:
        city_name = match.group(1)
        # Extract state
        state_match = re.search(r',\s*([A-Z]{2})$', jurisdiction)
        if state_match:
            state = state_match.group(1)
            return f"{city_name}, {state}"
    
    return jurisdiction


def load_and_filter_data(
    filepath: str, 
    min_rating: float = 2.5
) -> pd.DataFrame:
    """
    Load CSV data and filter for ratings above threshold.
    
    Args:
        filepath: Path to the CSV file
        min_rating: Minimum mean_rating threshold (default: 2.5)
        
    Returns:
        Filtered DataFrame sorted by mean_rating (descending)
    """
    df = pd.read_csv(filepath)
    
    # Clean jurisdiction labels
    df['jurisdiction_clean'] = df['jurisdiction'].apply(clean_jurisdiction)
    
    # Filter for mean_rating >= min_rating
    df_filtered = df[df['mean_rating'] >= min_rating].copy()
    
    # Sort by mean_rating (highest to lowest)
    df_filtered = df_filtered.sort_values('mean_rating', ascending=False)
    
    return df_filtered.reset_index(drop=True)


def calculate_familiarity_quantiles(
    familiarity_rates: pd.Series, 
    n_quantiles: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate quantile bins for familiarity rates.
    
    Args:
        familiarity_rates: Series of familiarity rate values
        n_quantiles: Number of quantiles to use (default: 4 for quartiles)
        
    Returns:
        Tuple of (quantile_bins, quantile_labels)
    """
    quantiles = np.linspace(0, 1, n_quantiles + 1)
    bins = familiarity_rates.quantile(quantiles).values
    
    # Ensure unique bins
    bins = np.unique(bins)
    
    return bins, quantiles


def get_color_for_quantile(
    value: float, 
    bins: np.ndarray, 
    colormap: str = 'RdYlGn'
) -> str:
    """
    Get color based on value's quantile position.
    
    Args:
        value: The familiarity rate value
        bins: Quantile bin edges
        colormap: Matplotlib colormap name (default: 'RdYlGn' for red-yellow-green)
        
    Returns:
        Hex color string
    """
    # Find which bin the value falls into
    bin_idx = np.digitize(value, bins) - 1
    bin_idx = max(0, min(bin_idx, len(bins) - 2))
    
    # Get color from colormap
    cmap = plt.colormaps.get_cmap(colormap)
    # Normalize to [0, 1] range
    normalized_position = bin_idx / (len(bins) - 2)
    
    rgba = cmap(normalized_position)
    # Convert to hex
    return '#{:02x}{:02x}{:02x}'.format(
        int(rgba[0] * 255), 
        int(rgba[1] * 255), 
        int(rgba[2] * 255)
    )


def get_simple_color(fam_rate: float) -> str:
    """Get simplified 3-color scheme for fact sheets."""
    if fam_rate >= 20:
        return '#2ecc71'  # Green - well known
    elif fam_rate >= 10:
        return '#f39c12'  # Orange - moderately known
    else:
        return '#e74c3c'  # Red - little known


def print_summary_statistics(df: pd.DataFrame) -> None:
    """
    Print summary statistics for the filtered dataset.
    
    Args:
        df: DataFrame with prosecutor data
    """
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
# VERSION 0: ORIGINAL (First version created)
# ============================================================================

def create_visualization_v0_original(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 16),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 0: Original version (lowest rating at top, numbers outside bars).
    Kept for historical reference.
    """
    bins, _ = calculate_familiarity_quantiles(df['familiarity_rate'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Original order (NOT reversed - lowest at top)
    names = df['name'].values
    mean_ratings = df['mean_rating'].values
    familiarity_rates = df['familiarity_rate'].values
    jurisdictions = df['jurisdiction'].values
    
    y_positions = np.arange(len(names))
    colors = [get_color_for_quantile(fr, bins) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.5, alpha=0.8)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}\n({jur})" for name, jur in zip(names, jurisdictions)],
                       fontsize=9)
    ax.set_xlabel('Mean Rating', fontsize=12, fontweight='bold')
    ax.set_title('Prosecutors by Mean Rating (≥2.5)\nColored by Familiarity Rate',
                 fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Numbers OUTSIDE bars (original style)
    for i, (bar, rating, fam_rate) in enumerate(zip(bars, mean_ratings, familiarity_rates)):
        ax.text(rating + 0.02, i, f'{rating:.2f}\n({fam_rate:.1f}%)',
                va='center', fontsize=8, fontweight='bold')
    
    # Legend inside plot (original)
    quantile_labels = [
        f'Q1: {bins[0]:.1f}% - {bins[1]:.1f}%',
        f'Q2: {bins[1]:.1f}% - {bins[2]:.1f}%',
        f'Q3: {bins[2]:.1f}% - {bins[3]:.1f}%',
        f'Q4: {bins[3]:.1f}% - {bins[-1]:.1f}%'
    ] if len(bins) >= 5 else [
        f'Low: {bins[0]:.1f}% - {bins[len(bins)//2]:.1f}%',
        f'High: {bins[len(bins)//2]:.1f}% - {bins[-1]:.1f}%'
    ]
    
    cmap = plt.colormaps.get_cmap('RdYlGn')
    legend_colors = [cmap(i / (len(quantile_labels) - 1)) 
                     for i in range(len(quantile_labels))]
    
    legend_patches = [mpatches.Patch(color=color, label=label)
                      for color, label in zip(legend_colors, quantile_labels)]
    
    ax.legend(handles=legend_patches, loc='lower right',
              title='Familiarity Rate Quartiles\n(Green=High, Red=Low)',
              fontsize=9, title_fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 0 (Original) saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 1: Split Layout (Presentations)
# ============================================================================

def create_visualization_v1(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 16),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 1: Highest at top, numbers inside bars, names on left, legend outside.
    Best for presentations.
    """
    bins, _ = calculate_familiarity_quantiles(df['familiarity_rate'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Reverse order for highest at top
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_color_for_quantile(fr, bins) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.5, alpha=0.85, height=0.8)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=9, fontweight='bold')
    ax.set_xlabel('Mean Rating', fontsize=12, fontweight='bold')
    ax.set_title('Prosecutors Ranked by Mean Rating (≥2.5)\nColor-Coded by Familiarity Rate',
                 fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(mean_ratings) * 1.02)
    
    # Add values inside bars
    for i, (bar, rating, fam_rate, jur) in enumerate(zip(bars, mean_ratings, familiarity_rates, jurisdictions)):
        ax.text(0.05, i, f'{rating:.2f}', 
                va='center', ha='left', fontsize=9, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.6, edgecolor='none'))
        
        ax.text(rating + 0.02, i, f'{jur} ({fam_rate:.1f}%)', 
                va='center', ha='left', fontsize=8, style='italic', color='black')
    
    # Legend
    quantile_labels = [
        f'Q1 (Lowest): {bins[0]:.1f}%-{bins[1]:.1f}%',
        f'Q2: {bins[1]:.1f}%-{bins[2]:.1f}%',
        f'Q3: {bins[2]:.1f}%-{bins[3]:.1f}%',
        f'Q4 (Highest): {bins[3]:.1f}%-{bins[-1]:.1f}%'
    ] if len(bins) >= 5 else [
        f'Low: {bins[0]:.1f}%-{bins[len(bins)//2]:.1f}%',
        f'High: {bins[len(bins)//2]:.1f}%-{bins[-1]:.1f}%'
    ]
    
    cmap = plt.colormaps.get_cmap('RdYlGn')
    legend_colors = [cmap(i / (len(quantile_labels) - 1)) 
                     for i in range(len(quantile_labels))]
    
    legend_patches = [mpatches.Patch(color=color, label=label)
                      for color, label in zip(legend_colors, quantile_labels)]
    
    ax.legend(handles=legend_patches, loc='upper left', bbox_to_anchor=(1.02, 1),
              title='Familiarity Rate\n(Green=High, Red=Low)',
              fontsize=9, title_fontsize=10, frameon=True, fancybox=True, shadow=True)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 1 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 2: Integrated Layout (Reports)
# ============================================================================

def create_visualization_v2(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 16),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 2: Names + jurisdiction on y-axis, centered numbers.
    Best for reports.
    """
    bins, _ = calculate_familiarity_quantiles(df['familiarity_rate'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_color_for_quantile(fr, bins) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.5, alpha=0.85, height=0.75)
    
    ax.set_yticks(y_positions)
    y_labels = [f"{name}\n{jur}" for name, jur in zip(names, jurisdictions)]
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel('Mean Rating', fontsize=12, fontweight='bold')
    ax.set_title('Prosecutors Ranked by Mean Rating (≥2.5)\nColor-Coded by Familiarity Rate',
                 fontsize=14, fontweight='bold', pad=20)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 4.0)
    
    for i, (bar, rating, fam_rate) in enumerate(zip(bars, mean_ratings, familiarity_rates)):
        text_x = rating / 2
        ax.text(text_x, i, f'{rating:.2f}\n({fam_rate:.1f}%)', 
                va='center', ha='center', fontsize=8.5, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.7, edgecolor='none'))
    
    quantile_labels = [
        f'Q1: {bins[0]:.1f}%-{bins[1]:.1f}%',
        f'Q2: {bins[1]:.1f}%-{bins[2]:.1f}%',
        f'Q3: {bins[2]:.1f}%-{bins[3]:.1f}%',
        f'Q4: {bins[3]:.1f}%-{bins[-1]:.1f}%'
    ] if len(bins) >= 5 else [
        f'Low: {bins[0]:.1f}%-{bins[len(bins)//2]:.1f}%',
        f'High: {bins[len(bins)//2]:.1f}%-{bins[-1]:.1f}%'
    ]
    
    cmap = plt.colormaps.get_cmap('RdYlGn')
    legend_colors = [cmap(i / (len(quantile_labels) - 1)) 
                     for i in range(len(quantile_labels))]
    
    legend_patches = [mpatches.Patch(color=color, label=label)
                      for color, label in zip(legend_colors, quantile_labels)]
    
    ax.legend(handles=legend_patches, loc='lower center', bbox_to_anchor=(0.5, -0.05),
              ncol=4, title='Familiarity Rate Quartiles (Green=High, Red=Low)',
              fontsize=9, title_fontsize=10, frameon=True, fancybox=True)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 2 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 3: Ultra-Compact (Dense Data Display)
# ============================================================================

def create_visualization_v3(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (13, 16),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 3: Compact single-line format.
    Best for dense data display.
    """
    bins, _ = calculate_familiarity_quantiles(df['familiarity_rate'])
    
    fig, ax = plt.subplots(figsize=figsize)
    
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_color_for_quantile(fr, bins) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.5, alpha=0.85, height=0.8)
    
    ax.set_yticks(y_positions)
    y_labels = [f"{name} ({jur})" for name, jur in zip(names, jurisdictions)]
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel('Mean Rating', fontsize=12, fontweight='bold')
    ax.set_title('Prosecutors Ranked by Mean Rating (≥2.5) | Color = Familiarity Rate',
                 fontsize=13, fontweight='bold', pad=15)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 4.0)
    
    for i, (bar, rating, fam_rate) in enumerate(zip(bars, mean_ratings, familiarity_rates)):
        ax.text(0.08, i, f'{rating:.2f} | {fam_rate:.0f}%', 
                va='center', ha='left', fontsize=8, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.65, edgecolor='none'))
    
    quantile_labels = [
        f'Q1: {bins[0]:.1f}%-{bins[1]:.1f}%',
        f'Q2: {bins[1]:.1f}%-{bins[2]:.1f}%',
        f'Q3: {bins[2]:.1f}%-{bins[3]:.1f}%',
        f'Q4: {bins[3]:.1f}%-{bins[-1]:.1f}%'
    ] if len(bins) >= 5 else [
        f'Low: {bins[0]:.1f}%-{bins[len(bins)//2]:.1f}%',
        f'High: {bins[len(bins)//2]:.1f}%-{bins[-1]:.1f}%'
    ]
    
    cmap = plt.colormaps.get_cmap('RdYlGn')
    legend_colors = [cmap(i / (len(quantile_labels) - 1)) 
                     for i in range(len(quantile_labels))]
    
    legend_patches = [mpatches.Patch(color=color, label=label)
                      for color, label in zip(legend_colors, quantile_labels)]
    
    ax.legend(handles=legend_patches, loc='center left', bbox_to_anchor=(1.01, 0.5),
              title='Familiarity\nRate',
              fontsize=8, title_fontsize=9, frameon=True, fancybox=True)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 3 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 4: Annotated Fact Sheet (Non-Technical Audiences)
# ============================================================================

def create_visualization_v4_annotated(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 18),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 4: Annotated with key findings highlighted.
    Best for non-technical fact sheets.
    """
    bins, _ = calculate_familiarity_quantiles(df['familiarity_rate'])
    
    fig = plt.figure(figsize=figsize)
    ax = plt.subplot2grid((20, 1), (3, 0), rowspan=17)
    
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_color_for_quantile(fr, bins) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.6, alpha=0.85, height=0.75)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=9.5, fontweight='bold')
    ax.set_xlabel('Rating Score (Higher = More Progressive)', fontsize=13, fontweight='bold')
    ax.set_xlim(0, 4.0)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.5)
    ax.set_axisbelow(True)
    
    for i, (bar, rating, fam_rate, jur) in enumerate(zip(bars, mean_ratings, familiarity_rates, jurisdictions)):
        ax.text(0.08, i, f'{rating:.2f}', 
                va='center', ha='left', fontsize=9.5, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.7, edgecolor='none'))
        
        ax.text(rating + 0.05, i, f'{jur} - {fam_rate:.0f}% know this prosecutor', 
                va='center', ha='left', fontsize=8, style='italic', color='#333333')
    
    # Annotations
    pamela_idx = len(names) - 1 - df[df['name'] == 'Pamela Price'].index[0]
    larry_idx = len(names) - 1 - df[df['name'] == 'Larry Krasner'].index[0]
    
    ax.annotate('High rating, but\nfew people know her!', 
                xy=(mean_ratings[pamela_idx], pamela_idx),
                xytext=(mean_ratings[pamela_idx] - 1.2, pamela_idx + 3),
                fontsize=10, fontweight='bold', color='darkred',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffe6e6', edgecolor='darkred', linewidth=2),
                arrowprops=dict(arrowstyle='->', color='darkred', lw=2.5))
    
    ax.annotate('Highest visibility:\nMost people know him', 
                xy=(mean_ratings[larry_idx], larry_idx),
                xytext=(mean_ratings[larry_idx] - 1.2, larry_idx - 3),
                fontsize=10, fontweight='bold', color='darkgreen',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#e6ffe6', edgecolor='darkgreen', linewidth=2),
                arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2.5))
    
    # Legend
    legend_labels = [
        f'Very few know them: {bins[0]:.0f}%-{bins[1]:.0f}%',
        f'Some know them: {bins[1]:.0f}%-{bins[2]:.0f}%',
        f'Many know them: {bins[2]:.0f}%-{bins[3]:.0f}%',
        f'Most know them: {bins[3]:.0f}%-{bins[-1]:.0f}%'
    ] if len(bins) >= 5 else [
        f'Low visibility: {bins[0]:.0f}%-{bins[len(bins)//2]:.0f}%',
        f'High visibility: {bins[len(bins)//2]:.0f}%-{bins[-1]:.0f}%'
    ]
    
    cmap = plt.colormaps.get_cmap('RdYlGn')
    legend_colors = [cmap(i / (len(legend_labels) - 1)) for i in range(len(legend_labels))]
    legend_patches = [mpatches.Patch(color=color, label=label)
                      for color, label in zip(legend_colors, legend_labels)]
    
    ax.legend(handles=legend_patches, loc='lower right',
              title='How Well-Known Is This Prosecutor?\n(Bar Color Shows Public Awareness)',
              fontsize=10, title_fontsize=11, frameon=True, fancybox=True, shadow=True)
    
    fig.suptitle('District Attorneys: Rating vs. Public Awareness', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    findings_text = (
        "KEY FINDING: Many highly-rated prosecutors are virtually unknown to the public.\n"
        f"On average, only {df['familiarity_rate'].mean():.0f}% of legal professionals can identify their local prosecutor."
    )
    
    fig.text(0.5, 0.95, findings_text,
             ha='center', va='top', fontsize=11, 
             bbox=dict(boxstyle='round,pad=0.8', facecolor='#fff3cd', edgecolor='#856404', linewidth=2),
             wrap=True)
    
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 4 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 5: Simplified (Accessibility Focus)
# ============================================================================

def create_visualization_v5_simplified(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (13, 17),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 5: Large fonts, 3-color scheme for easy reading.
    Best for accessible fact sheets.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_simple_color(fr) for fr in familiarity_rates]
    
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='black', linewidth=0.7, alpha=0.85, height=0.75)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=10, fontweight='bold')
    ax.set_xlabel('Progressive Rating (Higher Score = More Progressive)', 
                  fontsize=13, fontweight='bold')
    ax.set_xlim(0, 4.0)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    
    for i, (bar, rating, fam_rate, jur) in enumerate(zip(bars, mean_ratings, familiarity_rates, jurisdictions)):
        ax.text(0.12, i, f'{rating:.2f}', 
                va='center', ha='center', fontsize=11, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8, edgecolor='none'))
        
        ax.text(rating + 0.05, i, f'{jur}', 
                va='center', ha='left', fontsize=9, fontweight='bold', color='#222222')
        ax.text(rating + 0.05, i - 0.25, f'{fam_rate:.0f}% awareness', 
                va='center', ha='left', fontsize=8, style='italic', color='#555555')
    
    legend_patches = [
        mpatches.Patch(color='#2ecc71', label='Well-Known (20%+ awareness)'),
        mpatches.Patch(color='#f39c12', label='Moderately Known (10-20%)'),
        mpatches.Patch(color='#e74c3c', label='Little Known (Under 10%)')
    ]
    
    ax.legend(handles=legend_patches, loc='lower right',
              title='Public Awareness Level',
              fontsize=11, title_fontsize=12, frameon=True, fancybox=True, shadow=True)
    
    ax.set_title('How Progressive Are District Attorneys? And How Well Do People Know Them?', 
                 fontsize=15, fontweight='bold', pad=20)
    
    fig.text(0.5, 0.02, 
             'Note: Ratings based on legal professional assessments. Awareness shows % who can identify their local prosecutor.',
             ha='center', fontsize=9, style='italic', color='#666666')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 5 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 6: Highlights (Executive Summary)
# ============================================================================

def create_visualization_v6_highlights(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 12),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 6: Top 15 with summary statistics panel.
    Best for executive summaries.
    """
    df_top = df.head(15).copy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, 
                                     gridspec_kw={'width_ratios': [3, 2]})
    
    names = df_top['name'].values[::-1]
    mean_ratings = df_top['mean_rating'].values[::-1]
    familiarity_rates = df_top['familiarity_rate'].values[::-1]
    jurisdictions = df_top['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_simple_color(fr) for fr in familiarity_rates]
    
    bars = ax1.barh(y_positions, mean_ratings, color=colors, 
                     edgecolor='black', linewidth=0.6, alpha=0.85)
    
    ax1.set_yticks(y_positions)
    ax1.set_yticklabels(names, fontsize=10, fontweight='bold')
    ax1.set_xlabel('Progressive Rating', fontsize=12, fontweight='bold')
    ax1.set_xlim(0, 4.0)
    ax1.grid(axis='x', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.set_title('Top 15 Highest-Rated Prosecutors', fontsize=13, fontweight='bold', pad=15)
    
    for i, (rating, fam_rate, jur) in enumerate(zip(mean_ratings, familiarity_rates, jurisdictions)):
        ax1.text(0.1, i, f'{rating:.2f}', 
                 va='center', ha='center', fontsize=10, fontweight='bold', 
                 color='white',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.75))
        
        ax1.text(rating + 0.05, i, f'{jur} ({fam_rate:.0f}%)', 
                 va='center', ha='left', fontsize=8, color='#333')
    
    # Summary panel
    ax2.axis('off')
    
    stats_text = f"""
TOP FINDINGS

Average Rating: {df['mean_rating'].mean():.2f}/4.0

Average Awareness: {df['familiarity_rate'].mean():.0f}%
   
Highest Rated:
   {df.iloc[0]['name']}
   {df.iloc[0]['jurisdiction_clean']}
   Rating: {df.iloc[0]['mean_rating']:.2f}
   
Most Well-Known:
   {df.loc[df['familiarity_rate'].idxmax(), 'name']}
   {df.loc[df['familiarity_rate'].idxmax(), 'jurisdiction_clean']}
   {df['familiarity_rate'].max():.0f}% awareness
   
The Visibility Gap:
   Many highly-rated prosecutors
   are virtually unknown.
   
   Example: {df.iloc[1]['name']}
   • Rating: {df.iloc[1]['mean_rating']:.2f} (2nd highest)
   • Awareness: {df.iloc[1]['familiarity_rate']:.0f}% (very low)
   
What This Means:
   Progressive prosecutors often
   lack name recognition, even
   among legal professionals.
    """
    
    ax2.text(0.1, 0.95, stats_text, 
             va='top', ha='left', fontsize=11,
             family='monospace',
             bbox=dict(boxstyle='round,pad=1', facecolor='#f8f9fa', 
                      edgecolor='#333', linewidth=2))
    
    legend_patches = [
        mpatches.Patch(color='#27ae60', label='Well-Known (20%+)'),
        mpatches.Patch(color='#f39c12', label='Moderately Known (10-20%)'),
        mpatches.Patch(color='#c0392b', label='Little Known (<10%)')
    ]
    ax2.legend(handles=legend_patches, loc='lower left',
               title='Awareness Level (Bar Colors)',
               fontsize=9, title_fontsize=10, frameon=True)
    
    fig.suptitle('District Attorney Performance & Visibility: Key Highlights', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 6 saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# VERSION 7: Modified V5 - User's Favorite (CUSTOM MODIFICATIONS)
# ============================================================================

def create_visualization_v7_modified_favorite(
    df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: Tuple[int, int] = (13, 17),
    show_plot: bool = True
) -> plt.Figure:
    """
    Version 7: Modified Version 5 with custom improvements.
    - X-axis starts at 2 (instead of 0)
    - Legend positioned to not overlap
    - No black border on bars
    Best for accessible fact sheets with cleaner look.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    names = df['name'].values[::-1]
    mean_ratings = df['mean_rating'].values[::-1]
    familiarity_rates = df['familiarity_rate'].values[::-1]
    jurisdictions = df['jurisdiction_clean'].values[::-1]
    
    y_positions = np.arange(len(names))
    colors = [get_simple_color(fr) for fr in familiarity_rates]
    
    # NO BLACK BORDER (edgecolor='none')
    bars = ax.barh(y_positions, mean_ratings, color=colors, 
                    edgecolor='none', alpha=0.85, height=0.75)
    
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}" for name in names], fontsize=10, fontweight='bold')
    ax.set_xlabel('Progressive Rating (Higher Score = More Progressive)', 
                  fontsize=13, fontweight='bold')
    
    # X-AXIS STARTS AT 2
    ax.set_xlim(2.0, 4.0)
    
    ax.grid(axis='x', alpha=0.3, linestyle='--', linewidth=0.6)
    ax.set_axisbelow(True)
    
    for i, (bar, rating, fam_rate, jur) in enumerate(zip(bars, mean_ratings, familiarity_rates, jurisdictions)):
        # Adjust text position for x-axis starting at 2
        ax.text(2.05, i, f'{rating:.2f}', 
                va='center', ha='left', fontsize=11, fontweight='bold', 
                color='white',
                bbox=dict(boxstyle='round,pad=0.4', facecolor='black', alpha=0.8, edgecolor='none'))
        
        ax.text(rating + 0.03, i, f'{jur}', 
                va='center', ha='left', fontsize=9, fontweight='bold', color='#222222')
        ax.text(rating + 0.03, i - 0.25, f'{fam_rate:.0f}% awareness', 
                va='center', ha='left', fontsize=8, style='italic', color='#555555')
    
    legend_patches = [
        mpatches.Patch(color='#2ecc71', label='Well-Known (20%+ awareness)'),
        mpatches.Patch(color='#f39c12', label='Moderately Known (10-20%)'),
        mpatches.Patch(color='#e74c3c', label='Little Known (Under 10%)')
    ]
    
    # Legend inside at bottom right
    ax.legend(handles=legend_patches, loc='lower right',
          title='Public Awareness Level',
          fontsize=10, title_fontsize=11, frameon=True, fancybox=True, shadow=True)
    
    ax.set_title('How Progressive Are District Attorneys? And How Well Do People Know Them?', 
                 fontsize=15, fontweight='bold', pad=20)
    
    fig.text(0.5, 0.02, 
             'Note: Ratings based on legal professional assessments. Awareness shows % who can identify their local prosecutor.',
             ha='center', fontsize=9, style='italic', color='#666666')
    
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Version 7 (Modified Favorite) saved to: {output_path}")
    
    if show_plot:
        plt.show()
    
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function - creates all 8 visualization versions.
    """
    # Configuration
    INPUT_FILE = 'notables.csv'  # or full path 
    OUTPUT_DIR = './'  # saves to current directory
    MIN_RATING = 2.5
    
    print("="*70)
    print("ULTIMATE PROSECUTOR VISUALIZATION SUITE - ALL 8 VERSIONS")
    print("="*70)
    
    print("\nLoading and processing data...")
    df = load_and_filter_data(INPUT_FILE, MIN_RATING)
    
    print_summary_statistics(df)
    
    print("\nCreating all 8 visualizations...")
    print("-" * 70)
    
    # Version 0: Original
    print("\n[0/8] Creating Version 0 (Original - for reference)...")
    create_visualization_v0_original(
        df, 
        output_path=OUTPUT_DIR + 'prosecutor_viz_v0_original.png',
        show_plot=False
    )
    
    # Version 1-3: Technical versions
    print("\n[1/8] Creating Version 1 (Split Layout - Presentations)...")
    create_visualization_v1(
        df, 
        output_path=OUTPUT_DIR + 'prosecutor_viz_v1_highest_top.png',
        show_plot=False
    )
    
    print("\n[2/8] Creating Version 2 (Integrated Layout - Reports)...")
    create_visualization_v2(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v2_centered.png',
        show_plot=False
    )
    
    print("\n[3/8] Creating Version 3 (Ultra-Compact - Dense Data)...")
    create_visualization_v3(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v3_compact.png',
        show_plot=False
    )
    
    # Version 4-6: Fact sheet versions
    print("\n[4/8] Creating Version 4 (Annotated Fact Sheet)...")
    create_visualization_v4_annotated(
        df, 
        output_path=OUTPUT_DIR + 'prosecutor_viz_v4_annotated_factsheet.png',
        show_plot=False
    )
    
    print("\n[5/8] Creating Version 5 (Simplified - Accessibility)...")
    create_visualization_v5_simplified(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v5_simplified_factsheet.png',
        show_plot=False
    )
    
    print("\n[6/8] Creating Version 6 (Highlights - Executive Summary)...")
    create_visualization_v6_highlights(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v6_highlights_factsheet.png',
        show_plot=False
    )
    
    # Version 7: Modified favorite
    print("\n[7/8] Creating Version 7 (Modified Favorite - Custom V5)...")
    create_visualization_v7_modified_favorite(
        df,
        output_path=OUTPUT_DIR + 'prosecutor_viz_v7_modified_favorite.png',
        show_plot=False
    )
    
    print("\n" + "="*70)
    print("✓ ALL 8 VISUALIZATIONS COMPLETED SUCCESSFULLY!")
    print("="*70)
    print("\nGenerated files:")
    print("  0. prosecutor_viz_v0_original.png (reference)")
    print("  1. prosecutor_viz_v1_highest_top.png")
    print("  2. prosecutor_viz_v2_centered.png")
    print("  3. prosecutor_viz_v3_compact.png")
    print("  4. prosecutor_viz_v4_annotated_factsheet.png")
    print("  5. prosecutor_viz_v5_simplified_factsheet.png")
    print("  6. prosecutor_viz_v6_highlights_factsheet.png")
    print("  7. prosecutor_viz_v7_modified_favorite.png ⭐ (YOUR CUSTOM VERSION)")
    print("\nAll visualizations saved to:", OUTPUT_DIR)
    print("="*70)


if __name__ == "__main__":
    main()
