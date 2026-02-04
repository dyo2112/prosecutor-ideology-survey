"""
Prosecutorial Progressiveness Survey - State-Specific Ratings Analysis
REVISED FOR LOCAL VS CODE USE

This script analyzes state-specific prosecutor ratings to determine:
1. How many prosecutors within each state were actually rated
2. Which state had the most prosecutors rated
3. Which prosecutors have enough ratings to estimate their score
4. State-level analysis where sufficient data exists

Author: Dvir Yogev, BERQ-J
Date: September 30, 2025
"""
# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


# %%

class ProsecutorRatingsAnalyzer:
    """Analyzer for state-specific prosecutor ratings"""

    def __init__(self, survey_file, min_ratings_threshold=10):
        """
        Initialize the analyzer

        Parameters:
        -----------
        survey_file : str
            Path to the Qualtrics survey CSV file
        min_ratings_threshold : int
            Minimum number of ratings needed to estimate a prosecutor's score
        """
        self.survey_file = survey_file
        self.min_ratings = min_ratings_threshold

        # Rating scale mapping - UPDATED based on actual data
        # Scale is 1-4 (no neutral/mixed option in this survey)
        self.rating_map = {
            'Very Traditional': 1,
            'Traditional': 2,
            'Progressive': 3,
            'Very Progressive': 4,
            'Not Familiar': np.nan
        }

        self.load_data()

    def load_data(self):
        """Load and prepare the survey data"""
        print("Loading data...")

        # Load survey data (skip row 1 which contains question text)
        # Row 0 = column names, Row 1 = question text, Row 2+ = data
        self.survey_data = pd.read_csv(self.survey_file, skiprows=[1])

        print(f"✓ Loaded {len(self.survey_data)} survey responses")
        print(f"✓ Loaded {len(self.survey_data.columns)} total columns")

        # Identify state-specific prosecutor columns
        # Format: StateName_Number (e.g., California_1, Texas_42)
        self.state_columns = []
        for col in self.survey_data.columns:
            if '_' in col:
                parts = col.split('_')
                # State columns: StateName_Number (not starting with notable_, race_, gender_)
                if (len(parts) == 2 and
                    parts[-1].isdigit() and
                    not col.startswith(('notable_', 'race_', 'gender_'))):
                    self.state_columns.append(col)

        print(f"✓ Identified {len(self.state_columns)} state-specific prosecutor columns")

        # Get unique states
        self.states = sorted(set([col.rsplit('_', 1)[0] for col in self.state_columns]))
        print(f"✓ Covering {len(self.states)} states")

    def extract_state_prosecutor_info(self):
        """Extract state and prosecutor number from column names"""
        state_prosecutor_info = []

        for col in self.state_columns:
            # Split on last underscore to separate state from number
            parts = col.rsplit('_', 1)
            if len(parts) == 2:
                state = parts[0]
                prosecutor_num = parts[1]
                state_prosecutor_info.append({
                    'column': col,
                    'state': state,
                    'prosecutor_number': prosecutor_num
                })

        return pd.DataFrame(state_prosecutor_info)

    def count_ratings_per_prosecutor(self):
        """Count how many ratings each prosecutor received"""
        print("\n" + "="*80)
        print("STEP 1: Counting ratings per prosecutor...")
        print("="*80)

        prosecutor_info = self.extract_state_prosecutor_info()
        results = []

        for _, row in prosecutor_info.iterrows():
            col = row['column']

            # Get all responses (including "Not Familiar")
            responses = self.survey_data[col].dropna()

            # Count valid ratings (excluding "Not Familiar")
            valid_ratings = responses[responses != 'Not Familiar']

            results.append({
                'state': row['state'],
                'prosecutor_number': row['prosecutor_number'],
                'column': col,
                'total_responses': len(responses),
                'valid_ratings': len(valid_ratings),
                'not_familiar_count': len(responses) - len(valid_ratings)
            })

        self.prosecutor_ratings_df = pd.DataFrame(results)

        print(f"✓ Analyzed {len(self.prosecutor_ratings_df)} prosecutors")
        print(f"✓ Total valid ratings across all prosecutors: {self.prosecutor_ratings_df['valid_ratings'].sum():,}")
        print(f"✓ Prosecutors with at least 1 rating: {(self.prosecutor_ratings_df['valid_ratings'] > 0).sum()}")

        return self.prosecutor_ratings_df

    def analyze_states(self):
        """Analyze ratings by state"""
        print("\n" + "="*80)
        print("STEP 2: Analyzing by state...")
        print("="*80)

        # Count prosecutors with at least one rating per state
        state_summary = self.prosecutor_ratings_df.groupby('state').agg({
            'valid_ratings': ['count', 'sum', 'mean', 'max', 'min'],
            'total_responses': ['sum', 'mean', 'max']
        }).round(2)

        state_summary.columns = ['_'.join(col).strip() for col in state_summary.columns.values]
        state_summary = state_summary.rename(columns={
            'valid_ratings_count': 'n_prosecutors_in_survey',
            'valid_ratings_sum': 'total_valid_ratings',
            'valid_ratings_mean': 'avg_ratings_per_prosecutor',
            'valid_ratings_max': 'max_ratings_any_prosecutor',
            'valid_ratings_min': 'min_ratings_any_prosecutor',
            'total_responses_sum': 'total_all_responses',
            'total_responses_mean': 'avg_responses_per_prosecutor',
            'total_responses_max': 'max_responses_any_prosecutor'
        })

        # Count prosecutors with sufficient ratings (>= threshold)
        prosecutors_above_threshold = self.prosecutor_ratings_df[
            self.prosecutor_ratings_df['valid_ratings'] >= self.min_ratings
        ].groupby('state').size()

        state_summary['prosecutors_above_threshold'] = prosecutors_above_threshold
        state_summary['prosecutors_above_threshold'] = state_summary['prosecutors_above_threshold'].fillna(0).astype(int)

        # Sort by total valid ratings
        state_summary = state_summary.sort_values('total_valid_ratings', ascending=False)

        self.state_summary = state_summary

        print(f"✓ State with most total ratings: {state_summary.index[0]} ({state_summary['total_valid_ratings'].iloc[0]:.0f} ratings)")
        print(f"✓ States with at least one prosecutor above threshold: {(state_summary['prosecutors_above_threshold'] > 0).sum()}")

        return state_summary

    def identify_well_rated_prosecutors(self):
        """Identify prosecutors with sufficient ratings for analysis"""
        print("\n" + "="*80)
        print(f"STEP 3: Identifying prosecutors with >= {self.min_ratings} valid ratings...")
        print("="*80)

        well_rated = self.prosecutor_ratings_df[
            self.prosecutor_ratings_df['valid_ratings'] >= self.min_ratings
        ].copy()

        well_rated = well_rated.sort_values(['state', 'valid_ratings'], ascending=[True, False])

        self.well_rated_prosecutors = well_rated

        print(f"✓ Found {len(well_rated)} prosecutors with sufficient ratings")
        if len(well_rated) > 0:
            print(f"✓ Spread across {well_rated['state'].nunique()} states")
            print(f"✓ Range: {well_rated['valid_ratings'].min():.0f} to {well_rated['valid_ratings'].max():.0f} ratings")

        return well_rated

    def calculate_prosecutor_scores(self):
        """Calculate progressiveness scores for prosecutors with sufficient ratings"""
        print("\n" + "="*80)
        print("STEP 4: Calculating progressiveness scores...")
        print("="*80)

        if len(self.well_rated_prosecutors) == 0:
            print("⚠ No prosecutors meet the minimum rating threshold")
            print(f"  Consider lowering threshold from {self.min_ratings} to 5 or 7")
            self.prosecutor_scores = pd.DataFrame()
            return self.prosecutor_scores

        scores = []

        for _, row in self.well_rated_prosecutors.iterrows():
            col = row['column']

            # Get all valid ratings for this prosecutor
            ratings = self.survey_data[col].dropna()
            ratings = ratings[ratings != 'Not Familiar']

            # Convert to numeric scores
            numeric_ratings = ratings.map(self.rating_map)

            if len(numeric_ratings) > 0:
                scores.append({
                    'state': row['state'],
                    'prosecutor_number': row['prosecutor_number'],
                    'column': col,
                    'n_ratings': len(numeric_ratings),
                    'mean_score': numeric_ratings.mean(),
                    'median_score': numeric_ratings.median(),
                    'std_score': numeric_ratings.std(),
                    'min_score': numeric_ratings.min(),
                    'max_score': numeric_ratings.max(),
                    'pct_very_traditional': (numeric_ratings == 1).sum() / len(numeric_ratings) * 100,
                    'pct_traditional': (numeric_ratings == 2).sum() / len(numeric_ratings) * 100,
                    'pct_progressive': (numeric_ratings == 3).sum() / len(numeric_ratings) * 100,
                    'pct_very_progressive': (numeric_ratings == 4).sum() / len(numeric_ratings) * 100
                })

        self.prosecutor_scores = pd.DataFrame(scores)

        if len(self.prosecutor_scores) > 0:
            print(f"✓ Calculated scores for {len(self.prosecutor_scores)} prosecutors")
            print(f"✓ Mean progressiveness: {self.prosecutor_scores['mean_score'].mean():.2f} (scale: 1-4)")
            print(f"✓ Range: {self.prosecutor_scores['mean_score'].min():.2f} to {self.prosecutor_scores['mean_score'].max():.2f}")

        return self.prosecutor_scores

    def analyze_state_distributions(self, top_n_states=15):
        """Analyze the distribution of prosecutors within top states"""
        print("\n" + "="*80)
        print(f"STEP 5: Analyzing distributions for top {top_n_states} states...")
        print("="*80)

        if len(self.prosecutor_scores) == 0:
            print("⚠ No prosecutor scores available for state-level analysis")
            self.state_distributions = pd.DataFrame()
            return self.state_distributions

        top_states = self.state_summary.head(top_n_states).index.tolist()

        state_distributions = {}

        for state in top_states:
            state_prosecutors = self.prosecutor_scores[
                self.prosecutor_scores['state'] == state
            ].copy()

            if len(state_prosecutors) > 0:
                state_distributions[state] = {
                    'n_prosecutors_rated': len(state_prosecutors),
                    'mean_progressiveness': state_prosecutors['mean_score'].mean(),
                    'median_progressiveness': state_prosecutors['mean_score'].median(),
                    'std_progressiveness': state_prosecutors['mean_score'].std(),
                    'min_progressiveness': state_prosecutors['mean_score'].min(),
                    'max_progressiveness': state_prosecutors['mean_score'].max(),
                    'most_progressive_prosecutor': state_prosecutors.nlargest(1, 'mean_score')['prosecutor_number'].values[0] if len(state_prosecutors) > 0 else None,
                    'most_progressive_score': state_prosecutors['mean_score'].max(),
                    'most_traditional_prosecutor': state_prosecutors.nsmallest(1, 'mean_score')['prosecutor_number'].values[0] if len(state_prosecutors) > 0 else None,
                    'most_traditional_score': state_prosecutors['mean_score'].min(),
                    'score_range': state_prosecutors['mean_score'].max() - state_prosecutors['mean_score'].min()
                }

        self.state_distributions = pd.DataFrame(state_distributions).T

        if len(self.state_distributions) > 0:
            print(f"✓ Analyzed {len(self.state_distributions)} states with sufficient data")

        return self.state_distributions

    def generate_summary_report(self):
        """Generate a comprehensive summary report as a string"""
        report_lines = []
        
        report_lines.append("="*80)
        report_lines.append("PROSECUTORIAL PROGRESSIVENESS SURVEY - STATE RATINGS SUMMARY")
        report_lines.append("="*80)
        
        # Overall statistics
        report_lines.append(f"\n📊 OVERALL STATISTICS")
        report_lines.append("-" * 80)
        report_lines.append(f"Total survey responses: {len(self.survey_data):,}")
        report_lines.append(f"Total state prosecutors in survey: {len(self.prosecutor_ratings_df):,}")
        report_lines.append(f"Prosecutors with any rating: {(self.prosecutor_ratings_df['valid_ratings'] > 0).sum():,}")
        report_lines.append(f"Prosecutors with >= {self.min_ratings} ratings: {len(self.well_rated_prosecutors):,}")
        report_lines.append(f"Total valid ratings (all states): {self.prosecutor_ratings_df['valid_ratings'].sum():,}")
        report_lines.append(f"States covered in survey: {len(self.states)}")
        
        # Overall Progressiveness
        if hasattr(self, 'prosecutor_scores') and len(self.prosecutor_scores) > 0:
            report_lines.append(f"\n📈 OVERALL PROGRESSIVENESS (for {len(self.prosecutor_scores)} well-rated prosecutors)")
            report_lines.append("-" * 80)
            overall_mean = self.prosecutor_scores['mean_score'].mean()
            overall_median = self.prosecutor_scores['mean_score'].median()
            report_lines.append(f"Mean Progressiveness Score (All States Combined): {overall_mean:.2f}")
            report_lines.append(f"Median Progressiveness Score (All States Combined): {overall_median:.2f}")

        # Rating scale info
        report_lines.append(f"\n📏 RATING SCALE (1-4)")
        report_lines.append("-" * 80)
        report_lines.append("1 = Very Traditional")
        report_lines.append("2 = Traditional")
        report_lines.append("3 = Progressive")
        report_lines.append("4 = Very Progressive")
        report_lines.append("(No neutral/mixed option in this survey)")
        
        # Top states by total ratings
        report_lines.append(f"\n🏆 TOP 10 STATES BY TOTAL VALID RATINGS")
        report_lines.append("-" * 80)
        top_10 = self.state_summary.head(10)[['total_valid_ratings', 'prosecutors_above_threshold', 'avg_ratings_per_prosecutor']]
        report_lines.append(top_10.to_string())
        
        # States with prosecutors above threshold
        states_with_enough = self.state_summary[self.state_summary['prosecutors_above_threshold'] > 0]
        if len(states_with_enough) > 0:
            report_lines.append(f"\n✅ STATES WITH PROSECUTORS ABOVE {self.min_ratings} RATING THRESHOLD")
            report_lines.append("-" * 80)
            states_with_enough = states_with_enough.sort_values('prosecutors_above_threshold', ascending=False)
            report_lines.append(states_with_enough[['prosecutors_above_threshold', 'total_valid_ratings', 'avg_ratings_per_prosecutor']].to_string())
        else:
            report_lines.append(f"\n⚠ NO STATES HAVE PROSECUTORS ABOVE {self.min_ratings} RATING THRESHOLD")
            report_lines.append(f"Consider lowering threshold to 5 or 7 for initial analysis")
        
        # State-level distributions
        if hasattr(self, 'state_distributions') and len(self.state_distributions) > 0:
            report_lines.append(f"\n📈 STATE-LEVEL PROGRESSIVENESS DISTRIBUTIONS")
            report_lines.append("-" * 80)
            report_lines.append("(States with sufficient data for analysis)")
            display_cols = ['n_prosecutors_rated', 'mean_progressiveness', 'std_progressiveness', 
                              'min_progressiveness', 'max_progressiveness', 'score_range']
            report_lines.append(self.state_distributions[display_cols].to_string())
        
        report_lines.append("\n" + "="*80)
        
        report_string = "\n".join(report_lines)
        print(report_string)
        return report_string

    def create_visualizations(self, output_dir='output'):
        """Create visualizations of the analysis"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        print(f"\n📊 Creating visualizations in '{output_dir}/'...")
        viz_count = 0
        
        # --- Call existing and new plotting functions ---
        
        # 1. Top states by total ratings
        if self._plot_top_states_by_ratings(output_path):
            viz_count += 1
        
        # 2. Distribution of ratings per prosecutor
        if self._plot_ratings_distribution(output_path):
            viz_count += 1
        
        # 3. Prosecutors above threshold by state
        if self._plot_prosecutors_above_threshold(output_path):
            viz_count += 1
        
        # 4. Progressiveness scores distribution
        if self._plot_progressiveness_distribution(output_path):
            viz_count += 1
        
        # 5. State-level progressiveness
        if self._plot_state_progressiveness(output_path):
            viz_count += 1
            
        # 6. NEW: State-by-State Score Distribution
        if self._plot_state_score_distributions(output_path):
            viz_count +=1
            
        # 7. NEW: State Rating Heatmap
        if self._plot_state_rating_heatmap(output_path):
            viz_count += 1

        print(f"✓ Created {viz_count} visualizations")

    # --- Reorganized plotting functions for clarity ---
    
    def _plot_top_states_by_ratings(self, output_path):
        fig, ax = plt.subplots(figsize=(12, 8))
        top_15_states = self.state_summary.head(15)
        sns.barplot(x='total_valid_ratings', y=top_15_states.index, data=top_15_states, palette='viridis', ax=ax)
        ax.set_xlabel('Total Valid Ratings', fontsize=12)
        ax.set_ylabel('')
        ax.set_title('Top 15 States by Total Valid Prosecutor Ratings', fontsize=14, fontweight='bold', pad=20)
        
        for i, (idx, row) in enumerate(top_15_states.iterrows()):
            ax.text(row['total_valid_ratings'] + 5, i, f"{row['total_valid_ratings']:.0f}", 
                    va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_path / 'top_states_by_ratings.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def _plot_ratings_distribution(self, output_path):
        ratings_data_nonzero = self.prosecutor_ratings_df['valid_ratings'].loc[self.prosecutor_ratings_df['valid_ratings'] > 0]
        if ratings_data_nonzero.empty:
            return False
            
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(ratings_data_nonzero, bins=min(30, int(ratings_data_nonzero.max())), 
                edgecolor='black', alpha=0.7, color='steelblue')
        ax.axvline(self.min_ratings, color='red', linestyle='--', linewidth=2, 
                   label=f'Threshold ({self.min_ratings} ratings)')
        ax.set_xlabel('Number of Valid Ratings', fontsize=12)
        ax.set_ylabel('Number of Prosecutors', fontsize=12)
        ax.set_title('Distribution of Valid Ratings per Prosecutor\n(For Prosecutors with at least 1 rating)', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'ratings_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def _plot_prosecutors_above_threshold(self, output_path):
        states_with_data = self.state_summary[self.state_summary['prosecutors_above_threshold'] > 0]
        if states_with_data.empty:
            return False
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(states_with_data) * 0.4)))
        states_with_data_sorted = states_with_data.sort_values('prosecutors_above_threshold')
        sns.barplot(x='prosecutors_above_threshold', y=states_with_data_sorted.index, data=states_with_data_sorted, palette='RdYlGn', ax=ax)
        ax.set_xlabel(f'Number of Prosecutors with ≥ {self.min_ratings} Ratings', fontsize=12)
        ax.set_ylabel('')
        ax.set_title(f'States with Prosecutors Above Rating Threshold', 
                     fontsize=14, fontweight='bold', pad=20)
        
        for i, (idx, row) in enumerate(states_with_data_sorted.iterrows()):
            ax.text(row['prosecutors_above_threshold'] + 0.1, i, 
                    f"{row['prosecutors_above_threshold']:.0f}", va='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(output_path / 'prosecutors_above_threshold.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def _plot_progressiveness_distribution(self, output_path):
        if not hasattr(self, 'prosecutor_scores') or self.prosecutor_scores.empty:
            return False
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(self.prosecutor_scores['mean_score'], bins=20, edgecolor='black', 
                alpha=0.7, color='teal')
        ax.axvline(2.5, color='red', linestyle='--', linewidth=2, 
                   label='Midpoint (2.5)')
        ax.set_xlabel('Mean Progressiveness Score (1=Very Traditional, 4=Very Progressive)', fontsize=12)
        ax.set_ylabel('Number of Prosecutors', fontsize=12)
        ax.set_title('Distribution of Prosecutor Progressiveness Scores', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / 'progressiveness_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def _plot_state_progressiveness(self, output_path):
        if not hasattr(self, 'state_distributions') or self.state_distributions.empty:
            return False
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(self.state_distributions) * 0.4)))
        state_dist_sorted = self.state_distributions.sort_values('mean_progressiveness')
        
        mean_scores = state_dist_sorted['mean_progressiveness'].values
        colors = ['#d62728' if x < 2.0 else '#ff7f0e' if x < 2.5 else '#2ca02c' for x in mean_scores]
        
        state_dist_sorted['mean_progressiveness'].plot(kind='barh', ax=ax, color=colors)
        ax.axvline(2.5, color='black', linestyle='--', linewidth=1.5, 
                   label='Midpoint (2.5)', alpha=0.7)
        ax.set_xlabel('Mean Progressiveness Score', fontsize=12)
        ax.set_ylabel('')
        ax.set_title('Average Prosecutor Progressiveness by State', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xlim(1, 4)
        ax.legend(fontsize=10)
        
        for i, (idx, row) in enumerate(state_dist_sorted.iterrows()):
            ax.text(row['mean_progressiveness'] + 0.05, i, 
                    f"{row['mean_progressiveness']:.2f}", va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(output_path / 'state_progressiveness.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    # --- NEW VISUALIZATION METHODS ---

    def _plot_state_score_distributions(self, output_path):
        """Creates a boxplot showing the distribution of prosecutor scores within each state."""
        if not hasattr(self, 'prosecutor_scores') or self.prosecutor_scores.empty:
            return False
        
        # Determine which states have enough rated prosecutors for a meaningful plot
        MIN_PROSECUTORS_FOR_DIST_PLOT = 3
        state_counts = self.prosecutor_scores['state'].value_counts()
        states_to_plot = state_counts[state_counts >= MIN_PROSECUTORS_FOR_DIST_PLOT].index
        
        if len(states_to_plot) == 0:
            print(f"   Skipping state distribution plot: No states with at least {MIN_PROSECUTORS_FOR_DIST_PLOT} well-rated prosecutors.")
            return False
            
        plot_df = self.prosecutor_scores[self.prosecutor_scores['state'].isin(states_to_plot)]
        
        # Order states by median score
        order = plot_df.groupby('state')['mean_score'].median().sort_values().index
        
        fig, ax = plt.subplots(figsize=(12, max(6, len(states_to_plot) * 0.5)))
        sns.boxplot(y='state', x='mean_score', data=plot_df, order=order, palette='vlag', ax=ax, width=0.5)
        sns.stripplot(y='state', x='mean_score', data=plot_df, order=order, color=".25", size=5, ax=ax)

        ax.set_title(f'Distribution of Prosecutor Scores Within States\n(For states with ≥{MIN_PROSECUTORS_FOR_DIST_PLOT} rated prosecutors)',
                     fontsize=14, fontweight='bold')
        ax.set_xlabel('Mean Progressiveness Score (1=Traditional, 4=Progressive)', fontsize=12)
        ax.set_ylabel('')
        ax.axvline(2.5, color='black', linestyle='--', linewidth=1.5, label='Midpoint')
        ax.legend(loc='lower right')
        ax.grid(axis='x', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(output_path / 'state_score_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def _plot_state_rating_heatmap(self, output_path):
        """Creates a heatmap showing the percentage breakdown of rating types for top states."""
        if not hasattr(self, 'well_rated_prosecutors') or self.well_rated_prosecutors.empty:
            return False

        top_states = self.state_summary.head(15).index.tolist()
        well_rated_in_top_states = self.well_rated_prosecutors[self.well_rated_prosecutors['state'].isin(top_states)]
        
        if well_rated_in_top_states.empty:
            return False
        
        cols_to_melt = well_rated_in_top_states['column'].tolist()
        
        # Melt the dataframe to get all ratings in a long format
        melted_df = self.survey_data[cols_to_melt].melt(var_name='column', value_name='rating')
        melted_df.dropna(subset=['rating'], inplace=True)
        melted_df = melted_df[melted_df['rating'] != 'Not Familiar']
        
        # Merge to get state info
        melted_df = melted_df.merge(self.prosecutor_ratings_df[['column', 'state']], on='column', how='left')
        
        # Get percentage counts
        heatmap_data = melted_df.groupby('state')['rating'].value_counts(normalize=True).mul(100).unstack(fill_value=0)
        
        # Ensure all rating categories are present
        for cat in self.rating_map.keys():
            if cat != 'Not Familiar' and cat not in heatmap_data.columns:
                heatmap_data[cat] = 0
        heatmap_data = heatmap_data[['Very Traditional', 'Traditional', 'Progressive', 'Very Progressive']] # Enforce order
        
        fig, ax = plt.subplots(figsize=(12, 8))
        sns.heatmap(heatmap_data, annot=True, fmt=".1f", cmap="viridis", linewidths=.5, ax=ax)
        
        ax.set_title('Percentage Breakdown of Ratings for Top 15 States', fontsize=14, fontweight='bold')
        ax.set_xlabel('Rating Category', fontsize=12)
        ax.set_ylabel('')
        
        plt.tight_layout()
        plt.savefig(output_path / 'state_rating_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        return True

    def export_results(self, output_dir='output', summary_report_text=None):
        """Export all results to CSV files and the summary report to a TXT file"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\n💾 Exporting results to '{output_dir}/'...")
        export_count = 0
        
        if summary_report_text:
            try:
                report_file_path = output_path / 'summary_report.txt'
                with open(report_file_path, 'w', encoding='utf-8') as f:
                    f.write(summary_report_text)
                print(f"✓ Exported summary report to: {report_file_path}")
                export_count += 1
            except Exception as e:
                print(f"❌ Error saving summary report: {e}")
        
        self.prosecutor_ratings_df.to_csv(output_path / 'all_prosecutor_ratings.csv', index=False)
        export_count += 1
        
        self.state_summary.to_csv(output_path / 'state_summary.csv')
        export_count += 1
        
        if hasattr(self, 'well_rated_prosecutors') and not self.well_rated_prosecutors.empty:
            self.well_rated_prosecutors.to_csv(output_path / 'well_rated_prosecutors.csv', index=False)
            export_count += 1
        
        if hasattr(self, 'prosecutor_scores') and not self.prosecutor_scores.empty:
            self.prosecutor_scores.to_csv(output_path / 'prosecutor_scores.csv', index=False)
            export_count += 1
        
        if hasattr(self, 'state_distributions') and not self.state_distributions.empty:
            self.state_distributions.to_csv(output_path / 'state_distributions.csv')
            export_count += 1
        
        print(f"✓ Exported {export_count} total files")

    def run_full_analysis(self, output_dir='output'):
        """Run the complete analysis pipeline"""
        print("\n" + "="*80)
        print("STARTING FULL ANALYSIS PIPELINE")
        print("="*80)
        print(f"Minimum ratings threshold: {self.min_ratings}")
        print(f"Output directory: {output_dir}")
        print("="*80)
        
        self.count_ratings_per_prosecutor()
        self.analyze_states()
        self.identify_well_rated_prosecutors()
        
        if not self.well_rated_prosecutors.empty:
            self.calculate_prosecutor_scores()
            if not self.prosecutor_scores.empty:
                self.analyze_state_distributions()
        
        summary_report_text = self.generate_summary_report()
        self.create_visualizations(output_dir)
        self.export_results(output_dir, summary_report_text=summary_report_text)
        
        print("\n" + "="*80)
        print("✅ ANALYSIS COMPLETE!")
        print("="*80)
        print(f"All results saved to: {output_dir}/")
        print("="*80 + "\n")


def main():
    """Main execution function"""
    survey_file = 'PP+survey+draft_September+30,+2025_10.47.csv'
    output_dir = 'output'
    min_ratings_threshold = 10
    
    print("\n" + "="*80)
    print("PROSECUTORIAL PROGRESSIVENESS SURVEY - STATE RATINGS ANALYZER")
    print("="*80)
    print(f"Survey file: {survey_file}")
    print(f"Output directory: {output_dir}")
    print(f"Minimum ratings threshold: {min_ratings_threshold}")
    print("="*80)
    
    if not Path(survey_file).exists():
        print(f"\n❌ ERROR: Survey file not found: {survey_file}")
        print("Please update the 'survey_file' path in the script to point to your CSV file.")
        return
    
    analyzer = ProsecutorRatingsAnalyzer(
        survey_file=survey_file,
        min_ratings_threshold=min_ratings_threshold
    )
    
    analyzer.run_full_analysis(output_dir=output_dir)


if __name__ == '__main__':
    main()
# %%