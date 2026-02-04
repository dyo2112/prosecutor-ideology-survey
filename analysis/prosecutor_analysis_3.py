#!/usr/bin/env python3
"""
================================================================================
ENHANCED PROSECUTOR ANALYSIS - FIRST RUN VS SUBSEQUENT CYCLES
================================================================================

Key improvements:
1. Distinguishes FIRST RUN characteristics from subsequent runs
2. Tracks electoral career trajectories (C→I, O→I, etc.)
3. Analyzes how first-run conditions predict familiarity and vulnerability
4. Examines being challenged as incumbent over time
5. Creates more nuanced contestation variables

CRITICAL: Notable vs State Prosecutor Separation Policy
   - NEVER combine notable and state prosecutors for ideology-based analyses
   - Notable prosecutors: rated by national sample, 10+ responses reliable
   - State prosecutors: rated by state-specific sample, different respondent pool
   - Same prosecutor can receive vastly different ratings on each list
   - For ideology analyses: use NOTABLES ONLY
   - For non-ideology analyses: analyze separately or use appropriate dataset

Author: Dvir Yogev, BERQ-J
Date: October 30, 2025
Version: ENHANCED with temporal distinctions
================================================================================
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Import the corrected base analyzer
from pathlib import Path
import sys

analysis_dir = Path('/home/claude')
sys.path.insert(0, str(analysis_dir))

with open(analysis_dir / 'prosecutor_analysis_1.py', encoding='utf-8') as f:
    exec(f.read(), globals())
class EnhancedElectoralAnalyzer:
    """
    Enhanced analyzer that tracks first run vs subsequent election cycles
    """
    
    def __init__(self, elections_df):
        self.elections_raw = elections_df.copy()
        self.prosecutor_electoral_profiles = None
        
    def build_enhanced_electoral_profiles(self):
        """
        Build detailed electoral profiles distinguishing first run from subsequent runs
        """
        print("\n" + "="*80)
        print("BUILDING ENHANCED ELECTORAL PROFILES")
        print("="*80)
        
        profiles = []
        
        for cand_id, group in self.elections_raw.groupby('candidate_unique_identifier'):
            # Sort by year to establish temporal order
            group_sorted = group.sort_values('election_year')
            
            # Skip if no valid elections
            if len(group_sorted) == 0:
                continue
            
            # Basic identification
            first_row = group_sorted.iloc[0]
            profile = {
                'candidate_id': cand_id,
                'state': first_row['state'],
                'district': first_row['district'],
                'fname': first_row['cand_fname'],
                'lname': first_row['cand_lname'],
                'n_elections': len(group_sorted),
            }
            
            # ================================================================
            # FIRST RUN CHARACTERISTICS
            # ================================================================
            first_election = group_sorted.iloc[0]
            
            profile['first_run_year'] = first_election['election_year']
            profile['first_run_status'] = first_election['incum_chall']
            profile['first_run_party'] = first_election.get('party', np.nan)
            
            # Was first run contested?
            profile['first_run_contested_general'] = (
                first_election['general_contested'] == 'contested'
            )
            profile['first_run_contested_primary'] = (
                first_election['primary_contested'] == 'contested'
            )
            
            # First run margin (if contested and won)
            if first_election.get('winner_general') == 'W' and pd.notna(first_election.get('vote_percent_general')):
                profile['first_run_general_margin'] = first_election['vote_percent_general'] - 50.0
            else:
                profile['first_run_general_margin'] = np.nan
                
            # Did they win first run?
            profile['won_first_run'] = first_election.get('winner_general') == 'W'
            
            # Was first run close? (within 5pp)
            if pd.notna(profile['first_run_general_margin']):
                profile['first_run_close'] = abs(profile['first_run_general_margin']) <= 5.0
            else:
                profile['first_run_close'] = False
                
            # ================================================================
            # SUBSEQUENT RUNS (if they had more than one election)
            # ================================================================
            if len(group_sorted) > 1:
                subsequent = group_sorted.iloc[1:]
                
                profile['n_subsequent_runs'] = len(subsequent)
                
                # Were they challenged in subsequent runs?
                profile['challenged_as_incumbent_ever'] = (
                    (subsequent['incum_chall'] == 'I') & 
                    (subsequent['general_contested'] == 'contested')
                ).any()
                
                profile['n_times_challenged_as_incumbent'] = (
                    (subsequent['incum_chall'] == 'I') & 
                    (subsequent['general_contested'] == 'contested')
                ).sum()
                
                # Lost re-election?
                profile['lost_reelection_ever'] = (
                    (subsequent['incum_chall'] == 'I') & 
                    (subsequent['winner_general'] == 'L')
                ).any()
                
                # Close re-election races
                subsequent_margins = []
                for _, race in subsequent.iterrows():
                    if race['incum_chall'] == 'I' and pd.notna(race.get('vote_percent_general')):
                        margin = race['vote_percent_general'] - 50.0
                        subsequent_margins.append(margin)
                
                if subsequent_margins:
                    profile['closest_reelection_margin'] = min(subsequent_margins, key=abs)
                    profile['had_close_reelection'] = any(abs(m) <= 5.0 for m in subsequent_margins)
                else:
                    profile['closest_reelection_margin'] = np.nan
                    profile['had_close_reelection'] = False
                    
            else:
                # Only had one election (first run)
                profile['n_subsequent_runs'] = 0
                profile['challenged_as_incumbent_ever'] = False
                profile['n_times_challenged_as_incumbent'] = 0
                profile['lost_reelection_ever'] = False
                profile['closest_reelection_margin'] = np.nan
                profile['had_close_reelection'] = False
            
            # ================================================================
            # CAREER TRAJECTORY
            # ================================================================
            # Track the sequence of incum_chall values
            trajectory = '→'.join(group_sorted['incum_chall'].astype(str).tolist())
            profile['career_trajectory'] = trajectory
            
            # Common patterns
            profile['challenger_to_incumbent'] = (
                profile['first_run_status'] == 'C' and 
                (group_sorted['incum_chall'] == 'I').any()
            )
            profile['open_seat_to_incumbent'] = (
                profile['first_run_status'] == 'O' and 
                (group_sorted['incum_chall'] == 'I').any()
            )
            
            # ================================================================
            # AGGREGATE VARIABLES (for compatibility with existing analysis)
            # ================================================================
            profile['ever_ran_as_incumbent'] = (group_sorted['incum_chall'] == 'I').any()
            profile['ever_ran_as_challenger'] = (group_sorted['incum_chall'] == 'C').any()
            profile['ever_ran_in_open_seat'] = (group_sorted['incum_chall'] == 'O').any()
            
            profile['ever_contested_general'] = (
                group_sorted['general_contested'] == 'contested'
            ).any()
            profile['ever_contested_primary'] = (
                group_sorted['primary_contested'] == 'contested'
            ).any()
            
            # Closest margin across ALL elections
            all_margins = []
            for _, race in group_sorted.iterrows():
                if pd.notna(race.get('vote_percent_general')) and race.get('winner_general') in ['W', 'L']:
                    all_margins.append(race['vote_percent_general'] - 50.0)
            
            if all_margins:
                profile['closest_general_margin'] = min(all_margins, key=abs)
                profile['had_close_general'] = any(abs(m) <= 5.0 for m in all_margins)
            else:
                profile['closest_general_margin'] = np.nan
                profile['had_close_general'] = False
            
            profiles.append(profile)
        
        self.prosecutor_electoral_profiles = pd.DataFrame(profiles)
        
        print(f"\n✓ Built electoral profiles for {len(self.prosecutor_electoral_profiles)} prosecutors")
        print(f"\nFirst Run Status Distribution:")
        print(self.prosecutor_electoral_profiles['first_run_status'].value_counts())
        print(f"\nProportions:")
        print(self.prosecutor_electoral_profiles['first_run_status'].value_counts(normalize=True))
        
        return self
    
    def analyze_first_run_patterns(self):
        """
        Analyze how first run characteristics relate to outcomes
        """
        print("\n" + "="*80)
        print("FIRST RUN PATTERNS ANALYSIS")
        print("="*80)
        
        df = self.prosecutor_electoral_profiles
        
        # First run status and subsequent success
        print("\nFIRST RUN STATUS AND CAREER OUTCOMES:")
        print("-" * 80)
        
        for status in ['C', 'I', 'O']:
            status_df = df[df['first_run_status'] == status]
            if len(status_df) == 0:
                continue
            
            status_name = {'C': 'Challenger', 'I': 'Incumbent', 'O': 'Open Seat'}[status]
            
            print(f"\n{status_name} First Runs (n={len(status_df)}):")
            print(f"  Won first run: {status_df['won_first_run'].sum()}/{len(status_df)} ({status_df['won_first_run'].mean()*100:.1f}%)")
            print(f"  Contested in first run: {status_df['first_run_contested_general'].sum()}/{len(status_df)} ({status_df['first_run_contested_general'].mean()*100:.1f}%)")
            print(f"  Close first run: {status_df['first_run_close'].sum()}/{len(status_df)} ({status_df['first_run_close'].mean()*100:.1f}%)")
            
            # For those who had subsequent runs
            had_subsequent = status_df[status_df['n_subsequent_runs'] > 0]
            if len(had_subsequent) > 0:
                print(f"  Had subsequent runs: {len(had_subsequent)}/{len(status_df)} ({len(had_subsequent)/len(status_df)*100:.1f}%)")
                print(f"    → Challenged as incumbent: {had_subsequent['challenged_as_incumbent_ever'].sum()}/{len(had_subsequent)} ({had_subsequent['challenged_as_incumbent_ever'].mean()*100:.1f}%)")
                print(f"    → Lost re-election: {had_subsequent['lost_reelection_ever'].sum()}/{len(had_subsequent)} ({had_subsequent['lost_reelection_ever'].mean()*100:.1f}%)")
        
        # First run contestation and vulnerability
        print("\n\nFIRST RUN CONTESTATION AND SUBSEQUENT VULNERABILITY:")
        print("-" * 80)
        
        winners = df[df['won_first_run'] & (df['n_subsequent_runs'] > 0)]
        
        if len(winners) > 0:
            contested_first = winners[winners['first_run_contested_general']]
            uncontested_first = winners[~winners['first_run_contested_general']]
            
            if len(contested_first) > 0 and len(uncontested_first) > 0:
                print(f"\nContested First Run (n={len(contested_first)}):")
                print(f"  Challenged as incumbent: {contested_first['challenged_as_incumbent_ever'].mean()*100:.1f}%")
                print(f"  Lost re-election: {contested_first['lost_reelection_ever'].mean()*100:.1f}%")
                
                print(f"\nUncontested First Run (n={len(uncontested_first)}):")
                print(f"  Challenged as incumbent: {uncontested_first['challenged_as_incumbent_ever'].mean()*100:.1f}%")
                print(f"  Lost re-election: {uncontested_first['lost_reelection_ever'].mean()*100:.1f}%")
        
        # Close first run and subsequent outcomes
        print("\n\nCLOSE FIRST RUN AND SUBSEQUENT OUTCOMES:")
        print("-" * 80)
        
        close_first = winners[winners['first_run_close']]
        not_close_first = winners[~winners['first_run_close']]
        
        if len(close_first) > 0 and len(not_close_first) > 0:
            print(f"\nClose First Run (n={len(close_first)}):")
            print(f"  Challenged as incumbent: {close_first['challenged_as_incumbent_ever'].mean()*100:.1f}%")
            print(f"  Lost re-election: {close_first['lost_reelection_ever'].mean()*100:.1f}%")
            
            print(f"\nNot Close First Run (n={len(not_close_first)}):")
            print(f"  Challenged as incumbent: {not_close_first['challenged_as_incumbent_ever'].mean()*100:.1f}%")
            print(f"  Lost re-election: {not_close_first['lost_reelection_ever'].mean()*100:.1f}%")
        
        return self
    
    def analyze_challenger_pathway(self):
        """
        Deep dive into the challenger pathway
        """
        print("\n" + "="*80)
        print("CHALLENGER PATHWAY ANALYSIS")
        print("="*80)
        
        df = self.prosecutor_electoral_profiles
        
        challengers = df[df['first_run_status'] == 'C']
        
        if len(challengers) == 0:
            print("No challengers in dataset")
            return self
        
        print(f"\nTotal challengers: {len(challengers)}")
        print(f"\nSuccess rate:")
        print(f"  Won first challenge: {challengers['won_first_run'].sum()}/{len(challengers)} ({challengers['won_first_run'].mean()*100:.1f}%)")
        
        successful_challengers = challengers[challengers['won_first_run']]
        
        if len(successful_challengers) > 0:
            print(f"\nSuccessful challengers (n={len(successful_challengers)}):")
            print(f"  Had subsequent runs: {(successful_challengers['n_subsequent_runs'] > 0).sum()}/{len(successful_challengers)} ({(successful_challengers['n_subsequent_runs'] > 0).mean()*100:.1f}%)")
            
            with_subsequent = successful_challengers[successful_challengers['n_subsequent_runs'] > 0]
            if len(with_subsequent) > 0:
                print(f"\nAs incumbents (n={len(with_subsequent)}):")
                print(f"  Challenged: {with_subsequent['challenged_as_incumbent_ever'].mean()*100:.1f}%")
                print(f"  Lost re-election: {with_subsequent['lost_reelection_ever'].mean()*100:.1f}%")
                print(f"  Had close re-election: {with_subsequent['had_close_reelection'].mean()*100:.1f}%")
        
        # Compare to open seat winners
        open_seat = df[df['first_run_status'] == 'O']
        open_winners = open_seat[open_seat['won_first_run']]
        open_with_subsequent = open_winners[open_winners['n_subsequent_runs'] > 0]
        
        if len(open_with_subsequent) > 0 and len(with_subsequent) > 0:
            print(f"\n\nCOMPARISON: Challenger→Incumbent vs Open Seat→Incumbent:")
            print("-" * 80)
            print(f"\nChallenger→Incumbent (n={len(with_subsequent)}):")
            print(f"  Challenged as incumbent: {with_subsequent['challenged_as_incumbent_ever'].mean()*100:.1f}%")
            print(f"  Lost re-election: {with_subsequent['lost_reelection_ever'].mean()*100:.1f}%")
            
            print(f"\nOpen Seat→Incumbent (n={len(open_with_subsequent)}):")
            print(f"  Challenged as incumbent: {open_with_subsequent['challenged_as_incumbent_ever'].mean()*100:.1f}%")
            print(f"  Lost re-election: {open_with_subsequent['lost_reelection_ever'].mean()*100:.1f}%")
        
        return self
    
    def export_enhanced_profiles(self, output_path):
        """Export the enhanced electoral profiles"""
        self.prosecutor_electoral_profiles.to_csv(output_path, index=False)
        print(f"\n✓ Exported enhanced electoral profiles to: {output_path}")
        return self


# ================================================================================
# INTEGRATION WITH EXISTING ANALYZER
# ================================================================================

class IntegratedEnhancedAnalyzer(ProsecutorAnalyzer):
    """
    Extends ProsecutorAnalyzer with enhanced electoral variables
    """
    
    def __init__(self, data_loader: DataLoader):
        super().__init__(data_loader)
        self.data_loader = data_loader  # Store reference
        self.enhanced_electoral_analyzer = None
    
    def build_enhanced_electoral_data(self):
        """Build enhanced electoral profiles and merge with prosecutor data"""
        print_section("BUILDING ENHANCED ELECTORAL PROFILES")
        
        # Create enhanced electoral analyzer
        self.enhanced_electoral_analyzer = EnhancedElectoralAnalyzer(
            self.data_loader.df_elections
        )
        self.enhanced_electoral_analyzer.build_enhanced_electoral_profiles()
        
        # Get the enhanced profiles
        enhanced_profiles = self.enhanced_electoral_analyzer.prosecutor_electoral_profiles
        
        # Merge with matched prosecutors
        print("\nMerging enhanced electoral data with matched prosecutors...")
        
        # Create matching key
        enhanced_profiles['match_key'] = (
            enhanced_profiles['lname'].str.lower().str.strip() + '_' +
            enhanced_profiles['state'].str.lower().str.strip()
        )
        
        self.df_matched_all['match_key'] = (
            self.df_matched_all['lname'].str.lower().str.strip() + '_' +
            self.df_matched_all['state_name'].str.lower().str.strip()
        )
        
        # Merge
        enhanced_cols = [
            'match_key', 'first_run_status', 'first_run_contested_general', 
            'first_run_contested_primary', 'first_run_close', 'won_first_run',
            'n_subsequent_runs', 'challenged_as_incumbent_ever', 
            'n_times_challenged_as_incumbent', 'lost_reelection_ever',
            'closest_reelection_margin', 'had_close_reelection',
            'career_trajectory', 'challenger_to_incumbent', 'open_seat_to_incumbent'
        ]
        
        self.df_matched_all = self.df_matched_all.merge(
            enhanced_profiles[enhanced_cols],
            on='match_key',
            how='left',
            suffixes=('', '_enhanced')
        )
        
        # Update filtered dataset too
        self.df_matched_filtered = self.df_matched_all[
            self.df_matched_all['n_substantive'] >= Config.MIN_RATINGS_THRESHOLD
        ].copy()
        
        print(f"✓ Merged enhanced electoral data")
        print(f"  Prosecutors with first_run_status: {self.df_matched_all['first_run_status'].notna().sum()}")
        
        return self
    
    def analyze_first_run_and_familiarity(self):
        """Analyze how first run characteristics relate to familiarity"""
        print_section("FIRST RUN STATUS AND FAMILIARITY")
        
        df = self.df_matched_all[self.df_matched_all['first_run_status'].notna()]
        
        print("\nFamiliarity by First Run Status:")
        print("-" * 80)
        
        for status in ['C', 'I', 'O']:
            status_df = df[df['first_run_status'] == status]
            if len(status_df) > 0:
                status_name = {'C': 'Challenger', 'I': 'Incumbent', 'O': 'Open Seat'}[status]
                mean_fam = status_df['familiarity_rate'].mean()
                n = len(status_df)
                print(f"\n{status_name} (n={n}):")
                print(f"  Mean familiarity: {mean_fam:.1f}%")
        
        # First run contestation and familiarity
        print("\n\nFamiliarity by First Run Contestation:")
        print("-" * 80)
        
        contested = df[df['first_run_contested_general'] == True]
        uncontested = df[df['first_run_contested_general'] == False]
        
        if len(contested) > 0:
            print(f"\nContested first run (n={len(contested)}):")
            print(f"  Mean familiarity: {contested['familiarity_rate'].mean():.1f}%")
        
        if len(uncontested) > 0:
            print(f"\nUncontested first run (n={len(uncontested)}):")
            print(f"  Mean familiarity: {uncontested['familiarity_rate'].mean():.1f}%")
        
        return self
    
    def analyze_first_run_and_ideology(self):
        """Analyze relationship between first run characteristics and ideology - NOTABLES ONLY"""
        print_section("FIRST RUN STATUS AND IDEOLOGY")
        
        # NOTABLES ONLY - ideology scores not comparable across list types
        df = self.df_matched_filtered[
            (self.df_matched_filtered['first_run_status'].notna()) &
            (self.df_matched_filtered['is_notable'] == True)  # NOTABLES ONLY
        ]
        
        print("[NOTE: Analysis limited to notable prosecutors only - state list ideology ratings not comparable]")
        
        if len(df) == 0:
            print("No notable prosecutors with both ideology ratings and first run status")
            return self
        
        # Create ideology categories
        df['ideology_category'] = pd.cut(
            df['mean_rating'],
            bins=[0, 2, 4],
            labels=['Traditional (1-2)', 'Progressive (>2)']
        )
        
        print("\nFirst Run Status by Ideology:")
        print("-" * 80)
        
        crosstab = pd.crosstab(
            df['ideology_category'], 
            df['first_run_status'],
            normalize='index'
        ) * 100
        
        print(crosstab.round(1))
        
        # Challenger rates by ideology
        print("\n\nChallenger Entry Rates:")
        print("-" * 80)
        
        for cat in df['ideology_category'].dropna().unique():
            cat_df = df[df['ideology_category'] == cat]
            challenger_rate = (cat_df['first_run_status'] == 'C').mean() * 100
            n = len(cat_df)
            print(f"\n{cat} (n={n}):")
            print(f"  Entered as challenger: {challenger_rate:.1f}%")
        
        return self
    
    def run_enhanced_models(self):
        """Run models incorporating first run variables"""
        print_section("ENHANCED MULTIVARIATE MODELS")
        
        # Model with first run status
        df = self.df_matched_all[
            (self.df_matched_all['n_elections'] > 0) & 
            self.df_matched_all['first_run_status'].notna() &
            self.df_matched_all['familiarity_rate'].notna()
        ].copy()
        
        if len(df) > 30:
            print("\n" + "="*80)
            print("MODEL 1: First Run Status and Familiarity")
            print("="*80)
            
            # Create dummy variables for first run status
            df['first_run_challenger'] = (df['first_run_status'] == 'C').astype(int)
            df['first_run_open'] = (df['first_run_status'] == 'O').astype(int)
            # Incumbent is reference category
            
            formula = 'familiarity_rate ~ first_run_challenger + first_run_open + n_elections + first_run_contested_general'
            
            try:
                model = smf.ols(formula, data=df).fit()
                print(model.summary())
            except Exception as e:
                print(f"Model 1 failed: {e}")
        
        # Model with subsequent vulnerability
        df2 = self.df_matched_all[
            (self.df_matched_all['n_subsequent_runs'] > 0) & 
            self.df_matched_all['familiarity_rate'].notna()
        ].copy()
        
        if len(df2) > 30:
            print("\n" + "="*80)
            print("MODEL 2: First Run and Subsequent Vulnerability")
            print("="*80)
            
            df2['first_run_challenger'] = (df2['first_run_status'] == 'C').astype(int)
            df2['first_run_close'] = df2['first_run_close'].astype(int)
            
            formula = 'challenged_as_incumbent_ever ~ first_run_challenger + first_run_close + first_run_contested_general'
            
            try:
                from statsmodels.formula.api import logit
                model = logit(formula, data=df2).fit()
                print(model.summary())
            except Exception as e:
                print(f"Model 2 failed: {e}")
        
        # Model with ideology if available - NOTABLES ONLY
        # State prosecutor ideology ratings are not comparable (different respondent pools)
        df3 = self.df_matched_filtered[
            (self.df_matched_filtered['n_elections'] > 0) & 
            self.df_matched_filtered['first_run_status'].notna() &
            self.df_matched_filtered['mean_rating'].notna() &
            (self.df_matched_filtered['is_notable'] == True)  # NOTABLES ONLY
        ].copy()
        
        if len(df3) > 20:
            print("\n" + "="*80)
            print("MODEL 3: Ideology, First Run, and Familiarity (NOTABLE PROSECUTORS ONLY)")
            print("[NOTE: Limited to notables - state list ideology ratings not comparable]")
            print("="*80)
            
            df3['first_run_challenger'] = (df3['first_run_status'] == 'C').astype(int)
            
            formula = 'familiarity_rate ~ mean_rating + first_run_challenger + n_elections + first_run_contested_general'
            
            try:
                model = smf.ols(formula, data=df3).fit()
                print(model.summary())
            except Exception as e:
                print(f"Model 3 failed: {e}")
        
        return self


# ================================================================================
# MAIN EXECUTION
# ================================================================================

def main():
    """Main execution with enhanced analysis"""
    
    print("\n" + "="*80)
    print("ENHANCED PROSECUTOR ANALYSIS - FIRST RUN VS SUBSEQUENT CYCLES")
    print("="*80)
    
    # Update file paths to work with uploaded files
    # File paths
    SURVEY_FILE = 'PP+survey+draft_November+19,+2025_15.35.csv'
    ELECTION_FILE = 'elections_with_population.csv'
    OUTPUT_DIR = 'outputs/corrected'
    VIZ_DIR = 'outputs/corrected/visualizations'
    
    try:
        # Load data
        print("\nLoading data...")
        loader = DataLoader(Config.SURVEY_FILE, Config.ELECTION_FILE).load()
        
        # Build base prosecutor dataset
        print("\nBuilding base prosecutor dataset...")
        analyzer = IntegratedEnhancedAnalyzer(loader)
        analyzer.build_prosecutor_dataset()
        analyzer.match_with_elections()
        
        # Build and integrate enhanced electoral data
        analyzer.build_enhanced_electoral_data()
        
        # Run analyses
        analyzer.enhanced_electoral_analyzer.analyze_first_run_patterns()
        analyzer.enhanced_electoral_analyzer.analyze_challenger_pathway()
        
        # Integrated analyses
        analyzer.analyze_first_run_and_familiarity()
        analyzer.analyze_first_run_and_ideology()
        analyzer.run_enhanced_models()
        
        # Export
        analyzer.export_results(Config.OUTPUT_DIR)
        analyzer.enhanced_electoral_analyzer.export_enhanced_profiles(
            Path(Config.OUTPUT_DIR) / 'enhanced_electoral_profiles.csv'
        )
        
        print("\n" + "="*80)
        print("✅ ENHANCED ANALYSIS COMPLETE!")
        print("="*80)
        print(f"\nOutputs saved to: {Config.OUTPUT_DIR}/")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()
