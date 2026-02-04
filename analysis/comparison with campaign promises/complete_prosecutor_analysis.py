"""
COMPREHENSIVE PROSECUTOR PROGRESSIVENESS ANALYSIS
Compares survey perceptions vs. campaign promises for progressive classification

Features:
1. Match prosecutors between survey and campaign data
2. Compare progressive classifications
3. Analyze campaign promise features that predict mismatches
4. Analyze predictors of familiarity in survey data

Author: BERQ-J, UC Berkeley Law
Date: October 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from fuzzywuzzy import fuzz
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# CONFIGURATION
# =============================================================================

# File paths
SURVEY_FILE = '/mnt/user-data/uploads/da_analysis_summary.csv'
CAMPAIGN_FILE = '/mnt/user-data/uploads/16_FINAL_complete_dataset.csv'
OUTPUT_DIR = '/mnt/user-data/outputs/'

# Analysis parameters
SURVEY_THRESHOLD = 3.0  # Survey score > 3.0 = progressive
MATCH_THRESHOLD = 60    # Fuzzy matching threshold (0-100)

# Campaign promise columns to analyze
PROMISE_COLS = ['self_indentify', 'reform_diversion', 'not_pros', 'out_source', 
                'change', 'police_account', 'against_death', 'conviction_integrity']

# =============================================================================
# STATE MAPPING
# =============================================================================

STATE_MAP = {
    'CA': ['CA', 'california'], 'California': ['CA', 'california'],
    'NY': ['NY', 'new york'], 'New York': ['NY', 'new york'],
    'PA': ['PA', 'pennsylvania'], 'Pennsylvania': ['PA', 'pennsylvania'],
    'FL': ['FL', 'florida'], 'Florida': ['FL', 'florida'],
    'TX': ['TX', 'texas'], 'Texas': ['TX', 'texas'],
    'IL': ['IL', 'illinois'], 'Illinois': ['IL', 'illinois'],
    'MA': ['MA', 'massachusetts'], 'Massachusetts': ['MA', 'massachusetts'],
    'WA': ['WA', 'washington'], 'Washington': ['WA', 'washington'],
    'OR': ['OR', 'oregon'], 'Oregon': ['OR', 'oregon'],
    'MI': ['MI', 'michigan'], 'Michigan': ['MI', 'michigan'],
    'MN': ['MN', 'minnesota'], 'Minnesota': ['MN', 'minnesota'],
    'NC': ['NC', 'north carolina'], 'North Carolina': ['NC', 'north carolina'],
    'AZ': ['AZ', 'arizona'], 'Arizona': ['AZ', 'arizona'],
    'CO': ['CO', 'colorado'], 'Colorado': ['CO', 'colorado'],
    'GA': ['GA', 'georgia'], 'Georgia': ['GA', 'georgia'],
    'MD': ['MD', 'maryland'], 'Maryland': ['MD', 'maryland'],
    'MO': ['MO', 'missouri'], 'Missouri': ['MO', 'missouri'],
    'TN': ['TN', 'tennessee'], 'Tennessee': ['TN', 'tennessee'],
    'DC': ['DC', 'washington dc'], 'Washington, DC': ['DC', 'washington dc'],
    'IN': ['IN', 'indiana'], 'Indiana': ['IN', 'indiana'],
    'KS': ['KS', 'kansas'], 'Kansas': ['KS', 'kansas'],
    'UT': ['UT', 'utah'], 'Utah': ['UT', 'utah'],
    'LA': ['LA', 'louisiana'], 'Louisiana': ['LA', 'louisiana'],
    'OH': ['OH', 'ohio'], 'Ohio': ['OH', 'ohio'],
    'AL': ['AL', 'alabama'], 'Alabama': ['AL', 'alabama'],
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def extract_state(location):
    """Extract state from location string"""
    if ',' in location:
        state_part = location.split(',')[-1].strip()
        return STATE_MAP.get(state_part, [])
    return []

def parse_name(full_name):
    """Parse full name into first and last name"""
    parts = full_name.strip().split()
    if len(parts) >= 2:
        return parts[0], parts[-1]
    elif len(parts) == 1:
        return '', parts[0]
    return '', ''

def find_best_match(survey_row, campaign_df):
    """Find the best match for a survey candidate in campaign dataset"""
    first_name = survey_row['first_name'].lower().strip()
    last_name = survey_row['last_name'].lower().strip()
    state_options = survey_row['state_options']
    
    if not state_options:
        return None
    
    # Filter by state
    state_options_lower = [s.lower() if isinstance(s, str) else s for s in state_options]
    state_matches = campaign_df[
        campaign_df['state_clean'].str.lower().isin(state_options_lower)
    ].copy()
        
    if state_matches.empty:
        return None
    
    # Calculate name similarity scores
    state_matches['first_score'] = state_matches['first_name_clean'].apply(
        lambda x: fuzz.ratio(first_name, x) if pd.notna(x) else 0
    )
    state_matches['last_score'] = state_matches['last_name_clean'].apply(
        lambda x: fuzz.ratio(last_name, x) if pd.notna(x) else 0
    )
    
    # Combined score (last name weighted more)
    state_matches['total_score'] = (state_matches['last_score'] * 0.7 + 
                                     state_matches['first_score'] * 0.3)
    
    # Get best match
    best_idx = state_matches['total_score'].idxmax()
    best_match = state_matches.loc[best_idx]
    
    if best_match['total_score'] >= MATCH_THRESHOLD:
        # If multiple good matches, take most recent
        good_matches = state_matches[
            (state_matches['last_score'] >= 85) & 
            (state_matches['first_score'] >= 60)
        ]
        if len(good_matches) > 1:
            good_matches = good_matches.sort_values('election_year', ascending=False)
            return good_matches.iloc[0]
        return best_match
    
    return None

def calculate_kappa(confusion_matrix):
    """Calculate Cohen's Kappa"""
    n = confusion_matrix.sum()
    observed = np.trace(confusion_matrix) / n
    
    row_sums = confusion_matrix.sum(axis=1)
    col_sums = confusion_matrix.sum(axis=0)
    expected = np.sum(row_sums * col_sums) / (n ** 2)
    
    if expected == 1:
        return 0
    return (observed - expected) / (1 - expected)

# =============================================================================
# MAIN ANALYSIS
# =============================================================================

def main():
    print("="*100)
    print("COMPREHENSIVE PROSECUTOR PROGRESSIVENESS ANALYSIS")
    print("="*100)
    print()
    
    # -------------------------------------------------------------------------
    # 1. LOAD DATA
    # -------------------------------------------------------------------------
    print("Step 1: Loading datasets...")
    survey_df = pd.read_csv(SURVEY_FILE)
    campaign_df = pd.read_csv(CAMPAIGN_FILE)
    print(f"  Survey data: {len(survey_df)} prosecutors")
    print(f"  Campaign data: {len(campaign_df)} candidates")
    print()
    
    # -------------------------------------------------------------------------
    # 2. PREPARE DATA
    # -------------------------------------------------------------------------
    print("Step 2: Preparing data...")
    
    # Parse survey names and states
    survey_df['first_name'], survey_df['last_name'] = zip(*survey_df['Name'].apply(parse_name))
    survey_df['state_options'] = survey_df['Location'].apply(extract_state)
    survey_df['Survey_Progressive'] = (survey_df['Mean_Score'] > SURVEY_THRESHOLD).astype(int)
    
    # Clean campaign data
    campaign_df['first_name_clean'] = campaign_df['cand_fname'].fillna('').str.lower().str.strip()
    campaign_df['last_name_clean'] = campaign_df['cand_lname'].fillna('').str.lower().str.strip()
    campaign_df['state_clean'] = campaign_df['state'].astype(str).str.strip()
    
    print(f"  Survey threshold: >{SURVEY_THRESHOLD} = progressive")
    print(f"  Match threshold: {MATCH_THRESHOLD}% similarity")
    print()
    
    # -------------------------------------------------------------------------
    # 3. PERFORM MATCHING
    # -------------------------------------------------------------------------
    print("Step 3: Matching prosecutors...")
    
    results = []
    for idx, survey_row in survey_df.iterrows():
        match = find_best_match(survey_row, campaign_df)
        
        result = {
            'Name': survey_row['Name'],
            'Location': survey_row['Location'],
            'Survey_Mean_Score': survey_row['Mean_Score'],
            'Survey_Progressive': survey_row['Survey_Progressive'],
            'Familiarity_Rate': survey_row['Familiarity_Rate'],
            'Substantive_Ratings': survey_row['Substantive_Ratings'],
            'Matched': match is not None
        }
        
        if match is not None:
            result.update({
                'Campaign_FirstName': match['cand_fname'],
                'Campaign_LastName': match['cand_lname'],
                'Campaign_State': match['state'],
                'Campaign_Year': match['election_year'],
                'Campaign_Progressive': int(match['is_progressive']),
                'Agreement': int(survey_row['Survey_Progressive'] == match['is_progressive']),
                'Match_Score': match['total_score'],
                # Add campaign promise columns
                'self_indentify': match['self_indentify'],
                'reform_diversion': match['reform_diversion'],
                'not_pros': match['not_pros'],
                'out_source': match['out_source'],
                'change': match['change'],
                'police_account': match['police_account'],
                'against_death': match['against_death'],
                'conviction_integrity': match['conviction_integrity']
            })
        else:
            result.update({
                'Campaign_FirstName': None,
                'Campaign_LastName': None,
                'Campaign_State': None,
                'Campaign_Year': None,
                'Campaign_Progressive': None,
                'Agreement': None,
                'Match_Score': None,
                'self_indentify': None,
                'reform_diversion': None,
                'not_pros': None,
                'out_source': None,
                'change': None,
                'police_account': None,
                'against_death': None,
                'conviction_integrity': None
            })
        
        results.append(result)
    
    results_df = pd.DataFrame(results)
    matched_df = results_df[results_df['Matched'] == True].copy()
    
    print(f"  Successfully matched: {len(matched_df)}/{len(survey_df)} ({len(matched_df)/len(survey_df)*100:.1f}%)")
    print()
    
    # Verify Bragg was matched
    bragg_match = matched_df[matched_df['Name'].str.contains('Bragg', case=False)]
    if not bragg_match.empty:
        print(f"  [CHECK] Verified: Alvin Bragg successfully matched!")
        print(f"    Survey: Progressive={bragg_match.iloc[0]['Survey_Progressive']} (Score={bragg_match.iloc[0]['Survey_Mean_Score']:.2f})")
        print(f"    Campaign: Progressive={bragg_match.iloc[0]['Campaign_Progressive']}")
        print()
    
    # Save results
    results_df.to_csv(OUTPUT_DIR + 'matched_prosecutors_complete.csv', index=False)
    
    # -------------------------------------------------------------------------
    # 4. CALCULATE BASIC STATISTICS
    # -------------------------------------------------------------------------
    print("Step 4: Calculating agreement statistics...")
    
    # Classification counts
    both_prog = ((matched_df['Survey_Progressive'] == 1) & 
                (matched_df['Campaign_Progressive'] == 1)).sum()
    both_not = ((matched_df['Survey_Progressive'] == 0) & 
               (matched_df['Campaign_Progressive'] == 0)).sum()
    survey_only = ((matched_df['Survey_Progressive'] == 1) & 
                  (matched_df['Campaign_Progressive'] == 0)).sum()
    campaign_only = ((matched_df['Survey_Progressive'] == 0) & 
                    (matched_df['Campaign_Progressive'] == 1)).sum()
    
    total_agreement = both_prog + both_not
    agreement_rate = total_agreement / len(matched_df)
    
    # Cohen's Kappa
    confusion = np.array([[both_not, campaign_only], [survey_only, both_prog]])
    kappa = calculate_kappa(confusion)
    
    # Chi-square test
    chi2, chi_p, dof, _ = stats.chi2_contingency(confusion)
    
    # McNemar's test
    if survey_only + campaign_only > 0:
        mcnemar_stat = (abs(survey_only - campaign_only) - 1)**2 / (survey_only + campaign_only)
        mcnemar_p = 1 - stats.chi2.cdf(mcnemar_stat, 1)
    else:
        mcnemar_stat, mcnemar_p = 0, 1.0
    
    print(f"  Agreement: {agreement_rate*100:.1f}% ({total_agreement}/{len(matched_df)})")
    print(f"  Cohen's Kappa: Îº = {kappa:.3f}")
    print(f"  Chi-square: p = {chi_p:.4f}")
    print()
    
    # -------------------------------------------------------------------------
    # 5. ANALYZE CAMPAIGN PROMISES BY MISMATCH TYPE
    # -------------------------------------------------------------------------
    print("Step 5: Analyzing campaign promises by classification type...")
    print()
    
    # Define groups
    matched_df['Classification_Type'] = 'Unknown'
    matched_df.loc[(matched_df['Survey_Progressive'] == 1) & 
                   (matched_df['Campaign_Progressive'] == 1), 'Classification_Type'] = 'Both Progressive'
    matched_df.loc[(matched_df['Survey_Progressive'] == 0) & 
                   (matched_df['Campaign_Progressive'] == 0), 'Classification_Type'] = 'Both Not Progressive'
    matched_df.loc[(matched_df['Survey_Progressive'] == 1) & 
                   (matched_df['Campaign_Progressive'] == 0), 'Classification_Type'] = 'Survey Only'
    matched_df.loc[(matched_df['Survey_Progressive'] == 0) & 
                   (matched_df['Campaign_Progressive'] == 1), 'Classification_Type'] = 'Campaign Only'
    
    # Calculate mean campaign promises by group
    promise_summary = []
    for group in ['Both Progressive', 'Both Not Progressive', 'Survey Only', 'Campaign Only']:
        group_df = matched_df[matched_df['Classification_Type'] == group]
        if len(group_df) > 0:
            row = {'Group': group, 'N': len(group_df)}
            for col in PROMISE_COLS:
                row[col] = group_df[col].mean()
            promise_summary.append(row)
    
    promise_df = pd.DataFrame(promise_summary)
    print("CAMPAIGN PROMISES BY CLASSIFICATION TYPE:")
    print(promise_df.round(3).to_string(index=False))
    print()
    
    # Statistical tests comparing Campaign Only vs Survey Only
    campaign_only_df = matched_df[matched_df['Classification_Type'] == 'Campaign Only']
    survey_only_df = matched_df[matched_df['Classification_Type'] == 'Survey Only']
    
    if len(campaign_only_df) > 0 and len(survey_only_df) > 0:
        print("CAMPAIGN ONLY vs SURVEY ONLY - Statistical Comparisons:")
        print("-" * 80)
        for col in PROMISE_COLS:
            camp_vals = campaign_only_df[col].dropna()
            surv_vals = survey_only_df[col].dropna()
            if len(camp_vals) > 0 and len(surv_vals) > 0:
                t_stat, p_val = stats.ttest_ind(camp_vals, surv_vals)
                camp_mean = camp_vals.mean()
                surv_mean = surv_vals.mean()
                diff = camp_mean - surv_mean
                sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
                print(f"  {col:20s}: Campaign={camp_mean:.3f}, Survey={surv_mean:.3f}, Diff={diff:+.3f}, p={p_val:.4f} {sig}")
        print()
    
    # Logistic regression: What campaign promises predict being "Campaign Only"
    # (i.e., progressive in campaign but not in survey)
    print("LOGISTIC REGRESSION: Predicting 'Campaign Only' Classification")
    print("-" * 80)
    
    # Create binary outcome: 1 = Campaign Only, 0 = All Others
    matched_df['Is_Campaign_Only'] = (matched_df['Classification_Type'] == 'Campaign Only').astype(int)
    
    # Prepare data for logistic regression
    X = matched_df[PROMISE_COLS].fillna(0)
    y = matched_df['Is_Campaign_Only']
    
    if y.sum() >= 2:  # Need at least 2 positive cases
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_scaled, y)
        
        # Print coefficients
        coef_df = pd.DataFrame({
            'Feature': PROMISE_COLS,
            'Coefficient': model.coef_[0],
            'Odds_Ratio': np.exp(model.coef_[0])
        }).sort_values('Coefficient', ascending=False)
        
        print(coef_df.to_string(index=False))
        print(f"\nModel Accuracy: {model.score(X_scaled, y):.3f}")
        print()
    else:
        print("  Insufficient cases for logistic regression")
        print()
    
    # -------------------------------------------------------------------------
    # 6. ANALYZE FAMILIARITY PREDICTORS
    # -------------------------------------------------------------------------
    print("Step 6: Analyzing predictors of familiarity...")
    print()
    
    # Correlations with familiarity
    print("CORRELATIONS WITH FAMILIARITY RATE:")
    print("-" * 80)
    
    corr_vars = ['Survey_Mean_Score', 'Survey_Progressive', 'Substantive_Ratings']
    if 'Campaign_Progressive' in matched_df.columns:
        corr_vars.append('Campaign_Progressive')
    
    for var in corr_vars:
        if var in matched_df.columns:
            corr, p_val = stats.pearsonr(matched_df['Familiarity_Rate'], 
                                         matched_df[var].fillna(matched_df[var].mean()))
            sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
            print(f"  {var:25s}: r = {corr:+.3f}, p = {p_val:.4f} {sig}")
    print()
    
    # Familiarity by classification type
    print("FAMILIARITY BY CLASSIFICATION TYPE:")
    print("-" * 80)
    fam_by_group = matched_df.groupby('Classification_Type')['Familiarity_Rate'].agg(['mean', 'std', 'count'])
    print(fam_by_group.round(2))
    print()
    
    # Linear regression for familiarity
    print("LINEAR REGRESSION: Predicting Familiarity Rate")
    print("-" * 80)
    
    # Create design matrix
    X_fam = matched_df[['Survey_Mean_Score', 'Survey_Progressive', 
                         'Campaign_Progressive']].fillna(0)
    y_fam = matched_df['Familiarity_Rate']
    
    from sklearn.linear_model import LinearRegression
    lr_model = LinearRegression()
    lr_model.fit(X_fam, y_fam)
    
    fam_coef_df = pd.DataFrame({
        'Feature': ['Survey_Mean_Score', 'Survey_Progressive', 'Campaign_Progressive'],
        'Coefficient': lr_model.coef_
    })
    
    print(fam_coef_df.to_string(index=False))
    print(f"R-squared: {lr_model.score(X_fam, y_fam):.3f}")
    print(f"Intercept: {lr_model.intercept_:.3f}")
    print()
    
    # -------------------------------------------------------------------------
    # 7. CREATE VISUALIZATIONS
    # -------------------------------------------------------------------------
    print("Step 7: Creating visualizations...")
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 300
    
    # Main figure with 6 panels
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)
    
    # Panel 1: Confusion Matrix
    ax1 = fig.add_subplot(gs[0:2, 0:2])
    annotations = np.empty_like(confusion, dtype=object)
    for i in range(2):
        for j in range(2):
            count = confusion[i, j]
            pct = count / len(matched_df) * 100
            annotations[i, j] = f'{count}\n({pct:.1f}%)'
    
    sns.heatmap(confusion, annot=annotations, fmt='', cmap='RdYlGn', cbar=True, ax=ax1,
               xticklabels=['Not Progressive\n(Campaign)', 'Progressive\n(Campaign)'],
               yticklabels=['Not Progressive\n(Survey)', 'Progressive\n(Survey)'],
               annot_kws={'size': 16, 'weight': 'bold'},
               vmin=0, vmax=max(both_prog, 10), square=True)
    
    ax1.set_title(f'Classification Agreement Matrix (n={len(matched_df)})', 
                 fontsize=16, fontweight='bold', pad=20)
    ax1.text(0.5, -0.12, f'Agreement: {agreement_rate*100:.1f}% | Îº = {kappa:.3f}',
            transform=ax1.transAxes, fontsize=14, ha='center', fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    # Panel 2: Campaign Promises Heatmap
    ax2 = fig.add_subplot(gs[0, 2])
    promise_matrix = promise_df.set_index('Group')[PROMISE_COLS].T
    sns.heatmap(promise_matrix, annot=True, fmt='.2f', cmap='YlOrRd', 
                cbar_kws={'label': 'Mean Value'}, ax=ax2, vmin=0, vmax=1)
    ax2.set_title('Campaign Promises\nby Group', fontsize=13, fontweight='bold')
    ax2.set_xlabel('')
    ax2.set_ylabel('')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    plt.setp(ax2.get_yticklabels(), rotation=0, fontsize=9)
    
    # Panel 3: Familiarity by Classification
    ax3 = fig.add_subplot(gs[1, 2])
    fam_data = [matched_df[matched_df['Classification_Type'] == group]['Familiarity_Rate'].values 
                for group in ['Both Progressive', 'Both Not Progressive', 'Survey Only', 'Campaign Only']]
    bp = ax3.boxplot(fam_data, labels=['Both\nProg', 'Both\nNot', 'Survey\nOnly', 'Campaign\nOnly'],
                     patch_artist=True, showmeans=True)
    colors = ['#2ecc71', '#95a5a6', '#3498db', '#e74c3c']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax3.set_ylabel('Familiarity Rate (%)', fontweight='bold')
    ax3.set_title('Familiarity by\nClassification Type', fontsize=13, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Panel 4: Survey Score Distribution by Campaign Classification
    ax4 = fig.add_subplot(gs[2, 0])
    camp_prog_scores = matched_df[matched_df['Campaign_Progressive'] == 1]['Survey_Mean_Score']
    camp_not_scores = matched_df[matched_df['Campaign_Progressive'] == 0]['Survey_Mean_Score']
    ax4.hist([camp_not_scores, camp_prog_scores], bins=15, alpha=0.6, 
            label=['Campaign Not Prog', 'Campaign Prog'], color=['#e74c3c', '#2ecc71'])
    ax4.axvline(x=SURVEY_THRESHOLD, color='purple', linestyle='--', linewidth=2, 
               label=f'Threshold ({SURVEY_THRESHOLD})')
    ax4.set_xlabel('Survey Mean Score', fontweight='bold')
    ax4.set_ylabel('Frequency', fontweight='bold')
    ax4.set_title('Survey Score Distribution\nby Campaign Classification', fontsize=13, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Panel 5: Most Distinctive Campaign Promises (Campaign Only vs Survey Only)
    ax5 = fig.add_subplot(gs[2, 1])
    if len(campaign_only_df) > 0 and len(survey_only_df) > 0:
        diffs = []
        for col in PROMISE_COLS:
            camp_mean = campaign_only_df[col].mean()
            surv_mean = survey_only_df[col].mean()
            diffs.append(camp_mean - surv_mean)
        
        colors_bar = ['#e74c3c' if d > 0 else '#3498db' for d in diffs]
        y_pos = np.arange(len(PROMISE_COLS))
        ax5.barh(y_pos, diffs, color=colors_bar, alpha=0.7)
        ax5.set_yticks(y_pos)
        ax5.set_yticklabels(PROMISE_COLS, fontsize=9)
        ax5.set_xlabel('Difference (Campaign Only - Survey Only)', fontweight='bold', fontsize=10)
        ax5.set_title('Campaign Promise Differences:\nCampaign Only vs Survey Only', 
                     fontsize=13, fontweight='bold')
        ax5.axvline(x=0, color='black', linestyle='-', linewidth=1)
        ax5.grid(True, alpha=0.3, axis='x')
    
    # Panel 6: Statistics Summary
    ax6 = fig.add_subplot(gs[2, 2])
    ax6.axis('off')
    
    stats_text = f"""KEY STATISTICS
    
Match Rate: {len(matched_df)}/{len(survey_df)} ({len(matched_df)/len(survey_df)*100:.1f}%)

AGREEMENT:
  Overall: {agreement_rate*100:.1f}%
  Cohen's Îº: {kappa:.3f}
  
CLASSIFICATION:
  Both Prog: {both_prog}
  Both Not: {both_not}
  Survey Only: {survey_only}
  Campaign Only: {campaign_only}
  
TESTS:
  Ï‡Â²: p={chi_p:.4f} {'*' if chi_p<0.05 else ''}
  McNemar: p={mcnemar_p:.4f}"""
    
    ax6.text(0.05, 0.5, stats_text, fontsize=11, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.savefig(OUTPUT_DIR + 'comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: comprehensive_analysis.png")
    
    # Additional detailed figure for campaign promises
    fig2, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # Panel 1: Campaign promises by all groups
    ax = axes[0, 0]
    promise_matrix_full = promise_df.set_index('Group')[PROMISE_COLS]
    x = np.arange(len(PROMISE_COLS))
    width = 0.2
    for i, group in enumerate(promise_matrix_full.index):
        offset = (i - 1.5) * width
        values = promise_matrix_full.loc[group].values
        color = ['#2ecc71', '#95a5a6', '#3498db', '#e74c3c'][i]
        ax.bar(x + offset, values, width, label=group, alpha=0.7, color=color)
    ax.set_ylabel('Mean Value', fontweight='bold')
    ax.set_title('Campaign Promises by Classification Type', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(PROMISE_COLS, rotation=45, ha='right')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 1)
    
    # Panel 2: Scatter - Familiarity vs Survey Score
    ax = axes[0, 1]
    colors_scatter = ['#2ecc71' if x == 1 else '#e74c3c' for x in matched_df['Survey_Progressive']]
    ax.scatter(matched_df['Survey_Mean_Score'], matched_df['Familiarity_Rate'], 
              c=colors_scatter, alpha=0.6, s=100, edgecolors='black', linewidth=0.5)
    ax.axvline(x=SURVEY_THRESHOLD, color='purple', linestyle='--', linewidth=2, alpha=0.5)
    ax.set_xlabel('Survey Mean Score', fontweight='bold')
    ax.set_ylabel('Familiarity Rate (%)', fontweight='bold')
    ax.set_title('Familiarity vs Survey Score', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='#2ecc71', label='Survey Progressive'),
                      Patch(facecolor='#e74c3c', label='Survey Not Progressive')]
    ax.legend(handles=legend_elements, loc='best')
    
    # Panel 3: Heatmap of correlations
    ax = axes[1, 0]
    corr_vars_full = ['Survey_Mean_Score', 'Survey_Progressive', 'Campaign_Progressive', 
                      'Familiarity_Rate', 'Substantive_Ratings'] + PROMISE_COLS
    corr_matrix = matched_df[corr_vars_full].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, ax=ax, cbar_kws={'label': 'Correlation'}, 
                vmin=-1, vmax=1, square=True)
    ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    
    # Panel 4: Agreement breakdown pie
    ax = axes[1, 1]
    categories = ['Both\nProgressive', 'Both Not\nProgressive', 'Survey\nOnly', 'Campaign\nOnly']
    values = [both_prog, both_not, survey_only, campaign_only]
    colors_pie = ['#2ecc71', '#95a5a6', '#3498db', '#e74c3c']
    wedges, texts, autotexts = ax.pie(values, labels=categories, autopct='%1.1f%%',
                                        colors=colors_pie, explode=(0.05, 0.05, 0.05, 0.05),
                                        startangle=90, textprops={'fontsize': 10, 'weight': 'bold'})
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(12)
    ax.set_title('Classification Agreement Breakdown', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR + 'detailed_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: detailed_analysis.png")
    
    plt.close('all')
    print()
    
    # -------------------------------------------------------------------------
    # 8. SAVE DETAILED REPORTS
    # -------------------------------------------------------------------------
    print("Step 8: Saving detailed reports...")
    
    # Save promise summary
    promise_df.to_csv(OUTPUT_DIR + 'campaign_promises_by_group.csv', index=False)
    
    # Save detailed text report
    with open(OUTPUT_DIR + 'comprehensive_analysis_report.txt', 'w') as f:
        f.write("COMPREHENSIVE PROSECUTOR PROGRESSIVENESS ANALYSIS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Date: October 2025\n")
        f.write(f"Researcher: BERQ-J, UC Berkeley Law\n\n")
        
        f.write("SAMPLE\n")
        f.write("-"*80 + "\n")
        f.write(f"Total prosecutors: {len(survey_df)}\n")
        f.write(f"Successfully matched: {len(matched_df)} ({len(matched_df)/len(survey_df)*100:.1f}%)\n")
        f.write(f"Unmatched: {len(survey_df) - len(matched_df)}\n\n")
        
        f.write("AGREEMENT\n")
        f.write("-"*80 + "\n")
        f.write(f"Overall: {agreement_rate*100:.1f}% ({total_agreement}/{len(matched_df)})\n")
        f.write(f"Cohen's Kappa: {kappa:.3f}\n")
        f.write(f"  Both Progressive: {both_prog} ({both_prog/len(matched_df)*100:.1f}%)\n")
        f.write(f"  Both Not Progressive: {both_not} ({both_not/len(matched_df)*100:.1f}%)\n")
        f.write(f"  Survey Only: {survey_only} ({survey_only/len(matched_df)*100:.1f}%)\n")
        f.write(f"  Campaign Only: {campaign_only} ({campaign_only/len(matched_df)*100:.1f}%)\n\n")
        
        f.write("CAMPAIGN PROMISES BY CLASSIFICATION TYPE\n")
        f.write("-"*80 + "\n")
        f.write(promise_df.to_string(index=False))
        f.write("\n\n")
        
        f.write("FAMILIARITY ANALYSIS\n")
        f.write("-"*80 + "\n")
        f.write(fam_by_group.to_string())
        f.write("\n\n")
        
        f.write("MATCHED PROSECUTORS BY CATEGORY\n")
        f.write("-"*80 + "\n\n")
        
        for group in ['Both Progressive', 'Both Not Progressive', 'Survey Only', 'Campaign Only']:
            group_df = matched_df[matched_df['Classification_Type'] == group]
            f.write(f"\n{group.upper()} (n={len(group_df)}):\n")
            f.write("-"*80 + "\n")
            for _, row in group_df.iterrows():
                f.write(f"  {row['Name']:<35s} {row['Location']:<35s} Survey={row['Survey_Mean_Score']:.2f}, Fam={row['Familiarity_Rate']:.1f}%\n")
    
    print(f"  Saved: comprehensive_analysis_report.txt")
    print(f"  Saved: campaign_promises_by_group.csv")
    print(f"  Saved: matched_prosecutors_complete.csv")
    print()
    
    # -------------------------------------------------------------------------
    # 9. FINAL SUMMARY
    # -------------------------------------------------------------------------
    print("="*100)
    print("ANALYSIS COMPLETE!")
    print("="*100)
    print()
    print("KEY FINDINGS:")
    print(f"  - Matched {len(matched_df)}/{len(survey_df)} prosecutors ({len(matched_df)/len(survey_df)*100:.1f}%)")
    print(f"  - Agreement rate: {agreement_rate*100:.1f}%")
    print(f"  - Cohen's Kappa: {kappa:.3f}")
    print(f"  - Chi-square test: p = {chi_p:.4f} {'(significant)' if chi_p < 0.05 else ''}")
    print()
    
    # Print most distinctive promises for Campaign Only
    if len(campaign_only_df) > 0 and len(survey_only_df) > 0:
        print("MOST DISTINCTIVE CAMPAIGN PROMISES (Campaign Only vs Survey Only):")
        diffs_dict = {}
        for col in PROMISE_COLS:
            diff = campaign_only_df[col].mean() - survey_only_df[col].mean()
            diffs_dict[col] = diff
        
        sorted_diffs = sorted(diffs_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        for col, diff in sorted_diffs[:5]:
            direction = "higher" if diff > 0 else "lower"
            print(f"  - {col}: Campaign Only {direction} by {abs(diff):.3f}")
    print()
    
    print("FILES SAVED:")
    print(f"  1. comprehensive_analysis.png")
    print(f"  2. detailed_analysis.png")
    print(f"  3. comprehensive_analysis_report.txt")
    print(f"  4. campaign_promises_by_group.csv")
    print(f"  5. matched_prosecutors_complete.csv")
    print()

# =============================================================================
# RUN ANALYSIS
# =============================================================================

if __name__ == "__main__":
    main()
