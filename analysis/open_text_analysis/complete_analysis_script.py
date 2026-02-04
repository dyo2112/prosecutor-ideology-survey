"""
Progressive Prosecutor Survey Analysis - Complete Reproduction Script
======================================================================
This script reproduces the entire thematic analysis of open-text responses
from the progressive prosecutor survey.

Author: Claude (Anthropic)
Date: October 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
from collections import Counter, defaultdict

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 100)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*80)
print("PROGRESSIVE PROSECUTOR SURVEY ANALYSIS")
print("="*80)
print("\nLoading data...")

# ==============================================================================
# 1. DATA LOADING AND CLEANING
# ==============================================================================

def load_and_clean_data(filepath):
    """Load Excel file and clean data."""
    df = pd.read_excel(filepath)
    
    # Skip first row (question text) and reset index
    df = df.iloc[1:].reset_index(drop=True)
    
    # Rename columns for clarity
    df.columns = ['notes_on_terms', 'progressive_characteristics', 'impact_on_reform', 
                  'position', 'age', 'gender', 'race', 'state']
    
    return df

# ==============================================================================
# 2. DESCRIPTIVE STATISTICS
# ==============================================================================

def print_dataset_overview(df):
    """Print comprehensive dataset overview."""
    print("\n" + "="*80)
    print("DATASET OVERVIEW")
    print("="*80)
    print(f"Total responses: {len(df)}")
    print(f"\nResponses by question:")
    print(f"  - Notes on terms: {df['notes_on_terms'].notna().sum()}")
    print(f"  - Progressive characteristics: {df['progressive_characteristics'].notna().sum()}")
    print(f"  - Impact on reform: {df['impact_on_reform'].notna().sum()}")
    
    print(f"\nRespondent demographics:")
    print(f"  Position distribution:")
    for pos, count in df['position'].value_counts().items():
        print(f"    {pos}: {count}")
    
    print(f"\n  Age distribution:")
    for age, count in df['age'].value_counts().items():
        print(f"    {age}: {count}")
    
    print(f"\n  Gender distribution:")
    for gender, count in df['gender'].value_counts().items():
        print(f"    {gender}: {count}")

# ==============================================================================
# 3. THEMATIC ANALYSIS
# ==============================================================================

def analyze_themes(df):
    """Analyze themes in progressive prosecutor characteristics."""
    print("\n" + "="*80)
    print("QUESTION 2: CHARACTERISTICS DEFINING PROGRESSIVE PROSECUTORS")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    print(f"Total responses: {len(responses)}\n")
    
    # Define themes and keywords
    themes = {
        'Rehabilitation/Treatment': ['rehab', 'treatment', 'diversion', 'restorative', 'therapeutic'],
        'Reduce Incarceration': ['reduce', 'decreas', 'lower', 'incarceration', 'mass incarceration', 'prison', 'jail'],
        'Bail Reform': ['bail', 'pretrial', 'pre-trial', 'detention'],
        'Sentencing Reform': ['sentenc', 'minimum', 'mandatory', 'lenient', 'lighter'],
        'Racial Justice/Equity': ['racial', 'race', 'equity', 'disparit', 'discrimination', 'bias'],
        'Transparency/Accountability': ['transparent', 'accountab', 'data', 'oversight'],
        'Police Accountability': ['police', 'misconduct', 'officer', 'law enforcement'],
        'Non-prosecution': ['decriminal', 'not prosecut', 'decline', 'dismiss', 'drop'],
        'Community Focus': ['community', 'victim', 'harm', 'public health', 'social'],
        'Drug Policy': ['drug', 'marijuana', 'cannabis', 'possession', 'substance'],
        'Charging Decisions': ['charg', 'discretion', 'selective'],
        'Conviction Integrity': ['wrongful', 'conviction integrity', 'exonerat', 'innocence']
    }
    
    # Count theme occurrences
    theme_counts = defaultdict(int)
    theme_examples = defaultdict(list)
    
    for idx, response in enumerate(responses):
        response_lower = str(response).lower()
        for theme, keywords in themes.items():
            if any(keyword in response_lower for keyword in keywords):
                theme_counts[theme] += 1
                if len(theme_examples[theme]) < 3:
                    theme_examples[theme].append(response[:200] + "..." if len(response) > 200 else response)
    
    # Sort by frequency
    sorted_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)
    
    print("THEME FREQUENCY:")
    for theme, count in sorted_themes:
        pct = (count / len(responses)) * 100
        print(f"  {theme}: {count} ({pct:.1f}%)")
    
    print("\n" + "="*80)
    print("REPRESENTATIVE EXAMPLES BY THEME:")
    print("="*80)
    for theme, count in sorted_themes[:5]:
        print(f"\n{theme.upper()} ({count} mentions):")
        for i, example in enumerate(theme_examples[theme][:2], 1):
            print(f"  {i}. \"{example}\"")
    
    return sorted_themes, themes

def analyze_by_position(df, themes):
    """Compare theme frequencies across professional positions."""
    print("\n" + "="*80)
    print("ANALYSIS BY PROFESSIONAL POSITION")
    print("="*80)
    
    main_positions = ['Prosecutor', 'Defense Attorney', 
                      'Academic (e.g., law professor, criminal justice researcher)']
    
    position_theme_data = {}
    
    for position in main_positions:
        subset = df[df['position'] == position]
        print(f"\n{position.upper()}")
        print("="*80)
        print(f"Total respondents: {len(subset)}")
        print(f"Q2 responses: {subset['progressive_characteristics'].notna().sum()}")
        print(f"Q3 responses: {subset['impact_on_reform'].notna().sum()}")
        
        responses = subset['progressive_characteristics'].dropna()
        
        # Simplified theme keywords for comparison
        simple_themes = {
            'Rehabilitation': ['rehab', 'treatment', 'diversion'],
            'Reduce Incarceration': ['reduce', 'decreas', 'incarceration', 'mass incarceration'],
            'Bail Reform': ['bail', 'pretrial'],
            'Racial Justice': ['racial', 'race', 'equity'],
            'Police Accountability': ['police', 'misconduct'],
            'Community': ['community', 'victim', 'harm']
        }
        
        theme_counts = defaultdict(int)
        for response in responses:
            response_lower = str(response).lower()
            for theme, keywords in simple_themes.items():
                if any(kw in response_lower for kw in keywords):
                    theme_counts[theme] += 1
        
        sorted_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\nTop themes (% of responses mentioning):")
        theme_pcts = {}
        for theme, count in sorted_themes:
            pct = (count / len(responses)) * 100 if len(responses) > 0 else 0
            theme_pcts[theme] = pct
            print(f"  {theme}: {pct:.1f}%")
        
        position_theme_data[position] = theme_pcts
        
        print(f"\nSample responses:")
        for i, resp in enumerate(list(responses)[:2], 1):
            print(f"  {i}. \"{resp[:200]}...\"" if len(str(resp)) > 200 else f"  {i}. \"{resp}\"")
    
    return position_theme_data

# ==============================================================================
# 4. IMPACT ANALYSIS
# ==============================================================================

def analyze_impact(df):
    """Analyze responses about impact on criminal justice reform."""
    print("\n" + "="*80)
    print("QUESTION 3: IMPACT ON CRIMINAL JUSTICE REFORM MOVEMENT")
    print("="*80)
    
    responses = df['impact_on_reform'].dropna()
    print(f"Total responses: {len(responses)}\n")
    
    # Sentiment keywords
    positive_keywords = ['positive', 'benefit', 'progress', 'improve', 'advance', 
                        'help', 'good', 'success', 'important', 'necessary']
    negative_keywords = ['negative', 'harm', 'hurt', 'damage', 'backlash', 'undermin', 
                        'problem', 'fail', 'poor', 'bad', 'worse']
    mixed_keywords = ['mixed', 'complicated', 'nuanced', 'depends', 'varies', 'both']
    
    positive_count = 0
    negative_count = 0
    mixed_count = 0
    positive_examples = []
    negative_examples = []
    mixed_examples = []
    
    for response in responses:
        response_lower = str(response).lower()
        has_positive = any(kw in response_lower for kw in positive_keywords)
        has_negative = any(kw in response_lower for kw in negative_keywords)
        has_mixed = any(kw in response_lower for kw in mixed_keywords)
        
        if has_mixed or (has_positive and has_negative):
            mixed_count += 1
            if len(mixed_examples) < 3:
                mixed_examples.append(response)
        elif has_positive:
            positive_count += 1
            if len(positive_examples) < 3:
                positive_examples.append(response)
        elif has_negative:
            negative_count += 1
            if len(negative_examples) < 3:
                negative_examples.append(response)
    
    print(f"SENTIMENT DISTRIBUTION:")
    print(f"  Positive: {positive_count} ({positive_count/len(responses)*100:.1f}%)")
    print(f"  Negative: {negative_count} ({negative_count/len(responses)*100:.1f}%)")
    print(f"  Mixed/Nuanced: {mixed_count} ({mixed_count/len(responses)*100:.1f}%)")
    print(f"  Neutral/Unclear: {len(responses)-positive_count-negative_count-mixed_count}")
    
    print("\n" + "="*80)
    print("EXAMPLE MIXED/NUANCED VIEWS:")
    for i, ex in enumerate(mixed_examples, 1):
        print(f"\n{i}. \"{ex[:300]}...\"" if len(ex) > 300 else f"\n{i}. \"{ex}\"")
    
    return {
        'positive': positive_count,
        'negative': negative_count,
        'mixed': mixed_count,
        'unclear': len(responses) - positive_count - negative_count - mixed_count
    }

# ==============================================================================
# 5. CRITICAL PERSPECTIVES
# ==============================================================================

def analyze_critical_perspectives(df):
    """Identify and analyze critical/skeptical responses."""
    print("\n" + "="*80)
    print("CRITICAL/SKEPTICAL PERSPECTIVES")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    
    critical_indicators = ['light on crime', 'soft on crime', 'let.*get away', 
                          'not prosecut', 'refuse', 'won\'t', 'don\'t', 'naive', 
                          'unrealistic', 'extreme', 'too far', 'radical']
    
    critical_responses = []
    for response in responses:
        response_str = str(response).lower()
        if any(re.search(pattern, response_str) for pattern in critical_indicators):
            critical_responses.append(response)
    
    print(f"Found {len(critical_responses)} responses with critical/skeptical language")
    print(f"({len(critical_responses)/len(responses)*100:.1f}% of all responses)\n")
    
    print("Examples:")
    for i, resp in enumerate(critical_responses[:5], 1):
        print(f"\n{i}. \"{resp[:350]}...\"" if len(str(resp)) > 350 else f"\n{i}. \"{resp}\"")
    
    return critical_responses

# ==============================================================================
# 6. SPECIFIC POLICY MENTIONS
# ==============================================================================

def analyze_specific_policies(df):
    """Count mentions of specific policies."""
    print("\n" + "="*80)
    print("SPECIFIC POLICY MENTIONS")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    
    policies = {
        'Cash bail elimination': ['cash bail', 'money bail', 'bail elimination'],
        'Drug decriminalization': ['decriminal.*drug', 'marijuana', 'cannabis', 'drug.*possession'],
        'Sentence enhancements': ['enhancement', 'sentencing enhancement', 'three strikes'],
        'Death penalty': ['death penalty', 'capital punishment', 'capital offense'],
        'Juvenile justice': ['juvenile', 'youth', 'children'],
        'Mental health courts': ['mental health', 'behavioral health', 'therapeutic'],
        'Restorative justice': ['restorative justice', 'restorative'],
        'Conviction review': ['conviction.*review', 'conviction integrity', 'wrongful conviction']
    }
    
    policy_counts = {}
    for policy, patterns in policies.items():
        count = sum(1 for r in responses if any(re.search(p, str(r).lower()) for p in patterns))
        policy_counts[policy] = count
        if count > 5:
            pct = count / len(responses) * 100
            print(f"  {policy}: {count} mentions ({pct:.1f}%)")
    
    return policy_counts

# ==============================================================================
# 7. WORD FREQUENCY ANALYSIS
# ==============================================================================

def analyze_word_frequencies(df):
    """Analyze most common words in responses."""
    print("\n" + "="*80)
    print("WORD FREQUENCY ANALYSIS")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    all_text = ' '.join([str(r).lower() for r in responses])
    
    # Stop words to exclude
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                  'of', 'with', 'by', 'from', 'as', 'is', 'are', 'was', 'were', 'be',
                  'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                  'would', 'could', 'should', 'may', 'might', 'must', 'can', 'that',
                  'this', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
                  'who', 'which', 'what', 'where', 'when', 'why', 'how', 'all', 'each',
                  'every', 'both', 'few', 'more', 'most', 'other', 'some', 'such'}
    
    words = re.findall(r'\b[a-z]{4,}\b', all_text)
    word_counts = Counter([w for w in words if w not in stop_words])
    
    print("\nTop 30 most common words (4+ letters, excluding stop words):")
    for word, count in word_counts.most_common(30):
        print(f"  {word}: {count}")
    
    return word_counts

# ==============================================================================
# 8. RESPONSE LENGTH ANALYSIS
# ==============================================================================

def analyze_response_lengths(df):
    """Analyze response length patterns."""
    print("\n" + "="*80)
    print("RESPONSE LENGTH ANALYSIS")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    
    char_lengths = [len(str(r)) for r in responses if not pd.isna(r)]
    word_lengths = [len(str(r).split()) for r in responses if not pd.isna(r)]
    
    print(f"\nCharacter counts:")
    print(f"  Mean: {np.mean(char_lengths):.0f}")
    print(f"  Median: {np.median(char_lengths):.0f}")
    print(f"  Min: {np.min(char_lengths)}")
    print(f"  Max: {np.max(char_lengths)}")
    
    print(f"\nWord counts:")
    print(f"  Mean: {np.mean(word_lengths):.0f}")
    print(f"  Median: {np.median(word_lengths):.0f}")
    print(f"  Min: {np.min(word_lengths)}")
    print(f"  Max: {np.max(word_lengths)}")
    
    # Categorize by length
    short = sum(1 for w in word_lengths if w < 20)
    medium = sum(1 for w in word_lengths if 20 <= w < 50)
    long = sum(1 for w in word_lengths if w >= 50)
    
    print(f"\nResponse categories:")
    print(f"  Brief (<20 words): {short} ({short/len(word_lengths)*100:.1f}%)")
    print(f"  Medium (20-49 words): {medium} ({medium/len(word_lengths)*100:.1f}%)")
    print(f"  Detailed (50+ words): {long} ({long/len(word_lengths)*100:.1f}%)")
    
    # By position
    positions = ['Prosecutor', 'Defense Attorney', 
                 'Academic (e.g., law professor, criminal justice researcher)']
    
    print("\n" + "="*80)
    print("RESPONSE PATTERNS BY POSITION")
    print("="*80)
    
    for position in positions:
        subset = df[df['position'] == position]
        pos_responses = subset['progressive_characteristics'].dropna()
        
        if len(pos_responses) > 0:
            pos_word_lengths = [len(str(r).split()) for r in pos_responses]
            print(f"\n{position}:")
            print(f"  Response rate: {len(pos_responses)}/{len(subset)} ({len(pos_responses)/len(subset)*100:.1f}%)")
            print(f"  Mean response length: {np.mean(pos_word_lengths):.1f} words")
            detailed = sum(1 for w in pos_word_lengths if w >= 50)
            print(f"  Detailed responses (50+ words): {detailed} ({detailed/len(pos_word_lengths)*100:.1f}%)")

# ==============================================================================
# 9. KEY PHRASES ANALYSIS
# ==============================================================================

def analyze_key_phrases(df):
    """Analyze frequency of key phrases."""
    print("\n" + "="*80)
    print("KEY PHRASES AND TERMINOLOGY")
    print("="*80)
    
    responses = df['progressive_characteristics'].dropna()
    
    key_phrases = {
        'mass incarceration': 0,
        'public safety': 0,
        'criminal justice reform': 0,
        'restorative justice': 0,
        'cash bail': 0,
        'community-based': 0,
        'evidence-based': 0,
        'root causes': 0,
        'systemic': 0,
        'data-driven': 0,
        'second chance': 0,
        'alternatives to incarceration': 0
    }
    
    for response in responses:
        if pd.isna(response):
            continue
        response_lower = str(response).lower()
        for phrase in key_phrases.keys():
            if phrase in response_lower:
                key_phrases[phrase] += 1
    
    print("\nPhrase frequencies:")
    sorted_phrases = sorted(key_phrases.items(), key=lambda x: x[1], reverse=True)
    for phrase, count in sorted_phrases:
        if count > 0:
            pct = count / len(responses) * 100
            print(f"  '{phrase}': {count} ({pct:.1f}%)")
    
    return key_phrases

# ==============================================================================
# 10. VISUALIZATION FUNCTIONS
# ==============================================================================

def create_overview_charts(df, sorted_themes):
    """Create overview visualization charts."""
    print("\n" + "="*80)
    print("CREATING VISUALIZATIONS")
    print("="*80)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Panel 1: Response rates by question
    response_data = {
        'Notes on\nTerms': df['notes_on_terms'].notna().sum(),
        'Progressive\nCharacteristics': df['progressive_characteristics'].notna().sum(),
        'Impact on\nReform': df['impact_on_reform'].notna().sum()
    }
    
    ax1 = axes[0, 0]
    bars = ax1.bar(response_data.keys(), response_data.values(), 
                   color=['#2ecc71', '#3498db', '#e74c3c'])
    ax1.set_ylabel('Number of Responses', fontsize=12)
    ax1.set_title('Response Rates by Question', fontsize=14, fontweight='bold')
    ax1.set_ylim(0, 300)
    for i, (k, v) in enumerate(response_data.items()):
        ax1.text(i, v + 5, str(v), ha='center', fontsize=11, fontweight='bold')
    
    # Panel 2: Professional position distribution
    ax2 = axes[0, 1]
    position_counts = df['position'].value_counts().head(5)
    colors_pos = sns.color_palette("viridis", len(position_counts))
    ax2.barh(range(len(position_counts)), position_counts.values, color=colors_pos)
    ax2.set_yticks(range(len(position_counts)))
    ax2.set_yticklabels([p.replace('(e.g., law professor, criminal justice researcher)', '').strip() 
                          for p in position_counts.index], fontsize=10)
    ax2.set_xlabel('Number of Respondents', fontsize=12)
    ax2.set_title('Sample Composition by Professional Role', fontsize=14, fontweight='bold')
    ax2.invert_yaxis()
    for i, v in enumerate(position_counts.values):
        ax2.text(v + 2, i, str(v), va='center', fontsize=10, fontweight='bold')
    
    # Panel 3: Age distribution
    ax3 = axes[1, 0]
    age_order = ['18-24 years old', '25-34 years old', '35-44 years old', 
                 '45-54 years old', '55-64 years old', '65+ years old']
    age_counts = df['age'].value_counts()
    age_data = [age_counts.get(age, 0) for age in age_order]
    age_labels = ['18-24', '25-34', '35-44', '45-54', '55-64', '65+']
    ax3.bar(age_labels, age_data, color='#9b59b6')
    ax3.set_ylabel('Number of Respondents', fontsize=12)
    ax3.set_xlabel('Age Group', fontsize=12)
    ax3.set_title('Age Distribution of Respondents', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    for i, v in enumerate(age_data):
        if v > 0:
            ax3.text(i, v + 2, str(v), ha='center', fontsize=10, fontweight='bold')
    
    # Panel 4: Theme frequency (top 8)
    ax4 = axes[1, 1]
    top_themes = dict(sorted_themes[:8])
    theme_labels = [t.replace('/', '\n') for t in top_themes.keys()]
    responses_count = df['progressive_characteristics'].notna().sum()
    theme_pcts = [(count/responses_count)*100 for count in top_themes.values()]
    
    ax4.barh(range(len(theme_pcts)), theme_pcts, color='#e67e22')
    ax4.set_yticks(range(len(theme_labels)))
    ax4.set_yticklabels(theme_labels, fontsize=10)
    ax4.set_xlabel('% of Responses Mentioning Theme', fontsize=12)
    ax4.set_title('Top Themes in Progressive Prosecutor Definitions', 
                  fontsize=14, fontweight='bold')
    ax4.invert_yaxis()
    for i, v in enumerate(theme_pcts):
        ax4.text(v + 0.5, i, f'{v:.1f}%', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('survey_overview_charts.png', dpi=300, bbox_inches='tight')
    print("✓ Overview charts saved: survey_overview_charts.png")
    plt.close()

def create_position_comparison_charts(df):
    """Create position comparison charts."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    positions = ['Prosecutor', 'Defense Attorney', 
                 'Academic (e.g., law professor, criminal justice researcher)']
    position_labels = ['Prosecutors\n(n=24)', 'Defense Attorneys\n(n=101)', 
                       'Academics\n(n=135)']
    themes = ['Rehabilitation', 'Reduce Incarceration', 'Community', 
              'Bail Reform', 'Police Accountability', 'Racial Justice']
    
    # Calculate percentages for each position
    position_data = {}
    for pos in positions:
        subset = df[df['position'] == pos]
        responses = subset['progressive_characteristics'].dropna()
        
        theme_keywords = {
            'Rehabilitation': ['rehab', 'treatment', 'diversion'],
            'Reduce Incarceration': ['reduce', 'decreas', 'incarceration', 'mass incarceration'],
            'Community': ['community', 'victim', 'harm'],
            'Bail Reform': ['bail', 'pretrial'],
            'Police Accountability': ['police', 'misconduct'],
            'Racial Justice': ['racial', 'race', 'equity']
        }
        
        theme_pcts = {}
        for theme, keywords in theme_keywords.items():
            count = sum(1 for r in responses if any(kw in str(r).lower() for kw in keywords))
            theme_pcts[theme] = (count / len(responses) * 100) if len(responses) > 0 else 0
        
        position_data[pos] = theme_pcts
    
    # Create grouped bar charts
    x = np.arange(len(themes))
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12', '#1abc9c']
    
    for i, (pos, label) in enumerate(zip(positions, position_labels)):
        values = [position_data[pos][theme] for theme in themes]
        axes[i].bar(x, values, color=colors)
        axes[i].set_ylabel('% Mentioning Theme', fontsize=11)
        axes[i].set_title(label, fontsize=13, fontweight='bold')
        axes[i].set_xticks(x)
        axes[i].set_xticklabels(themes, rotation=45, ha='right', fontsize=9)
        axes[i].set_ylim(0, 55)
        
        for j, v in enumerate(values):
            if v > 0:
                axes[i].text(j, v + 1, f'{v:.0f}%', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('position_comparison_charts.png', dpi=300, bbox_inches='tight')
    print("✓ Position comparison charts saved: position_comparison_charts.png")
    plt.close()

def create_impact_sentiment_chart(impact_data):
    """Create impact sentiment visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    impact_categories = ['Positive', 'Mixed/\nNuanced', 'Context-\nDependent', 'Negative']
    impact_values = [
        impact_data['positive'],
        impact_data['mixed'],
        impact_data['unclear'],
        impact_data['negative']
    ]
    impact_colors = ['#27ae60', '#f39c12', '#95a5a6', '#e74c3c']
    
    bars = ax.bar(impact_categories, impact_values, color=impact_colors)
    ax.set_ylabel('Number of Responses', fontsize=12)
    ax.set_title('Assessment of Progressive Prosecutor Movement Impact\n(Question 3, N=41)', 
                 fontsize=14, fontweight='bold')
    ax.set_ylim(0, 25)
    
    total = sum(impact_values)
    for i, v in enumerate(impact_values):
        pct = (v/total)*100 if total > 0 else 0
        ax.text(i, v + 0.5, f'{v}\n({pct:.0f}%)', ha='center', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('impact_sentiment_chart.png', dpi=300, bbox_inches='tight')
    print("✓ Impact sentiment chart saved: impact_sentiment_chart.png")
    plt.close()

# ==============================================================================
# 11. MAIN EXECUTION FUNCTION
# ==============================================================================

def main(filepath):
    """Main execution function."""
    
    # Load and clean data
    df = load_and_clean_data(filepath)
    df.to_csv('cleaned_responses.csv', index=False)
    print("✓ Cleaned data saved: cleaned_responses.csv")
    
    # Run all analyses
    print_dataset_overview(df)
    
    sorted_themes, themes = analyze_themes(df)
    
    position_theme_data = analyze_by_position(df, themes)
    
    impact_data = analyze_impact(df)
    
    analyze_critical_perspectives(df)
    
    analyze_specific_policies(df)
    
    analyze_word_frequencies(df)
    
    analyze_response_lengths(df)
    
    analyze_key_phrases(df)
    
    # Create visualizations
    create_overview_charts(df, sorted_themes)
    create_position_comparison_charts(df)
    create_impact_sentiment_chart(impact_data)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nFiles created:")
    print("  - cleaned_responses.csv (cleaned data)")
    print("  - survey_overview_charts.png (overview visualizations)")
    print("  - position_comparison_charts.png (position comparisons)")
    print("  - impact_sentiment_chart.png (impact assessment)")
    print("\nYou can now use these outputs for your research!")

# ==============================================================================
# 12. RUN THE SCRIPT
# ==============================================================================

if __name__ == "__main__":
    # Specify your input file path
    INPUT_FILE = 'open-text.xlsx'  # Change this to your file path
    
    # Run the complete analysis
    main(INPUT_FILE)
