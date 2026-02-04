"""
QUICK START SCRIPT - Progressive Prosecutor Survey Analysis
============================================================
Simplified version for basic analysis. Run this if you just want
the main results without all the detailed breakdowns.

Usage: python quick_start.py
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Configuration
INPUT_FILE = 'open-text.xlsx'  # Change this to your file path
OUTPUT_PREFIX = 'quick_'        # Prefix for output files

print("="*60)
print("PROGRESSIVE PROSECUTOR SURVEY - QUICK ANALYSIS")
print("="*60)

# Load data
print("\n1. Loading data...")
df = pd.read_excel(INPUT_FILE)
df = df.iloc[1:].reset_index(drop=True)  # Skip header row
df.columns = ['notes_on_terms', 'progressive_characteristics', 'impact_on_reform', 
              'position', 'age', 'gender', 'race', 'state']

# Basic stats
print(f"\n2. Dataset Overview:")
print(f"   Total responses: {len(df)}")
print(f"   Characteristics responses: {df['progressive_characteristics'].notna().sum()}")
print(f"   Impact responses: {df['impact_on_reform'].notna().sum()}")

# Count themes
print("\n3. Analyzing themes...")
responses = df['progressive_characteristics'].dropna()

themes = {
    'Rehabilitation': ['rehab', 'treatment', 'diversion'],
    'Reduce Incarceration': ['incarceration', 'prison', 'mass incarceration'],
    'Community Focus': ['community', 'victim', 'harm'],
    'Bail Reform': ['bail', 'pretrial'],
    'Police Accountability': ['police', 'misconduct'],
    'Racial Justice': ['racial', 'race', 'equity']
}

print("\n   Theme frequencies:")
theme_counts = {}
for theme, keywords in themes.items():
    count = sum(1 for r in responses if any(kw in str(r).lower() for kw in keywords))
    pct = (count / len(responses)) * 100
    theme_counts[theme] = count
    print(f"   - {theme}: {count} ({pct:.1f}%)")

# Create simple bar chart
print("\n4. Creating visualization...")
plt.figure(figsize=(10, 6))
plt.bar(theme_counts.keys(), theme_counts.values(), color='#3498db')
plt.xlabel('Theme', fontsize=12)
plt.ylabel('Number of Mentions', fontsize=12)
plt.title('Progressive Prosecutor Themes', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(f'{OUTPUT_PREFIX}themes.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Saved: {OUTPUT_PREFIX}themes.png")

# Save cleaned data
df.to_csv(f'{OUTPUT_PREFIX}data.csv', index=False)
print(f"   ✓ Saved: {OUTPUT_PREFIX}data.csv")

print("\n" + "="*60)
print("DONE! Check your output files.")
print("="*60)
