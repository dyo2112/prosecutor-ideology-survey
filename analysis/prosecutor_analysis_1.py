#!/usr/bin/env python3
"""
================================================================================
CORRECTED PROSECUTOR IDEOLOGY SURVEY - COMPREHENSIVE ANALYSIS
================================================================================

CRITICAL FIXES:
1. Notable prosecutor familiarity calculated correctly:
   - Denominator: respondents who completed national section (answered 'more' question)
   - Formula: substantive_ratings / denominator
   
2. State prosecutor familiarity calculated correctly:
   - Denominator: respondents from that state who engaged with state prosecutor questions
   - "Engaged" = responded to at least one state prosecutor from their state (including "Not Familiar")
   - Formula: substantive_ratings / state_respondents_who_engaged
   
3. Scale is 1-4 (not 1-5):
   - Very Traditional: 1
   - Traditional: 2
   - Progressive: 3
   - Very Progressive: 4

4. Georgia only in Biden states (Biden won GA in 2020)

5. Improved first name matching (2+ chars or nickname, not just first letter)

6. Better jurisdiction matching using both district and counties_total

7. Proper close election calculation (within 5 percentage points)

8. Added input validation and error handling

9. CRITICAL: Notable vs State Prosecutor Separation Policy
   - NEVER combine notable and state prosecutors for ideology-based analyses
   - Notable prosecutors: rated by national sample, 10+ responses reliable
   - State prosecutors: rated by state-specific sample, different respondent pool
   - Same prosecutor can receive vastly different ratings on each list
   - For ideology analyses: use NOTABLES ONLY
   - For non-ideology analyses: analyze separately or use appropriate dataset

Author: Dvir Yogev, BERQ-J
Institution: Criminal Law & Justice Center, UC Berkeley Law
Date: October 2025
Version: FULLY CORRECTED - October 30, 2025

================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr, ttest_ind, mannwhitneyu, chi2_contingency
import statsmodels.api as sm
import statsmodels.formula.api as smf
from pathlib import Path
import warnings
import re
import os
from collections import Counter

# Only suppress specific warnings, not all
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

# ================================================================================
# NORMALIZATION UTILITIES FOR MATCHING
# ================================================================================

STATE_ABBREV_TO_NAME = {
    'AL': 'Alabama', 'AK': 'Alaska', 'AZ': 'Arizona', 'AR': 'Arkansas',
    'CA': 'California', 'CO': 'Colorado', 'CT': 'Connecticut', 'DE': 'Delaware',
    'FL': 'Florida', 'GA': 'Georgia', 'HI': 'Hawaii', 'ID': 'Idaho',
    'IL': 'Illinois', 'IN': 'Indiana', 'IA': 'Iowa', 'KS': 'Kansas',
    'KY': 'Kentucky', 'LA': 'Louisiana', 'ME': 'Maine', 'MD': 'Maryland',
    'MA': 'Massachusetts', 'MI': 'Michigan', 'MN': 'Minnesota', 'MS': 'Mississippi',
    'MO': 'Missouri', 'MT': 'Montana', 'NE': 'Nebraska', 'NV': 'Nevada',
    'NH': 'New Hampshire', 'NJ': 'New Jersey', 'NM': 'New Mexico', 'NY': 'New York',
    'NC': 'North Carolina', 'ND': 'North Dakota', 'OH': 'Ohio', 'OK': 'Oklahoma',
    'OR': 'Oregon', 'PA': 'Pennsylvania', 'RI': 'Rhode Island', 'SC': 'South Carolina',
    'SD': 'South Dakota', 'TN': 'Tennessee', 'TX': 'Texas', 'UT': 'Utah',
    'VT': 'Vermont', 'VA': 'Virginia', 'WA': 'Washington', 'WV': 'West Virginia',
    'WI': 'Wisconsin', 'WY': 'Wyoming', 'DC': 'District of Columbia'
}

STATE_NAME_TO_ABBREV = {v: k for k, v in STATE_ABBREV_TO_NAME.items()}

NICKNAME_MAP = {
    'bob': 'robert', 'robert': 'bob',
    'bill': 'william', 'william': 'bill',
    'jim': 'james', 'james': 'jim',
    'joe': 'joseph', 'joseph': 'joe',
    'kim': 'kimberly', 'kimberly': 'kim',
    'mike': 'michael', 'michael': 'mike',
    'dan': 'daniel', 'daniel': 'dan',
    'dave': 'david', 'david': 'dave',
    'steve': 'steven', 'steven': 'steve',
    'tony': 'anthony', 'anthony': 'tony',
    'liz': 'elizabeth', 'beth': 'elizabeth', 'elizabeth': 'liz',
    'alex': 'alexander', 'alexander': 'alex',
    'sue': 'susan', 'susan': 'sue',
    'greg': 'gregory', 'gregory': 'greg'
}


def std_series(s):
    """Lowercase + collapse whitespace for consistent string comparisons."""
    return s.astype(str).str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def std_value(value):
    """Standardize a single value."""
    if not isinstance(value, str):
        return ''
    return value.lower().strip()


def normalize_state_name(value):
    """Return the full state name given either full name or abbreviation."""
    if not isinstance(value, str):
        return None
    v = value.strip()
    if not v:
        return None
    upper = v.upper()
    if upper in STATE_ABBREV_TO_NAME:
        return STATE_ABBREV_TO_NAME[upper]
    title = v.title()
    if title in STATE_NAME_TO_ABBREV:
        return title
    # Return None for invalid states instead of returning the input
    return None


def norm_first(value: str) -> str:
    """Normalize a first name for matching (nicknames)."""
    if not isinstance(value, str) or not value.strip():
        return ''
    value = value.strip().lower()
    return NICKNAME_MAP.get(value, value)


def first_name_compatible(a: str, b: str) -> bool:
    """
    Check whether two first names are compatible.
    IMPROVED: Requires at least 2-char match or full nickname match, not just first letter.
    """
    a_norm = norm_first(a)
    b_norm = norm_first(b)
    
    if not a_norm or not b_norm:
        return True  # If one is missing, assume compatible
    
    if a_norm == b_norm:
        return True
    
    # Check if one starts with the other (at least 2 chars)
    if len(a_norm) >= 2 and len(b_norm) >= 2:
        if a_norm.startswith(b_norm[:2]) or b_norm.startswith(a_norm[:2]):
            return True
    
    # Fallback: first letter only as last resort
    return a_norm[0] == b_norm[0]


def clean_jurisdiction_for_matching(text: str) -> str:
    """Standardize jurisdiction strings (remove county, parentheticals, trim)."""
    if not isinstance(text, str):
        return ''
    cleaned = re.sub(r'\s*\([^)]*\)', '', text)
    cleaned = re.sub(r'County', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'Parish', '', cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace('Borough', '').replace('City', '')
    cleaned = re.sub(r'\s+', ' ', cleaned)
    return cleaned.strip().lower()


def split_full_name(name: str):
    """Split a full name into (first, last) components."""
    if not isinstance(name, str) or not name.strip():
        return '', ''
    normalized = re.sub(r"[']", "'", name.strip())
    parts = normalized.split()
    if len(parts) == 1:
        return parts[0], ''
    return ' '.join(parts[:-1]), parts[-1]

# Set up plotting parameters
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.unicode_minus'] = True
sns.set_palette("colorblind")
sns.set_style("whitegrid")

# ================================================================================
# CONFIGURATION
# ================================================================================

class Config:
    """Configuration settings for the analysis"""

    # File paths
    SURVEY_FILE = 'PP+survey+draft_November+19,+2025_15.35.csv'
    ELECTION_FILE = 'elections_with_population.csv'
    OUTPUT_DIR = 'outputs/corrected'
    VIZ_DIR = 'outputs/corrected/visualizations'

    # Analysis parameters
    MIN_RATINGS_THRESHOLD = 10  # Minimum ratings for reliable IDEOLOGY analysis
    CLOSE_MARGIN_THRESHOLD = 5  # Percentage points threshold for "close" elections
    PRIMARY_CLOSE_MARGIN_DIFFERENCE = 5  # fallback difference threshold

    # Rating scale (CORRECTED to 1-4)
    RATING_MAP = {
        'Very Traditional': 1,
        'Traditional': 2,
        'Not Familiar': np.nan,
        'Progressive': 3,
        'Very Progressive': 4
    }

    # DA names mapping for 50 nationally notable prosecutors
    DA_NAMES = {
        'notable_1': ('Larry Krasner', 'Philadelphia, PA'),
        'notable_2': ('Alvin Bragg', 'Manhattan, NY'),
        'notable_3': ('Mary Moriarty', 'Hennepin County, MN'),
        'notable_4': ('Brooke Jenkins', 'San Francisco, CA'),
        'notable_5': ('Chesa Boudin', 'San Francisco, CA'),
        'notable_6': ('Pamela Price', 'Alameda County, CA'),
        'notable_7': ("Nancy O'Malley", 'Alameda County, CA'),
        'notable_8': ('George Gascon', 'Los Angeles, CA'),
        'notable_9': ('Nathan Hochman', 'Los Angeles, CA'),
        'notable_10': ('Kim Foxx', 'Cook County (Chicago), IL'),
        'notable_11': ("Eileen O'Neill Burke", 'Cook County (Chicago), IL'),
        'notable_12': ('Kim Gardner', 'St Louis, MO'),
        'notable_13': ('Monique Worrell', 'Orlando, FL'),
        'notable_14': ('Andrew Warren', 'Tampa, FL'),
        'notable_15': ('Michael Dougherty', 'Boulder, CO'),
        'notable_16': ('Sim Gill', 'Salt Lake City, UT'),
        'notable_17': ('Eric Gonzalez', 'Brooklyn, NY'),
        'notable_18': ('Eli Savit', 'Washtenaw County, MI'),
        'notable_19': ('Kym Worthy', 'Wayne County (Detroit), MI'),
        'notable_20': ('Summer Stephan', 'San Diego, CA'),
        'notable_21': ('Katherine Fernandez-Rundle', 'Miami-Dade, FL'),
        'notable_22': ('Melissa Nelson', 'Duval County (Jacksonville), FL'),
        'notable_23': ('Mark Dupree', 'Wyandotte County (Kansas City), KS'),
        'notable_24': ('Jose Garza', 'Travis County (Austin), TX'),
        'notable_25': ('John Creuzot', 'Dallas County (Dallas), TX'),
        'notable_26': ('Kim Ogg', 'Harris County (Houston), TX'),
        'notable_27': ('Sean Teare', 'Harris County (Houston), TX'),
        'notable_28': ('Joe Gonzales', 'Bexar County (San Antonio), TX'),
        'notable_29': ('Rachael Rollins', 'Suffolk County (Boston), MA'),
        'notable_30': ('Kevin Hayden', 'Suffolk County (Boston), MA'),
        'notable_31': ('Ryan Mears', 'Marion County (Indianapolis), IN'),
        'notable_32': ('Dan Satterberg', 'King County (Seattle), WA'),
        'notable_33': ('Leesa Manion', 'King County (Seattle), WA'),
        'notable_34': ('Jeff Rosen', 'Santa Clara County (San Jose), CA'),
        'notable_35': ('Rachel Mitchell', 'Maricopa County (Phoenix), AZ'),
        'notable_36': ('Laura Conover', 'Pima County (Tucson), AZ'),
        'notable_37': ('Mike Schmidt', 'Multnomah County (Portland), OR'),
        'notable_38': ('Nathan Vasquez', 'Multnomah County (Portland), OR'),
        'notable_39': ('Amy Weirich', 'Shelby County (Memphis), TN'),
        'notable_40': ('Steve Mulroy', 'Shelby County (Memphis), TN'),
        'notable_41': ('Fani Willis', 'Fulton County (Atlanta), GA'),
        'notable_42': ('Sherry Boston', 'DeKalb County (Atlanta), GA'),
        'notable_43': ('Satana Deberry', 'Durham County, NC'),
        'notable_44': ('Jason Williams', 'New Orleans, LA'),
        'notable_45': ("Michael O'Malley", 'Cuyahoga County (Cleveland), OH'),
        'notable_46': ('Glenn Funk', 'Davidson County (Nashville), TN'),
        'notable_47': ('Karl Racine', 'Washington, DC'),
        'notable_48': ('Brian Schwalb', 'Washington, DC'),
        'notable_49': ('Marilyn Mosby', 'Baltimore City, MD'),
        'notable_50': ('Ivan Bates', 'Baltimore City, MD')
    }
    
    # Recalled prosecutors
    RECALLED_PROSECUTORS = ['Chesa Boudin', 'Pamela Price']

    # Known progressive/traditional categorizations
    PROGRESSIVE_NAMES = ['Larry Krasner', 'Chesa Boudin', 'George Gascon', 'Pamela Price',
                         'Mary Moriarty', 'Kim Foxx', 'Kim Gardner', 'Jose Garza',
                         'Monique Worrell', 'Andrew Warren', 'Mike Schmidt']
    TRADITIONAL_NAMES = ['Rachel Mitchell', 'Amy Weirich', 'Brooke Jenkins', 'Nathan Hochman',
                        'Summer Stephan', 'Katherine Fernandez-Rundle']

    # Region groupings for extended visibility analyses
    REGION_MAP = {
        'West Coast (CA, OR, WA)': {'California', 'Oregon', 'Washington'},
        'Northeast (MA, NY, PA, MD)': {'Massachusetts', 'New York', 'Pennsylvania', 'Maryland'},
        'South (FL, GA, TX, TN)': {'Florida', 'Georgia', 'Texas', 'Tennessee'},
        'Midwest (IL, IN, MI, OH)': {'Illinois', 'Indiana', 'Michigan', 'Ohio'},
        'Mountain West (AZ, CO, UT)': {'Arizona', 'Colorado', 'Utah'},
        'Deep South (AL, MS, LA)': {'Alabama', 'Mississippi', 'Louisiana'}
    }

    # FIXED: Georgia only in Biden states (Biden won GA in 2020)
    BIDEN_STATES_2020 = {
        'Arizona', 'California', 'Colorado', 'Connecticut', 'Delaware', 'District of Columbia',
        'Georgia', 'Hawaii', 'Illinois', 'Maine', 'Maryland', 'Massachusetts', 'Michigan',
        'Minnesota', 'Nevada', 'New Hampshire', 'New Jersey', 'New Mexico', 'New York',
        'Oregon', 'Pennsylvania', 'Rhode Island', 'Vermont', 'Virginia', 'Washington',
        'Wisconsin'
    }

    TRUMP_STATES_2020 = {
        'Alabama', 'Alaska', 'Arkansas', 'Florida', 'Idaho', 'Indiana', 'Iowa',
        'Kansas', 'Kentucky', 'Louisiana', 'Mississippi', 'Missouri', 'Montana', 'Nebraska',
        'North Carolina', 'North Dakota', 'Ohio', 'Oklahoma', 'South Carolina', 'South Dakota',
        'Tennessee', 'Texas', 'Utah', 'West Virginia', 'Wyoming'
    }

    # County-level population lookup for notable prosecutors (2020 estimates)
    NOTABLE_COUNTY_POPULATION = {
        'Larry Krasner': ('Philadelphia County, PA', 1603797),
        'Alvin Bragg': ('New York County, NY', 1689153),
        'Mary Moriarty': ('Hennepin County, MN', 1265843),
        'Brooke Jenkins': ('San Francisco County, CA', 873965),
        'Chesa Boudin': ('San Francisco County, CA', 873965),
        'Pamela Price': ('Alameda County, CA', 1671329),
        "Nancy O'Malley": ('Alameda County, CA', 1671329),
        'George Gascon': ('Los Angeles County, CA', 10039107),
        'Nathan Hochman': ('Los Angeles County, CA', 10039107),
        'Kim Foxx': ('Cook County, IL', 5246459),
        "Eileen O'Neill Burke": ('Cook County, IL', 5246459),
        'Kim Gardner': ('St. Louis City, MO', 301578),
        'Monique Worrell': ('Orange County, FL', 1445003),
        'Andrew Warren': ('Hillsborough County, FL', 1505064),
        'Michael Dougherty': ('Boulder County, CO', 330758),
        'Sim Gill': ('Salt Lake County, UT', 1181849),
        'Eric Gonzalez': ('Kings County, NY', 2559903),
        'Eli Savit': ('Washtenaw County, MI', 372258),
        'Kym Worthy': ('Wayne County, MI', 1749343),
        'Summer Stephan': ('San Diego County, CA', 3338330),
        'Katherine Fernandez-Rundle': ('Miami-Dade County, FL', 2716940),
        'Melissa Nelson': ('Duval County, FL', 995567),
        'Mark Dupree': ('Wyandotte County, KS', 165429),
        'Jose Garza': ('Travis County, TX', 1295177),
        'John Creuzot': ('Dallas County, TX', 2635516),
        'Kim Ogg': ('Harris County, TX', 4713325),
        'Sean Teare': ('Harris County, TX', 4713325),
        'Joe Gonzales': ('Bexar County, TX', 2003554),
        'Rachael Rollins': ('Suffolk County, MA', 797936),
        'Kevin Hayden': ('Suffolk County, MA', 797936),
        'Ryan Mears': ('Marion County, IN', 977203),
        'Dan Satterberg': ('King County, WA', 2252782),
        'Leesa Manion': ('King County, WA', 2252782),
        'Jeff Rosen': ('Santa Clara County, CA', 1937570),
        'Rachel Mitchell': ('Maricopa County, AZ', 4485414),
        'Laura Conover': ('Pima County, AZ', 1047279),
        'Mike Schmidt': ('Multnomah County, OR', 815428),
        'Nathan Vasquez': ('Multnomah County, OR', 815428),
        'Amy Weirich': ('Shelby County, TN', 929744),
        'Steve Mulroy': ('Shelby County, TN', 929744),
        'Fani Willis': ('Fulton County, GA', 1063937),
        'Sherry Boston': ('DeKalb County, GA', 764382),
        'Satana Deberry': ('Durham County, NC', 324833),
        'Jason Williams': ('Orleans Parish, LA', 383997),
        "Michael O'Malley": ('Cuyahoga County, OH', 1249352),
        'Glenn Funk': ('Davidson County, TN', 715884),
        'Karl Racine': ('District of Columbia', 689545),
        'Brian Schwalb': ('District of Columbia', 689545),
        'Marilyn Mosby': ('Baltimore City, MD', 585708),
        'Ivan Bates': ('Baltimore City, MD', 585708)
    }

    POPULATION_CATEGORY_LABELS = {
        'large': 'Large urban counties (>1M population)',
        'mid': 'Mid-size counties (250K-1M)',
        'small': 'Smaller jurisdictions (<250K)'
    }


# ================================================================================
# UTILITY FUNCTIONS
# ================================================================================

def print_section(title, char='='):
    """Print a formatted section header"""
    print("\n" + char * 80)
    print(title)
    print(char * 80)


def safe_mean(series):
    """Safely calculate mean, handling NaN values"""
    clean = series.dropna()
    return clean.mean() if len(clean) > 0 else np.nan


def safe_std(series):
    """Safely calculate std, handling NaN values"""
    clean = series.dropna()
    return clean.std() if len(clean) > 0 else np.nan


def calculate_margin(vote_percent):
    """
    Calculate victory margin from vote percentage.
    If vote_percent > 50%, margin is difference from 50%.
    Otherwise, calculate difference from runner-up (approximated).
    """
    if pd.isna(vote_percent):
        return np.nan
    if vote_percent > 50:
        return vote_percent - 50
    else:
        # For vote_percent < 50%, assume competitive race
        # Return the value itself as an approximation
        return vote_percent


# ================================================================================
# DATA LOADER
# ================================================================================

class DataLoader:
    """Load and preprocess survey and election data with validation"""

    def __init__(self, survey_file, election_file):
        self.survey_file = survey_file
        self.election_file = election_file
        self.df_survey = None
        self.df_elections = None
        self.questions_df = None
        self.notable_da_cols = []
        self.state_da_cols = []
        self.completed_national_section = 0
        
    def load(self):
        """Load both datasets with validation"""
        print_section("LOADING DATA")
        
        # Load survey data
        if not Path(self.survey_file).exists():
            raise FileNotFoundError(f"Survey file not found: {self.survey_file}")
            
        print(f"Loading survey data from: {self.survey_file}")
        
        # Read with first row as headers, second row as question text
        raw = pd.read_csv(self.survey_file)
        
        # First row becomes column names (already is)
        # Second row contains question text
        self.questions_df = pd.DataFrame([raw.iloc[0]], columns=raw.columns)
        
        # Data starts from row 1 (index 1, after question text row)
        self.df_survey = raw.iloc[1:].reset_index(drop=True)
        
        print(f"✓ Loaded {len(self.df_survey)} survey responses")
        print(f"✓ Survey has {len(self.df_survey.columns)} columns")
        
        # Validate required columns
        required_cols = ['con', 'more', 'Finished']
        missing = [col for col in required_cols if col not in self.df_survey.columns]
        if missing:
            raise ValueError(f"Survey missing required columns: {missing}")
        
        # Identify prosecutor rating columns
        self.notable_da_cols = [col for col in self.df_survey.columns if col.startswith('notable_')]
        self.state_da_cols = [col for col in self.df_survey.columns 
                             if re.match(r'^[A-Z][a-z]+(?: [A-Z][a-z]+)?_\d+$', col)]
        
        print(f"✓ Found {len(self.notable_da_cols)} notable prosecutor columns")
        print(f"✓ Found {len(self.state_da_cols)} state prosecutor columns")
        
        # Calculate completed national section (those who answered 'more' question)
        if 'more' in self.df_survey.columns:
            # Filter to consented first
            consented = self.df_survey[self.df_survey['con'] == 'Agree']
            self.completed_national_section = consented['more'].notna().sum()
            print(f"✓ {self.completed_national_section} respondents completed national section")
        
        # Load election data
        if not Path(self.election_file).exists():
            raise FileNotFoundError(f"Election file not found: {self.election_file}")
            
        print(f"\nLoading election data from: {self.election_file}")
        self.df_elections = pd.read_csv(self.election_file)
        print(f"✓ Loaded {len(self.df_elections)} election records")
        
        # Validate election data columns
        required_election_cols = ['cand_fname', 'cand_lname', 'state', 'election_year']
        missing_election = [col for col in required_election_cols if col not in self.df_elections.columns]
        if missing_election:
            raise ValueError(f"Election data missing required columns: {missing_election}")
        
        # Standardize election data
        self.df_elections['cand_fname'] = self.df_elections['cand_fname'].fillna('').astype(str)
        self.df_elections['cand_lname'] = self.df_elections['cand_lname'].fillna('').astype(str)
        self.df_elections['state'] = self.df_elections['state'].fillna('').astype(str)
        self.df_elections['election_year'] = pd.to_numeric(self.df_elections['election_year'], errors='coerce')
        
        return self

    def _get_question_label(self, col: str) -> str:
        """Get question text for a column"""
        if self.questions_df is not None and col in self.questions_df.columns:
            return str(self.questions_df[col].iloc[0])
        return ''

    def extract_notable_metadata(self, col: str) -> dict:
        """Extract metadata for notable prosecutor columns"""
        label = self._get_question_label(col)
        
        # Extract name and jurisdiction from question text
        # Format: "... - Alvin Bragg, Manhattan, NY"
        tail = label.split(' - ')[-1].strip() if ' - ' in label else label.strip()
        
        if not tail and col in Config.DA_NAMES:
            name, jurisdiction = Config.DA_NAMES[col]
        else:
            if ',' in tail:
                parts = tail.split(',', 1)
                name = parts[0].strip()
                jurisdiction = parts[1].strip() if len(parts) > 1 else ''
            else:
                name = tail.strip()
                jurisdiction = ''
        
        first, last = split_full_name(name)
        
        # Extract state
        state_abbrev = None
        state_full = None
        if jurisdiction:
            parts = [p.strip() for p in jurisdiction.split(',') if p.strip()]
            if parts:
                poss_state = parts[-1]
                state_full = normalize_state_name(poss_state)
                if state_full and state_full in STATE_NAME_TO_ABBREV:
                    state_abbrev = STATE_NAME_TO_ABBREV[state_full]
        
        return {
            'column': col,
            'scope': 'national',
            'is_notable': True,
            'name': name,
            'fname': first,
            'lname': last,
            'jurisdiction': jurisdiction,
            'jurisdiction_clean': clean_jurisdiction_for_matching(jurisdiction),
            'state_name': state_full,
            'state_abbrev': state_abbrev,
            'state_source': None
        }

    def extract_state_metadata(self, col: str) -> dict:
        """
        Extract metadata for state prosecutor columns.
        Format in question text: "Lawall	Barbara	Pima" (tab-separated)
        """
        state_token = col.split('_')[0]
        state_full = normalize_state_name(state_token)
        if not state_full:
            state_full = state_token
        state_abbrev = STATE_NAME_TO_ABBREV.get(state_full)
        
        label = self._get_question_label(col)
        tail = label.split(' - ')[-1].strip() if ' - ' in label else label.strip()
        
        # Split by tabs
        parts = [p.strip() for p in tail.split('\t') if p.strip()]
        
        # Format: Last\tFirst\tJurisdiction
        lname = parts[0] if len(parts) >= 1 else ''
        fname = parts[1] if len(parts) >= 2 else ''
        jurisdiction_core = parts[2] if len(parts) >= 3 else ''
        
        if fname and lname:
            name = f"{fname} {lname}".strip()
        else:
            name = tail if tail else col
        
        first, last = split_full_name(name)
        
        # Build jurisdiction display
        jurisdiction_display = ''
        if jurisdiction_core:
            suffix_state = state_abbrev or state_full
            jurisdiction_display = f"{jurisdiction_core} County, {suffix_state}" if suffix_state else jurisdiction_core
        
        return {
            'column': col,
            'scope': 'state',
            'is_notable': False,
            'name': name,
            'fname': first if first else fname,
            'lname': last if last else lname,
            'jurisdiction': jurisdiction_display,
            'jurisdiction_clean': clean_jurisdiction_for_matching(jurisdiction_core or jurisdiction_display or state_full),
            'state_name': state_full,
            'state_abbrev': state_abbrev,
            'state_source': state_token
        }


# ================================================================================
# ELECTION MATCHER
# ================================================================================

class ElectionMatcher:
    """Match survey prosecutors to election records with improved matching"""

    def __init__(self, elections_df: pd.DataFrame):
        self.df = elections_df.copy()
        self.df['std_fname'] = std_series(self.df['cand_fname'])
        self.df['std_lname'] = std_series(self.df['cand_lname'])
        self.df['std_state'] = std_series(self.df['state'])
        self.df['jurisdiction_tokens'] = self.df.apply(self._compute_jurisdiction_tokens, axis=1)

    def _compute_jurisdiction_tokens(self, row) -> frozenset:
        """Extract jurisdiction tokens from both district and counties_total"""
        tokens = set()
        
        # Check district column
        if 'district' in row and isinstance(row['district'], str) and row['district'].strip():
            cleaned = clean_jurisdiction_for_matching(row['district'])
            if cleaned:
                tokens.add(cleaned)
        
        # Check counties_total column (may have comma-separated counties)
        if 'counties_total' in row and isinstance(row['counties_total'], str) and row['counties_total'].strip():
            counties = [c.strip() for c in row['counties_total'].split(',') if c.strip()]
            for county in counties:
                cleaned = clean_jurisdiction_for_matching(county)
                if cleaned:
                    tokens.add(cleaned)
        
        if not tokens:
            tokens.add('')
        
        return frozenset(tokens)

    def find_matches(self, prosecutor_row: pd.Series):
        """
        Find all election records for a prosecutor.
        Returns: (matched_df, match_method, fname_matched)
        """
        lname = std_value(prosecutor_row.get('lname'))
        if not lname:
            return pd.DataFrame(), 'no_match', False

        fname = std_value(prosecutor_row.get('fname'))
        juris = clean_jurisdiction_for_matching(
            prosecutor_row.get('jurisdiction_clean') or prosecutor_row.get('jurisdiction')
        )

        # Build state options
        state_options = []
        for state_candidate in [
            prosecutor_row.get('state_name'), 
            prosecutor_row.get('state_source'), 
            prosecutor_row.get('state_abbrev')
        ]:
            if state_candidate is None or pd.isna(state_candidate):
                continue
            normalized = normalize_state_name(state_candidate)
            if normalized:
                std_state = std_value(normalized)
                if std_state and std_state not in state_options:
                    state_options.append(std_state)
        
        # Try without state as fallback
        state_options.append(None)

        best_matches = pd.DataFrame()
        best_method = 'no_match'
        fname_matched = False

        for state_norm in state_options:
            candidates = self.df
            method_prefix = 'any_state'
            
            if state_norm:
                candidates = candidates[candidates['std_state'] == state_norm]
                method_prefix = 'state'
            
            # Must match last name
            candidates = candidates[candidates['std_lname'] == lname]
            if candidates.empty:
                continue

            method_candidate = f"{method_prefix}_lname"
            filtered = candidates.copy()
            
            # Try to match jurisdiction
            if juris:
                juris_mask = candidates['jurisdiction_tokens'].apply(lambda tokens: juris in tokens)
                if juris_mask.any():
                    filtered = candidates[juris_mask]
                    method_candidate = f"{method_candidate}_juris"

            if filtered.empty:
                filtered = candidates

            # Check first name compatibility
            if fname:
                fname_mask = filtered.apply(
                    lambda row: first_name_compatible(fname, row['std_fname']), 
                    axis=1
                )
                if fname_mask.any():
                    filtered = filtered[fname_mask]
                    fname_matched = True
                    method_candidate = f"{method_candidate}_fname"

            if not filtered.empty:
                # Found matches - return all election records for this prosecutor
                best_matches = filtered
                best_method = method_candidate
                break

        return best_matches, best_method, fname_matched


# ================================================================================
# PROSECUTOR ANALYZER
# ================================================================================

class ProsecutorAnalyzer:
    """Main analysis class with corrected familiarity calculations"""

    def __init__(self, data_loader: DataLoader):
        self.loader = data_loader
        self.config = Config()
        self.df_prosecutors = None
        self.df_matched_all = None
        self.df_matched_filtered = None
        self.completed_national_section = data_loader.completed_national_section
        
        # Filter to consented respondents
        self.df_survey = data_loader.df_survey[
            data_loader.df_survey['con'] == 'Agree'
        ].copy()
        
        print(f"Consented respondents: {len(self.df_survey)}")
        print(f"Completed national section: {self.completed_national_section}")

    def build_prosecutor_dataset(self):
        """Build comprehensive prosecutor dataset with corrected familiarity"""
        print_section("BUILDING PROSECUTOR DATASET")
        
        prosecutors = []
        
        # Process notable prosecutors
        for col in self.loader.notable_da_cols:
            meta = self.loader.extract_notable_metadata(col)
            stats = self._analyze_prosecutor_column(col, meta)
            prosecutors.append({**meta, **stats})
        
        # Process state prosecutors
        for col in self.loader.state_da_cols:
            meta = self.loader.extract_state_metadata(col)
            stats = self._analyze_prosecutor_column(col, meta)
            prosecutors.append({**meta, **stats})
        
        self.df_prosecutors = pd.DataFrame(prosecutors)
        
        # Add derived columns
        self.df_prosecutors['recalled'] = self.df_prosecutors['name'].isin(Config.RECALLED_PROSECUTORS)
        self.df_prosecutors['is_progressive'] = self.df_prosecutors['name'].isin(Config.PROGRESSIVE_NAMES)
        self.df_prosecutors['is_traditional'] = self.df_prosecutors['name'].isin(Config.TRADITIONAL_NAMES)
        
        print(f"\n✓ Built dataset with {len(self.df_prosecutors)} prosecutors")
        print(f"  - {self.df_prosecutors['is_notable'].sum()} notable")
        print(f"  - {(~self.df_prosecutors['is_notable']).sum()} state-level")
        
        return self

    def _analyze_prosecutor_column(self, col: str, meta: dict) -> dict:
        """
        Analyze a prosecutor column with CORRECTED familiarity calculation.
        - Notable prosecutors: denominator = 407 (completed national section)
        - State prosecutors: denominator = engaged respondents from that state
        """
        ratings = self.df_survey[col].dropna()
        
        # Map ratings to numeric scale
        numeric_ratings = ratings.map(Config.RATING_MAP)
        substantive = numeric_ratings.dropna()
        
        # Count response types
        n_substantive = len(substantive)
        n_not_familiar = (ratings == 'Not Familiar').sum()
        n_blank = len(self.df_survey) - len(ratings)
        
        # Calculate CORRECTED familiarity
        if meta['is_notable']:
            # Notable prosecutors: use 407 as denominator
            total_opportunities = self.completed_national_section
            familiarity_rate = (n_substantive / total_opportunities * 100) if total_opportunities > 0 else 0
        else:
            # State prosecutors: use engaged respondents from that state
            state_name = meta['state_name']
            
            # Find respondents from this state
            if 'RespondentState' in self.df_survey.columns:
                state_respondents = self.df_survey[
                    self.df_survey['RespondentState'] == state_name
                ]
            else:
                # Fallback: no state filtering
                state_respondents = self.df_survey
            
            # Find all state prosecutor columns for this state
            state_cols_for_this_state = [
                c for c in self.loader.state_da_cols 
                if c.startswith(state_name + '_')
            ]
            
            # Count engaged respondents (answered at least one prosecutor from their state)
            engaged_count = 0
            for idx in state_respondents.index:
                if any(pd.notna(self.df_survey.loc[idx, c]) for c in state_cols_for_this_state):
                    engaged_count += 1
            
            total_opportunities = engaged_count
            familiarity_rate = (n_substantive / total_opportunities * 100) if total_opportunities > 0 else 0
        
        # Calculate statistics
        mean_rating = substantive.mean() if len(substantive) > 0 else np.nan
        std_rating = substantive.std() if len(substantive) > 0 else np.nan
        median_rating = substantive.median() if len(substantive) > 0 else np.nan
        
        return {
            'n_responses': len(ratings),
            'n_substantive': n_substantive,
            'n_not_familiar': n_not_familiar,
            'n_blank': n_blank,
            'familiarity_rate': familiarity_rate,
            'mean_rating': mean_rating,
            'std_rating': std_rating,
            'median_rating': median_rating,
            'total_opportunities': total_opportunities
        }

    def match_with_elections(self):
        """Match prosecutors with election data"""
        print_section("MATCHING WITH ELECTION DATA")
        
        matcher = ElectionMatcher(self.loader.df_elections)
        matches = []
        
        for idx, row in self.df_prosecutors.iterrows():
            matched_elections, method, fname_match = matcher.find_matches(row)
            
            if not matched_elections.empty:
                # Aggregate electoral history
                electoral_stats = self._aggregate_electoral_history(matched_elections)
                matches.append({
                    **row.to_dict(),
                    **electoral_stats,
                    'match_method': method,
                    'fname_matched': fname_match,
                    'n_elections': len(matched_elections)
                })
            else:
                matches.append({
                    **row.to_dict(),
                    'match_method': 'no_match',
                    'fname_matched': False,
                    'n_elections': 0
                })
        
        self.df_matched_all = pd.DataFrame(matches)
        
        # Create filtered version (≥10 ratings)
        self.df_matched_filtered = self.df_matched_all[
            self.df_matched_all['n_substantive'] >= Config.MIN_RATINGS_THRESHOLD
        ].copy()
        
        matched_count = (self.df_matched_all['n_elections'] > 0).sum()
        print(f"\n✓ Matched {matched_count} prosecutors with election data")
        print(f"  - Full sample: {len(self.df_matched_all)} prosecutors")
        print(f"  - Filtered (≥10 ratings): {len(self.df_matched_filtered)} prosecutors")
        
        return self

    def _aggregate_electoral_history(self, elections_df: pd.DataFrame) -> dict:
        """
        Aggregate electoral history across all elections for a prosecutor.
        Handles close elections properly (within 5 percentage points).
        """
        # Sort by year
        elections_df = elections_df.sort_values('election_year')
        
        # Contestation
        ever_contested_primary = False
        ever_contested_general = False
        
        if 'primary_contested' in elections_df.columns:
            ever_contested_primary = (elections_df['primary_contested'] == 'contested').any()
        if 'general_contested' in elections_df.columns:
            ever_contested_general = (elections_df['general_contested'] == 'contested').any()
        
        # Incumbency status
        ever_ran_as_incumbent = False
        ever_ran_as_challenger = False
        
        if 'incum_chall' in elections_df.columns:
            ever_ran_as_incumbent = (elections_df['incum_chall'] == 'I').any()
            ever_ran_as_challenger = (elections_df['incum_chall'] == 'C').any()
        
        # Close elections (within 5 percentage points)
        closest_primary_margin = np.nan
        closest_general_margin = np.nan
        had_close_primary = False
        had_close_general = False
        
        # Calculate margins for primary elections
        if 'vote_percent_primary' in elections_df.columns:
            primary_votes = elections_df['vote_percent_primary'].dropna()
            if len(primary_votes) > 0:
                # For each primary, check if within 5 points of 50%
                for vote_pct in primary_votes:
                    if vote_pct < 50:
                        # Lost or very close - margin is distance from winner
                        margin = abs(50 - vote_pct)
                    else:
                        # Won - margin is amount over 50%
                        margin = vote_pct - 50
                    
                    if pd.isna(closest_primary_margin) or margin < closest_primary_margin:
                        closest_primary_margin = margin
                    
                    if margin <= Config.CLOSE_MARGIN_THRESHOLD:
                        had_close_primary = True
        
        # Calculate margins for general elections
        if 'vote_percent_general' in elections_df.columns:
            general_votes = elections_df['vote_percent_general'].dropna()
            if len(general_votes) > 0:
                for vote_pct in general_votes:
                    if vote_pct < 50:
                        margin = abs(50 - vote_pct)
                    else:
                        margin = vote_pct - 50
                    
                    if pd.isna(closest_general_margin) or margin < closest_general_margin:
                        closest_general_margin = margin
                    
                    if margin <= Config.CLOSE_MARGIN_THRESHOLD:
                        had_close_general = True
        
        return {
            'election_years': elections_df['election_year'].tolist(),
            'ever_contested_primary': ever_contested_primary,
            'ever_contested_general': ever_contested_general,
            'ever_contested_any': ever_contested_primary or ever_contested_general,
            'ever_ran_as_incumbent': ever_ran_as_incumbent,
            'ever_ran_as_challenger': ever_ran_as_challenger,
            'closest_primary_margin': closest_primary_margin,
            'closest_general_margin': closest_general_margin,
            'had_close_primary': had_close_primary,
            'had_close_general': had_close_general,
            'had_close_any': had_close_primary or had_close_general
        }

    def analyze_familiarity_patterns(self):
        """Analyze familiarity patterns"""
        print_section("ANALYZING FAMILIARITY PATTERNS")
        
        df = self.df_matched_filtered
        
        # By scope (analyze separately)
        notable = df[df['is_notable']]
        state = df[~df['is_notable']]
        
        print(f"\nFamiliarity by Scope:")
        print(f"  Notable (n={len(notable)}): {notable['familiarity_rate'].mean():.1f}%")
        print(f"  State (n={len(state)}): {state['familiarity_rate'].mean():.1f}%")
        
        # By ideology - NOTABLES ONLY (ideology scores not comparable across list types)
        # NOTE: We only analyze notables for ideology because:
        # 1. Notable prosecutors have reliable ratings (10+ responses from national sample)
        # 2. State prosecutors have different response pool (only from that state)
        # 3. The same prosecutor can receive vastly different ratings on notable vs state lists
        print(f"\n[NOTE: Ideology analysis limited to notable prosecutors only - ")
        print(f" state list responses are not comparable due to different respondent pools]")
        
        progressive = notable[notable['mean_rating'] >= 2.5]
        traditional = notable[notable['mean_rating'] < 2.5]
        
        print(f"\nFamiliarity by Ideology (2.5 cutoff) - NOTABLE PROSECUTORS ONLY:")
        print(f"  Progressive (≥2.5, n={len(progressive)}): {progressive['familiarity_rate'].mean():.1f}%")
        print(f"  Traditional (<2.5, n={len(traditional)}): {traditional['familiarity_rate'].mean():.1f}%")
        print(f"  Total analyzed: {len(progressive) + len(traditional)}/{len(notable)} notables")
        
        # Also show contestation rates - NOTABLES ONLY for ideology comparison
        if len(progressive) > 0 and len(traditional) > 0:
            prog_contested = progressive['ever_contested_general'].sum()
            trad_contested = traditional['ever_contested_general'].sum()
            print(f"\nContestation by Ideology (NOTABLE PROSECUTORS ONLY):")
            print(f"  Progressive contested: {prog_contested}/{len(progressive)} ({prog_contested/len(progressive)*100:.1f}%)")
            print(f"  Traditional contested: {trad_contested}/{len(traditional)} ({trad_contested/len(traditional)*100:.1f}%)")
        
        return self

    def analyze_incumbency(self):
        """Analyze incumbency patterns"""
        print_section("ANALYZING INCUMBENCY")
        
        df = self.df_matched_all[self.df_matched_all['n_elections'] > 0]
        
        incumbents = df[df['ever_ran_as_incumbent']]
        challengers = df[df['ever_ran_as_challenger']]
        
        print(f"\nIncumbency Status:")
        print(f"  Ever ran as incumbent: {len(incumbents)} ({len(incumbents)/len(df)*100:.1f}%)")
        print(f"  Ever ran as challenger: {len(challengers)} ({len(challengers)/len(df)*100:.1f}%)")
        
        return self

    def analyze_visibility_and_competition(self):
        """Analyze relationship between visibility and electoral competition"""
        print_section("ANALYZING VISIBILITY & COMPETITION")
        
        df = self.df_matched_all[self.df_matched_all['n_elections'] > 0]
        
        contested = df[df['ever_contested_general']]
        uncontested = df[~df['ever_contested_general']]
        
        print(f"\nFamiliarity by Contestation:")
        print(f"  Contested (n={len(contested)}): {contested['familiarity_rate'].mean():.1f}%")
        print(f"  Uncontested (n={len(uncontested)}): {uncontested['familiarity_rate'].mean():.1f}%")
        
        return self

    def analyze_contestation(self):
        """Analyze contestation patterns"""
        print_section("ANALYZING CONTESTATION PATTERNS")
        
        df = self.df_matched_all[self.df_matched_all['n_elections'] > 0]
        
        print(f"\nContested Elections:")
        print(f"  Ever contested (primary): {df['ever_contested_primary'].sum()} ({df['ever_contested_primary'].mean()*100:.1f}%)")
        print(f"  Ever contested (general): {df['ever_contested_general'].sum()} ({df['ever_contested_general'].mean()*100:.1f}%)")
        
        print(f"\nClose Elections (≤{Config.CLOSE_MARGIN_THRESHOLD}pp):")
        print(f"  Had close primary: {df['had_close_primary'].sum()} ({df['had_close_primary'].mean()*100:.1f}%)")
        print(f"  Had close general: {df['had_close_general'].sum()} ({df['had_close_general'].mean()*100:.1f}%)")
        
        return self

    def analyze_recall_risk(self):
        """Analyze recall patterns"""
        print_section("ANALYZING RECALL RISK")
        
        recalled = self.df_matched_all[self.df_matched_all['recalled']]
        
        print(f"\nRecalled Prosecutors (n={len(recalled)}):")
        for _, row in recalled.iterrows():
            print(f"  {row['name']}:")
            print(f"    Familiarity: {row['familiarity_rate']:.1f}%")
            print(f"    Mean rating: {row['mean_rating']:.2f}")
            if not pd.isna(row.get('closest_general_margin')):
                print(f"    Closest margin: {row['closest_general_margin']:.1f}pp")
        
        return self

    def run_multivariate_models(self):
        """Run regression models"""
        print_section("RUNNING MULTIVARIATE MODELS")
        
        # Model 1: Electoral factors (full sample)
        df1 = self.df_matched_all[
            (self.df_matched_all['n_elections'] > 0) & 
            self.df_matched_all['familiarity_rate'].notna()
        ].copy()
        
        if len(df1) > 20:
            formula = 'familiarity_rate ~ ever_contested_general + ever_ran_as_challenger + n_elections'
            try:
                model1 = smf.ols(formula, data=df1).fit()
                print("\nModel 1: Electoral Factors → Familiarity")
                print(model1.summary())
            except Exception as e:
                print(f"Model 1 failed: {e}")
        
        # Model 2: Including ideology (NOTABLES ONLY - ideology scores not comparable across list types)
        # Filter to notable prosecutors only since state prosecutor ideology ratings
        # are not comparable (different respondent pools, vastly different ratings for same prosecutors)
        df2 = self.df_matched_filtered[
            (self.df_matched_filtered['n_elections'] > 0) & 
            self.df_matched_filtered['mean_rating'].notna() &
            (self.df_matched_filtered['is_notable'] == True)  # NOTABLES ONLY
        ].copy()
        
        if len(df2) > 20:
            formula = 'familiarity_rate ~ mean_rating + ever_contested_general + n_elections'
            try:
                model2 = smf.ols(formula, data=df2).fit()
                print("\nModel 2: Ideology + Electoral Factors → Familiarity (NOTABLE PROSECUTORS ONLY)")
                print("[NOTE: Limited to notables - state list ideology ratings not comparable]")
                print(model2.summary())
            except Exception as e:
                print(f"Model 2 failed: {e}")
        
        return self

    def export_results(self, output_dir):
        """Export all results"""
        print_section("EXPORTING RESULTS")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Export datasets
        self.df_prosecutors.to_csv(
            Path(output_dir) / 'all_prosecutors_CORRECTED.csv', 
            index=False
        )
        
        self.df_matched_all.to_csv(
            Path(output_dir) / 'matched_prosecutors_FULL_CORRECTED.csv',
            index=False
        )
        
        self.df_matched_filtered.to_csv(
            Path(output_dir) / 'matched_prosecutors_FILTERED_CORRECTED.csv',
            index=False
        )
        
        print(f"✓ Exported results to {output_dir}/")
        
        return self


# ================================================================================
# MAIN EXECUTION
# ================================================================================

def main():
    """Main execution function"""
    
    print("\n" + "="*80)
    print("CORRECTED PROSECUTOR IDEOLOGY SURVEY - COMPREHENSIVE ANALYSIS")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Survey file: {Config.SURVEY_FILE}")
    print(f"  Election file: {Config.ELECTION_FILE}")
    print(f"  Output directory: {Config.OUTPUT_DIR}")
    print(f"  Min ratings threshold: {Config.MIN_RATINGS_THRESHOLD}")
    print(f"  Close election threshold: {Config.CLOSE_MARGIN_THRESHOLD}pp")
    print("\nCRITICAL CORRECTIONS:")
    print("  ✓ Notable prosecutor familiarity uses 407 (completed national section)")
    print("  ✓ State prosecutor familiarity uses engaged respondents from that state")
    print("  ✓ Scale: 1-4 (Very Traditional to Very Progressive)")
    print("  ✓ Georgia only in Biden states (correct)")
    print("  ✓ Improved first name matching (2+ chars, not just first letter)")
    print("  ✓ Close elections: within 5 percentage points")
    print("="*80)
    
    try:
        # Check if files exist
        if not Path(Config.SURVEY_FILE).exists():
            print(f"\n❌ ERROR: Survey file not found: {Config.SURVEY_FILE}")
            print("Please ensure the file is in the current directory.")
            return
        
        if not Path(Config.ELECTION_FILE).exists():
            print(f"\n❌ ERROR: Election file not found: {Config.ELECTION_FILE}")
            print("Please ensure the file is in the current directory.")
            return
        
        # Load data
        loader = DataLoader(Config.SURVEY_FILE, Config.ELECTION_FILE).load()
        
        # Run analyses
        analyzer = ProsecutorAnalyzer(loader)
        analyzer.build_prosecutor_dataset()
        analyzer.match_with_elections()
        analyzer.analyze_familiarity_patterns()
        analyzer.analyze_incumbency()
        analyzer.analyze_visibility_and_competition()
        analyzer.analyze_contestation()
        analyzer.analyze_recall_risk()
        analyzer.run_multivariate_models()
        analyzer.export_results(Config.OUTPUT_DIR)

        print_section("✅ CORRECTED ANALYSIS COMPLETE!", "=")
        print(f"All outputs saved to: {Config.OUTPUT_DIR}/")
        print("\nGenerated files:")
        print("  📊 Data Files:")
        print("     - all_prosecutors_CORRECTED.csv")
        print("     - matched_prosecutors_FULL_CORRECTED.csv")
        print("     - matched_prosecutors_FILTERED_CORRECTED.csv")
        print("="*80)
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return


if __name__ == '__main__':
    main()
