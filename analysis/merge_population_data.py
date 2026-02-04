"""
Script to merge population data from PPP_Population.csv into elections_with_reconciled_contested.csv
Matches rows based on: state, district, counties, election year, and candidate name
Adds columns: 2010_census_total_pop and 2020_census_total_pop
"""

import pandas as pd
import numpy as np

def normalize_text(text):
    """Normalize text for matching by removing extra spaces and converting to lowercase"""
    if pd.isna(text):
        return ""
    return str(text).strip().lower()

def merge_population_data(elections_file, population_file, output_file):
    """
    Merge population data into elections file based on matching criteria
    
    Parameters:
    -----------
    elections_file : str
        Path to elections CSV file
    population_file : str
        Path to population CSV file
    output_file : str
        Path where merged CSV will be saved
    """
    
    # Read both CSV files
    print("Reading data files...")
    elections_df = pd.read_csv(elections_file, 
                               encoding='utf-8-sig', 
                               on_bad_lines='warn',
                               low_memory=False)
    population_df = pd.read_csv(population_file, 
                                encoding='utf-8-sig',
                                on_bad_lines='warn',
                                low_memory=False)
    
    # Filter out any rows where the state column equals 'state' (duplicate headers)
    print(f"Initial elections rows: {len(elections_df)}")
    elections_df = elections_df[elections_df['state'] != 'state'].reset_index(drop=True)
    print(f"After filtering duplicate headers: {len(elections_df)}")
    
    print(f"Initial population rows: {len(population_df)}")
    population_df = population_df[population_df['State name'] != 'State name'].reset_index(drop=True)
    print(f"After filtering duplicate headers: {len(population_df)}")
    
    print(f"Elections file: {len(elections_df)} rows")
    print(f"Population file: {len(population_df)} rows")
    
    # Standardize column names for easier matching
    print("\nPreparing data for matching...")
    
    # Prepare elections dataframe
    elections_df['state_match'] = elections_df['state'].apply(normalize_text)
    elections_df['district_match'] = elections_df['district'].apply(normalize_text)
    elections_df['counties_match'] = elections_df['counties_total'].apply(normalize_text)
    elections_df['year_match'] = elections_df['election_year'].astype(int).astype(str)
    elections_df['lname_match'] = elections_df['cand_lname'].apply(normalize_text)
    elections_df['fname_match'] = elections_df['cand_fname'].apply(normalize_text)
    
    # Prepare population dataframe
    population_df['state_match'] = population_df['State name'].apply(normalize_text)
    population_df['district_match'] = population_df['District name/number (from District or county)'].apply(normalize_text)
    population_df['counties_match'] = population_df['County/counties for this election (raw text)'].apply(normalize_text)
    # Convert float to int before string to remove decimal point
    population_df['year_match'] = population_df['Election year'].fillna(0).astype(int).astype(str)
    population_df['lname_match'] = population_df['Cand_lname'].apply(normalize_text)
    population_df['fname_match'] = population_df['Cand_fname'].apply(normalize_text)
    
    # Create composite matching keys
    elections_df['match_key'] = (elections_df['state_match'] + '|' + 
                                  elections_df['district_match'] + '|' + 
                                  elections_df['counties_match'] + '|' + 
                                  elections_df['year_match'] + '|' + 
                                  elections_df['lname_match'] + '|' + 
                                  elections_df['fname_match'])
    
    population_df['match_key'] = (population_df['state_match'] + '|' + 
                                   population_df['district_match'] + '|' + 
                                   population_df['counties_match'] + '|' + 
                                   population_df['year_match'] + '|' + 
                                   population_df['lname_match'] + '|' + 
                                   population_df['fname_match'])
    
    # Create a lookup dictionary from population data
    print("Creating population lookup...")
    pop_lookup = {}
    for _, row in population_df.iterrows():
        key = row['match_key']
        pop_lookup[key] = {
            '2010_census_total_pop': row['2010 census total pop.'],
            '2020_census_total_pop': row['2020 census total pop.']
        }
    
    # Add population columns to elections dataframe
    print("Matching and adding population data...")
    elections_df['2010_census_total_pop'] = elections_df['match_key'].map(
        lambda x: pop_lookup.get(x, {}).get('2010_census_total_pop', np.nan)
    )
    elections_df['2020_census_total_pop'] = elections_df['match_key'].map(
        lambda x: pop_lookup.get(x, {}).get('2020_census_total_pop', np.nan)
    )
    
    # Drop the temporary matching columns
    columns_to_drop = ['state_match', 'district_match', 'counties_match', 'year_match', 
                       'lname_match', 'fname_match', 'match_key']
    elections_df_final = elections_df.drop(columns=columns_to_drop)
    
    # Calculate matching statistics
    matched_count = elections_df_final['2010_census_total_pop'].notna() | elections_df_final['2020_census_total_pop'].notna()
    matched_count = matched_count.sum()
    total_count = len(elections_df_final)
    
    print(f"\n{'='*60}")
    print(f"MATCHING STATISTICS")
    print(f"{'='*60}")
    print(f"Total rows in elections file: {total_count}")
    print(f"Rows with population data matched: {matched_count}")
    print(f"Match rate: {matched_count/total_count*100:.2f}%")
    print(f"Unmatched rows: {total_count - matched_count}")
    
    # Show some examples of matched data
    print(f"\n{'='*60}")
    print(f"SAMPLE OF MATCHED DATA")
    print(f"{'='*60}")
    sample_matched = elections_df_final[
        (elections_df_final['2010_census_total_pop'].notna()) | 
        (elections_df_final['2020_census_total_pop'].notna())
    ].head(10)
    print(sample_matched[['state', 'district', 'counties_total', 'election_year', 
                           'cand_lname', 'cand_fname', '2010_census_total_pop', 
                           '2020_census_total_pop']])
    
    # Show examples of unmatched data for debugging
    unmatched = elections_df_final[
        (elections_df_final['2010_census_total_pop'].isna()) & 
        (elections_df_final['2020_census_total_pop'].isna())
    ]
    if len(unmatched) > 0:
        print(f"\n{'='*60}")
        print(f"SAMPLE OF UNMATCHED DATA")
        print(f"{'='*60}")
        print(unmatched[['state', 'district', 'counties_total', 'election_year', 
                         'cand_lname', 'cand_fname']].head())
    
    # Save the merged data
    elections_df_final.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n{'='*60}")
    print(f"SUCCESS!")
    print(f"{'='*60}")
    print(f"Merged data saved to: {output_file}")
    print(f"Output file has {len(elections_df_final)} rows and {len(elections_df_final.columns)} columns")
    
    return elections_df_final

if __name__ == "__main__":
    # File paths - UPDATE THESE TO YOUR LOCAL PATHS
    elections_file = '/mnt/user-data/uploads/elections_with_reconciled_contested.csv'
    population_file = '/mnt/user-data/uploads/PPP_Population.csv'
    output_file = '/mnt/user-data/outputs/elections_with_population.csv'
    
    # Run the merge
    result_df = merge_population_data(elections_file, population_file, output_file)
