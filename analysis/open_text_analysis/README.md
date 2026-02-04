# Progressive Prosecutor Survey Analysis - Python Script

This package contains the complete Python script to reproduce the thematic analysis of open-text responses from your progressive prosecutor survey.

## 📁 Files Included

1. **complete_analysis_script.py** - Main analysis script (all code)
2. **requirements.txt** - Python package dependencies
3. **README.md** - This file (usage instructions)

## 🚀 Quick Start

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

Or install individually:
```bash
pip install pandas numpy matplotlib seaborn openpyxl
```

### Step 2: Prepare Your Data

Place your `open-text.xlsx` file in the same directory as the script, or edit line 533 in the script to point to your file:

```python
INPUT_FILE = 'path/to/your/open-text.xlsx'
```

### Step 3: Run the Analysis

```bash
python complete_analysis_script.py
```

## 📊 What the Script Does

The script performs the following analyses in order:

1. **Data Loading & Cleaning** - Loads Excel file, removes header row, renames columns
2. **Dataset Overview** - Prints response rates and demographic breakdowns
3. **Thematic Analysis** - Identifies 12 themes in progressive prosecutor definitions
4. **Position Comparison** - Compares theme frequencies across prosecutors, defense attorneys, and academics
5. **Impact Analysis** - Analyzes sentiment about the movement's impact on reform
6. **Critical Perspectives** - Identifies skeptical/critical responses
7. **Policy Mentions** - Counts specific policy references (bail, drugs, etc.)
8. **Word Frequency** - Identifies most common words (excluding stop words)
9. **Response Length** - Analyzes how detailed responses are by position
10. **Key Phrases** - Counts specialized terminology usage
11. **Visualizations** - Creates 3 chart files

## 📈 Output Files

After running, you'll get:

### Data Files:
- `cleaned_responses.csv` - Your data in cleaned format for further analysis

### Visualization Files:
- `survey_overview_charts.png` - 4-panel overview (response rates, demographics, themes)
- `position_comparison_charts.png` - Theme comparisons across professional roles
- `impact_sentiment_chart.png` - Sentiment breakdown for impact question

### Console Output:
- All statistical analyses printed to terminal
- Can redirect to file: `python complete_analysis_script.py > analysis_output.txt`

## 🔧 Customization Options

### Modify Themes

To add or change themes, edit lines 76-87:

```python
themes = {
    'Your New Theme': ['keyword1', 'keyword2', 'keyword3'],
    # ... existing themes
}
```

### Change Position Categories

To analyze different professional groups, edit lines 136-137:

```python
main_positions = ['Your Position 1', 'Your Position 2']
```

### Adjust Visualization Colors

Colors are defined in the visualization functions (lines 470-600). For example:

```python
colors = ['#3498db', '#e74c3c', '#2ecc71']  # Blue, red, green
```

### Export to Different Formats

Change output format by modifying the save commands:

```python
plt.savefig('filename.pdf')  # Instead of .png
df.to_excel('output.xlsx')   # Instead of .csv
```

## 📝 Understanding the Output

### Theme Frequency Table

```
THEME FREQUENCY:
  Rehabilitation/Treatment: 129 (45.9%)
  Reduce Incarceration: 109 (38.8%)
  ...
```

This shows how many responses mentioned each theme and what percentage of total responses that represents.

### Position Comparisons

```
PROSECUTOR
Total respondents: 33
Q2 responses: 24
Top themes (% of responses mentioning):
  Reduce Incarceration: 29.2%
  ...
```

This compares how different professional groups define progressive prosecution.

### Impact Sentiment

```
SENTIMENT DISTRIBUTION:
  Positive: 11 (26.8%)
  Mixed/Nuanced: 20 (48.8%)
  ...
```

This categorizes responses about the movement's impact.

## 🐛 Troubleshooting

### "ModuleNotFoundError"
**Problem:** Missing Python packages  
**Solution:** Run `pip install -r requirements.txt`

### "FileNotFoundError"
**Problem:** Script can't find your data file  
**Solution:** Check the file path on line 533 matches your file location

### "KeyError" or Column Issues
**Problem:** Your Excel file has different column structure  
**Solution:** The script expects columns in order: [definition notes, characteristics, impact, position, age, gender, race, state]. If your file differs, you'll need to adjust line 27-28.

### Charts Look Wrong
**Problem:** Matplotlib display issues  
**Solution:** Try different backends:
```python
import matplotlib
matplotlib.use('Agg')  # Add this at top of script
```

### Memory Issues with Large Datasets
**Problem:** Script crashes on very large files  
**Solution:** Process in chunks or increase Python memory:
```bash
python -Xms2g -Xmx4g complete_analysis_script.py
```

## 🔬 Advanced Usage

### Run Only Specific Analyses

Comment out sections you don't need in the `main()` function (lines 520-564):

```python
def main(filepath):
    df = load_and_clean_data(filepath)
    
    # print_dataset_overview(df)  # Comment out to skip
    sorted_themes, themes = analyze_themes(df)
    # analyze_impact(df)  # Comment out to skip
    # etc.
```

### Export to JSON

Add this to the main function to export structured data:

```python
import json

# After analyzing themes
theme_dict = dict(sorted_themes)
with open('themes.json', 'w') as f:
    json.dump(theme_dict, f, indent=2)
```

### Batch Processing Multiple Files

Modify the main execution:

```python
if __name__ == "__main__":
    files = ['file1.xlsx', 'file2.xlsx', 'file3.xlsx']
    for file in files:
        print(f"\n\nProcessing {file}...")
        main(file)
```

### Statistical Tests

Add significance testing:

```python
from scipy.stats import chi2_contingency

# Compare theme frequencies across positions
# (Add after position analysis)
```

## 📊 Integrating with Other Tools

### Export for R

```python
# At end of main()
df.to_csv('for_r_analysis.csv', index=False)
```

Then in R:
```r
data <- read.csv('for_r_analysis.csv')
# Continue R analysis...
```

### Export for Stata

```python
df.to_stata('for_stata.dta')
```

### Export for Tableau/Excel

```python
# Create summary table
summary = pd.DataFrame({
    'Theme': [t[0] for t in sorted_themes],
    'Count': [t[1] for t in sorted_themes],
    'Percentage': [(t[1]/len(df))*100 for t in sorted_themes]
})
summary.to_excel('summary_for_tableau.xlsx', index=False)
```

## 💡 Tips for Your Research

### For Publications

1. Save console output: `python script.py > analysis_log.txt`
2. Date your outputs: Add timestamp to filenames
3. Document version: Note which version of script you used

### For Presentations

1. Charts are high-resolution (300 DPI) - perfect for slides
2. Adjust figure sizes for different formats (lines 450, 487, 508)
3. Export to PDF for vector graphics: `plt.savefig('chart.pdf')`

### For Replication

1. Keep a copy of the exact script version used
2. Document any manual edits you made
3. Save the `cleaned_responses.csv` alongside raw data
4. Include requirements.txt versions: `pip freeze > requirements_exact.txt`

## 🆘 Getting Help

### Script-Specific Questions
Check the inline comments in the script - every function is documented.

### Python Questions
- Python documentation: https://docs.python.org/3/
- Pandas documentation: https://pandas.pydata.org/docs/
- Stack Overflow: https://stackoverflow.com/questions/tagged/python

### Analysis Questions
The script replicates the analysis methodology documented in:
- `progressive_prosecutor_analysis.md` (comprehensive report)
- `executive_summary.md` (quick reference)

## 📜 License

This script was created for academic research purposes. You are free to:
- Use it for your research
- Modify it for your needs  
- Share it with colleagues
- Include it in replication materials

Please cite appropriately if you use this in publications.

## 🙏 Acknowledgments

Script created by Claude (Anthropic) for Dr. Dvir Raz's criminal justice research at UC Berkeley Law, October 2025.

---

**Version:** 1.0  
**Last Updated:** October 2025  
**Python Version:** 3.8+  
**Tested On:** Windows, macOS, Linux
