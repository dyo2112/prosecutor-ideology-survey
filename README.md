# Prosecutor Ideology Survey: National Public Perceptions

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![R](https://img.shields.io/badge/R-4.0+-276DC3.svg)](https://www.r-project.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This project analyzes **public perceptions of prosecutor ideology** in the United States, combining a nationally representative survey (n=496) with comprehensive electoral data (10,328 prosecutor elections). The research investigates how Americans perceive prosecutors on a progressive-to-traditional ideological spectrum and examines the relationship between public visibility and electoral vulnerability.

### Key Findings

- **Familiarity Crisis**: Most prosecutors are unknown to the public, even within their own jurisdictions
- **Progressive Paradox**: Higher-profile progressive prosecutors face disproportionate electoral challenges
- **Visibility-Vulnerability Tradeoff**: National media attention correlates with increased recall attempts

## Technical Highlights

| Component | Technologies |
|-----------|-------------|
| **Survey Analysis** | Python (pandas, numpy, scipy, statsmodels) |
| **Data Integration** | Fuzzy name matching, entity disambiguation |
| **Visualization** | matplotlib, seaborn, ggplot2 |
| **Statistical Modeling** | OLS regression, survey weighting, bootstrapping |

## Project Structure

```
prosecutor-ideology-survey/
├── analysis/
│   ├── prosecutor_analysis_1.py      # Core survey analysis
│   ├── prosecutor_analysis_2.py      # Electoral data integration
│   ├── prosecutor_analysis_3.py      # Extended analyses
│   ├── visualize_notables_*.py       # Visualization scripts
│   └── REVISED_COMPREHENSIVE_REPORT.md
├── data/
│   ├── sample/                       # Sample data for reproducibility
│   └── README.md                     # Data documentation
├── reports/
│   └── figures/
├── requirements.txt
└── README.md
```

## Methodology

### Data Sources

1. **National Survey** (n=496): Fielded via Qualtrics with demographic quotas
2. **Electoral Database**: 10,328 prosecutor elections (2000-2024)
3. **Notable Prosecutors**: 50 nationally prominent DAs rated by respondents

### Key Variables

- **Ideology Rating**: 4-point scale (Very Traditional → Very Progressive)
- **Familiarity Rate**: Proportion providing substantive ratings
- **Electoral Competitiveness**: Win margin, contested vs. uncontested races

### Matching Algorithm

The electoral matcher uses a multi-stage fuzzy matching approach:

```python
class ElectionMatcher:
    """Match survey prosecutors to election records with improved matching"""
    
    def find_matches(self, prosecutor_row):
        # 1. Standardize names and jurisdictions
        # 2. Apply nickname resolution (Bob ↔ Robert)
        # 3. Match on state + last name + jurisdiction
        # 4. Validate with first name compatibility
        return matched_df, match_method, fname_matched
```

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/prosecutor-ideology-survey.git
cd prosecutor-ideology-survey

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run the main analysis
python analysis/prosecutor_analysis_1.py

# Generate visualizations
python analysis/visualize_notables_ULTIMATE_8_VERSIONS.py
```

## Sample Output

The analysis generates:
- Prosecutor ideology distributions by state
- Familiarity rates vs. electoral outcomes
- Progressive vs. traditional prosecutor comparisons
- Geographic visualizations of ideology patterns

## Data Availability

Due to privacy considerations, raw survey data is not included. A sample dataset is provided for code testing. Full data available upon request for academic purposes.

## Related Publications

- *Public Opinion Quarterly* (forthcoming): Prosecutor Recall Elections and Public Opinion

## Author

**Dvir Yogev**  
Post-Doctoral Researcher  
Criminal Law & Justice Center, UC Berkeley Law

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Berkeley Law Criminal Justice Center
- Survey respondents and research assistants
