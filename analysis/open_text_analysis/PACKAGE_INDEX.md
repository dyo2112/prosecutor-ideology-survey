# Python Scripts Package - Complete Index

## 📦 What You're Getting

This package contains **EVERYTHING** you need to reproduce the progressive prosecutor survey analysis in Python. Below is a complete guide to all files.

---

## 📄 Files Overview

### 🐍 Python Scripts (3 options - pick what works for you!)

#### 1. **complete_analysis_script.py** ⭐ RECOMMENDED
- **What it is:** Full reproduction of entire analysis
- **When to use:** When you want all analyses and visualizations
- **Outputs:** 
  - cleaned_responses.csv (cleaned data)
  - survey_overview_charts.png (4-panel overview)
  - position_comparison_charts.png (position analysis)
  - impact_sentiment_chart.png (impact visualization)
  - Plus detailed console output
- **Run time:** ~1-2 minutes
- **Lines of code:** 565 lines, fully commented

#### 2. **quick_start.py** ⚡ FASTEST
- **What it is:** Simplified version with core analysis only
- **When to use:** When you just want basic theme frequencies
- **Outputs:**
  - quick_themes.png (simple bar chart)
  - quick_data.csv (cleaned data)
- **Run time:** ~10 seconds
- **Lines of code:** 50 lines, bare essentials

#### 3. **analysis_notebook.ipynb** 🔬 INTERACTIVE
- **What it is:** Jupyter notebook for step-by-step exploration
- **When to use:** When you want to explore data interactively
- **Outputs:** Whatever you create in the cells
- **Run time:** As long as you want
- **Cells:** 15 code cells you can run individually

---

### 📋 Documentation Files

#### 4. **README.md** 📖
- Complete usage instructions
- Installation guide
- Troubleshooting section
- Customization tips
- Advanced usage examples
- ~300 lines of documentation

#### 5. **requirements.txt** 📦
- Python package dependencies
- Use with: `pip install -r requirements.txt`
- Packages: pandas, numpy, matplotlib, seaborn, openpyxl

#### 6. **THIS FILE** (package_index.md)
- Overview of all files
- Decision guide for which script to use
- Quick reference

---

## 🎯 Which Script Should I Use?

### Use **complete_analysis_script.py** if:
✅ You want to replicate the full analysis exactly  
✅ You need all visualizations for a paper/presentation  
✅ You want comprehensive console output  
✅ You're comfortable running Python scripts from terminal  

### Use **quick_start.py** if:
✅ You just want basic theme counts  
✅ You're new to Python and want something simple  
✅ You need results fast  
✅ You'll do deeper analysis elsewhere (R, Stata, etc.)  

### Use **analysis_notebook.ipynb** if:
✅ You use Jupyter notebooks regularly  
✅ You want to explore data interactively  
✅ You want to modify analysis on the fly  
✅ You're teaching/presenting and want to show code  

---

## 🚀 Quick Start Guide

### Option A: Full Analysis (Recommended)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Put your data file in the same folder
# (Make sure it's named 'open-text.xlsx' or edit line 533 in script)

# 3. Run the script
python complete_analysis_script.py

# 4. Check your outputs!
```

### Option B: Quick Analysis

```bash
pip install pandas matplotlib seaborn openpyxl
python quick_start.py
```

### Option C: Interactive Notebook

```bash
pip install jupyter pandas matplotlib seaborn openpyxl
jupyter notebook analysis_notebook.ipynb
# Then run cells in your browser
```

---

## 📊 What Analyses Are Included?

All three scripts include:
- ✅ Theme frequency analysis
- ✅ Basic visualizations
- ✅ Data cleaning

**complete_analysis_script.py** additionally includes:
- ✅ Professional position comparisons
- ✅ Impact sentiment analysis
- ✅ Critical perspective identification
- ✅ Specific policy mention counts
- ✅ Word frequency analysis
- ✅ Response length analysis
- ✅ Key phrase tracking
- ✅ Multiple visualization types

**analysis_notebook.ipynb** additionally includes:
- ✅ Interactive exploration
- ✅ Custom analysis cells
- ✅ Example searching
- ✅ Step-by-step documentation

---

## 💾 Expected Outputs

### From complete_analysis_script.py:
```
your_folder/
├── open-text.xlsx (your input)
├── complete_analysis_script.py
├── cleaned_responses.csv ← NEW
├── survey_overview_charts.png ← NEW
├── position_comparison_charts.png ← NEW
└── impact_sentiment_chart.png ← NEW
```

### From quick_start.py:
```
your_folder/
├── open-text.xlsx (your input)
├── quick_start.py
├── quick_data.csv ← NEW
└── quick_themes.png ← NEW
```

### From analysis_notebook.ipynb:
```
(Whatever you create in the notebook)
+ cleaned_data.csv
+ theme_analysis.csv
+ position_comparison.csv
```

---

## 🔧 Common Modifications

### Change Input File Path
In any script, look for:
```python
INPUT_FILE = 'open-text.xlsx'
```
Change to your file path:
```python
INPUT_FILE = '/Users/dvir/Documents/research/my_data.xlsx'
```

### Change Output Names
Look for `savefig()` or `to_csv()` calls:
```python
plt.savefig('MY_CUSTOM_NAME.png')
df.to_csv('MY_CUSTOM_NAME.csv')
```

### Add New Themes
Find the `themes` dictionary and add:
```python
themes = {
    'Rehabilitation': ['rehab', 'treatment'],
    'Your New Theme': ['keyword1', 'keyword2'],  # Add this
    # ... rest of themes
}
```

### Change Colors
Find color definitions and modify:
```python
colors = ['#3498db', '#e74c3c', '#2ecc71']  # Blue, red, green
# Change to your preferred hex colors
```

---

## 📚 File Sizes

| File | Size | Type |
|------|------|------|
| complete_analysis_script.py | ~25 KB | Python script |
| quick_start.py | ~2 KB | Python script |
| analysis_notebook.ipynb | ~15 KB | Jupyter notebook |
| README.md | ~18 KB | Documentation |
| requirements.txt | ~1 KB | Dependencies |
| package_index.md | ~8 KB | This file |
| **TOTAL** | **~69 KB** | **6 files** |

---

## 🆘 Troubleshooting Quick Reference

**"ModuleNotFoundError: No module named 'pandas'"**
→ Run: `pip install -r requirements.txt`

**"FileNotFoundError: [Errno 2] No such file or directory: 'open-text.xlsx'"**
→ Check file path on line 533 (complete) or line 10 (quick start)

**Charts don't display in Jupyter**
→ Make sure `%matplotlib inline` is in first cell

**Script runs but no output files**
→ Check permissions in your folder, try saving to Desktop

**"UnicodeDecodeError"**
→ Your file has encoding issues, open in Excel and re-save

---

## 📞 Getting Help

1. **Check the README.md** - Most questions answered there
2. **Look at inline comments** - Scripts are heavily documented
3. **Try the quick_start.py first** - Simplest version to debug
4. **Check line numbers** - Error messages tell you exactly where problem is

---

## 🎓 For Academic Use

### Replication Package
Include these files in your replication package:
- ✅ complete_analysis_script.py
- ✅ requirements.txt
- ✅ README.md
- ✅ Your data file (if shareable)

### Citation
If you use these scripts in your research:
```
Analysis conducted using Python scripts created by Claude (Anthropic) 
for criminal justice survey research, October 2025.
```

### Sharing with Coauthors
Send them:
1. This entire folder (all 6 files)
2. Your data file
3. Say: "Run complete_analysis_script.py"

That's it! They'll get the exact same results you did.

---

## ✅ Final Checklist

Before running any script:
- [ ] Installed Python (3.8 or higher)
- [ ] Installed dependencies (`pip install -r requirements.txt`)
- [ ] Have your data file in the same folder
- [ ] Updated INPUT_FILE path if needed
- [ ] Have write permissions in the folder

Ready? Pick your script and run it! 🚀

---

**Package created:** October 2025  
**For:** Dr. Dvir Raz, UC Berkeley Law  
**Project:** Progressive Prosecutor Survey Analysis  
**Questions?** Check README.md first, then ask!
