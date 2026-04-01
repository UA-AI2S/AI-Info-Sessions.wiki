# Session 10: AI-Assisted Data Exploration and Cleaning

***

**Presentation Slides: [https://tinyurl.com/AI-DataWrangling](https://tinyurl.com/AI-DataWrangling)**


***


**Problem Context:** A graduate student receives a messy dataset with missing values, inconsistent formatting, and unclear variable relationships.
**Learning Objectives:**

* Explore datasets using AI-powered analytical tools
* Generate data cleaning and preprocessing pipelines
* Evaluate data quality and identify anomalies with AI assistance

**AI Tools Introduced:**

* ChatGPT Advanced Data Analysis (Code Interpreter)
* Julius AI - natural language data analysis
* DataRobot - automated machine learning platform (demo)

**Activities:**

* Upload real dataset; generate exploratory analysis using AI
* Create data cleaning scripts through conversational prompting
* Interpret AI-generated statistical summaries and visualizations


## Example Conversation with Claude:

**You:**
```
I have a dataset with household income that's inconsistently formatted:
- Some values: "$45,000"
- Some values: "45000"
- Some values: "45"
- Some values: "45k"
- Some values: "NA"

I need to convert all to numeric thousands (so 45, not 45000). 
Write Python code to clean this column.
```
**Claude:**

```python
import pandas as pd
import re

def clean_income(value):
    """
    Convert various income formats to numeric thousands.
    
    Examples:
    "$45,000" → 45.0
    "45000" → 45.0
    "45" → 45.0
    "45k" → 45.0
    "NA" → NaN
    """
    if pd.isna(value) or value in ['NA', 'N/A', 'n/a', '']:
        return pd.NA
    
    # Convert to string and clean
    value = str(value).strip()
    
    # Remove $ and commas
    value = value.replace('$', '').replace(',', '')
    
    # Handle 'k' suffix (already in thousands)
    if value.lower().endswith('k'):
        return float(value[:-1])
    
    # Convert to number
    try:
        num = float(value)
        # If value seems to be in dollars (>1000), convert to thousands
        if num > 1000:
            return num / 1000
        else:
            return num
    except ValueError:
        return pd.NA

# Apply to dataframe
df['income_clean'] = df['household_income'].apply(clean_income)

# Verify results
print("Original values:")
print(df['household_income'].head(10))
print("\nCleaned values:")
print(df['income_clean'].head(10))
print(f"\nMissing values: {df['income_clean'].isna().sum()}")
```

**Key Advantages:**
- ✓ Code includes documentation
- ✓ Handles multiple edge cases you might not think of
- ✓ Includes verification step
- ✓ Explains logic in comments

---

**Iterative Refinement:**

**You:**

Good! But I also need to:
1. Flag values outside reasonable range (0-500k)
2. Create a log of what transformations were applied
3. Handle the case where someone entered monthly instead of annual income

```python
import pandas as pd
import re
import numpy as np

def clean_income_advanced(df, income_col='household_income'):
    """
    Clean income data with logging and validation.
    """
    # Create log dataframe
    cleaning_log = []
    
    def process_value(value, idx):
        original = value
        
        # Handle missing
        if pd.isna(value) or value in ['NA', 'N/A', 'n/a', '']:
            cleaning_log.append({
                'index': idx,
                'original': original,
                'cleaned': np.nan,
                'transformation': 'marked_as_missing'
            })
            return pd.NA
        
        # Clean and convert
        value = str(value).strip().replace('$', '').replace(',', '')
        
        transformation = 'none'
        
        # Handle 'k' suffix
        if value.lower().endswith('k'):
            num = float(value[:-1])
            transformation = 'removed_k_suffix'
        else:
            try:
                num = float(value)
                if num > 1000:
                    num = num / 1000
                    transformation = 'converted_dollars_to_thousands'
            except ValueError:
                cleaning_log.append({
                    'index': idx,
                    'original': original,
                    'cleaned': np.nan,
                    'transformation': 'unparseable_value'
                })
                return pd.NA
        
        # Check for possible monthly income (very low values)
        if 0 < num < 5:  # Likely monthly, convert to annual
            num = num * 12
            transformation = f'{transformation}_assumed_monthly'
        
        # Range validation
        if num < 0 or num > 500:
            cleaning_log.append({
                'index': idx,
                'original': original,
                'cleaned': num,
                'transformation': f'{transformation}_OUT_OF_RANGE',
                'flag': 'review_needed'
            })
        else:
            cleaning_log.append({
                'index': idx,
                'original': original,
                'cleaned': num,
                'transformation': transformation
            })
        
        return num
    
    # Process all values
    df['income_clean'] = [process_value(val, idx) 
                          for idx, val in enumerate(df[income_col])]
    
    # Create log dataframe
    log_df = pd.DataFrame(cleaning_log)
    
    return df, log_df

# Apply cleaning
df_cleaned, log = clean_income_advanced(df)

# Review transformations
print("Transformation Summary:")
print(log['transformation'].value_counts())
print("\nValues flagged for review:")
print(log[log.get('flag') == 'review_needed'])
```

**This demonstrates:**
- AI can iteratively refine code based on new requirements
- Generates production-quality code with logging
- Anticipates edge cases
- Documents decisions

---

## Exercise 2 - Sample Solution & Analysis

 **Sample Strong Prompt:**
```
I have a dataset column called 'water_source' with inconsistent 
categorical values. I need to standardize into 3 categories: 
'Well', 'Municipal', 'Rainwater'.

Current values include (examples):
- Well variations: "Well", "well", "WELL", "Private Well", "priv well"
- Municipal variations: "Municipal", "city water", "City Water", "Public", "Tap"
- Rainwater variations: "Rain", "rainwater", "Rain Water"
- Missing/Unknown: "NA", "unknown", "", blank cells

Requirements:
1. Write Python/pandas code to standardize these values
2. Create an explicit mapping dictionary so I can see all transformations
3. Handle case-insensitivity
4. Flag any values that don't fit clear categories for human review
5. Log how many records were changed for each transformation
6. Include validation: show count of each category before/after
7. Make it easy to add new mappings as I discover more variations

Please include:
- Comments explaining the logic
- A summary report of transformations
- Handling for future unknown values
```

**Expected AI-Generated Code (Example):**

```python
import pandas as pd
import numpy as np

def standardize_water_source(df, column='water_source'):
    """
    Standardize water source categories with logging and validation.
    """
    
    # Define mapping dictionary
    mapping = {
        # Well variations
        'well': 'Well',
        'private well': 'Well',
        'priv well': 'Well',
        
        # Municipal variations
        'municipal': 'Municipal',
        'municipal water': 'Municipal',
        'city water': 'Municipal',
        'public': 'Municipal',
        'public water': 'Municipal',
        'tap': 'Municipal',
        
        # Rainwater variations
        'rain': 'Rainwater',
        'rainwater': 'Rainwater',
        'rain water': 'Rainwater',
    }
    
    # Create cleaning log
    transformation_log = []
    flagged_for_review = []
    
    # Store original for comparison
    df['water_source_original'] = df[column].copy()
    
    def clean_value(value):
        # Handle missing/unknown
        if pd.isna(value) or value in ['', 'NA', 'unknown']:
            return 'Unknown'
        
        # Standardize to lowercase for matching
        value_clean = str(value).strip().lower()
        
        # Apply mapping
        if value_clean in mapping:
            return mapping[value_clean]
        else:
            # Flag unexpected values for review
            flagged_for_review.append(value)
            return 'FLAGGED_FOR_REVIEW'
    
    # Apply transformation
    df['water_source_clean'] = df[column].apply(clean_value)
    
    # Generate transformation log
    changes = df.groupby(['water_source_original', 'water_source_clean']).size()
    
    print("=" * 60)
    print("WATER SOURCE STANDARDIZATION REPORT")
    print("=" * 60)
    
    print("\nOriginal value distribution:")
    print(df['water_source_original'].value_counts())
    
    print("\nCleaned value distribution:")
    print(df['water_source_clean'].value_counts())
    
    print("\nTransformation mapping:")
    for (orig, clean), count in changes.items():
        if orig != clean:
            print(f"{orig:20s} → {clean:20s} ({count} records)")
    
    # Report flagged values
    if flagged_for_review:
        print("\n⚠️  VALUES FLAGGED FOR REVIEW:")
        print(f"Found {len(set(flagged_for_review))} unique unexpected values:")
        for val in set(flagged_for_review):
            print(f"  - '{val}'")
        print("\nRecommendation: Add these to mapping dictionary or recode manually")
    
    print("\n" + "=" * 60)
    
    return df, list(set(flagged_for_review))

# Apply cleaning
df_cleaned, flagged = standardize_water_source(df)

# Optionally: Review and update mapping for flagged values
if flagged:
    print("\nTo handle flagged values, add to mapping dictionary:")
    for val in flagged:
        print(f"  '{val.lower()}': '[Well/Municipal/Rainwater]',")
```
---

## EXERCISE 3: Interpreting AI Analysis

**SELF-REGULATED EXERCISE 3: Critical Analysis of AI-Generated Results**

**Objective:** Practice evaluating AI-generated data analysis outputs with domain knowledge and statistical reasoning

**Scenario:**
AI has analyzed Maria's water quality dataset and produced these outputs. Your task is to evaluate them critically.

**AI-Generated Finding #1:**
```
"Analysis reveals that households using well water have 
significantly higher illness days (mean = 12.4 days/year) 
compared to municipal water users (mean = 6.2 days/year). 
Correlation between bacterial count and illness days is r = 0.31.

Recommendation: Switch all households to municipal water to 
reduce illness by approximately 50%."
```

**AI-Generated Finding #2:**
```
"Detected 15 outlier households with >25 illness days per year.
Flagged as potential data entry errors. Recommend removal 
before analysis."
```

**AI-Generated Finding #3:**
```
"Missing income data is completely random (MCAR). Safe to use 
listwise deletion or mean imputation without bias."
```

---

**Your Task (6 minutes):**

**Part 1: Evaluate Finding #1 (2 minutes)**
```
What's valid about this finding?
_______________________________________

What's problematic or missing?
_______________________________________

What additional analysis is needed before accepting 
the recommendation?
☐ _________________________________
☐ _________________________________
☐ _________________________________

What domain knowledge should inform interpretation?
_______________________________________
```

**Part 2: Evaluate Finding #2 (2 minutes)**
```
Should you automatically remove these 15 "outlier" households?
☐ Yes, definitely
☐ No, definitely not
☐ Depends - need more information

Why or why not?
_______________________________________

What should you check before deciding?
_______________________________________

Could these outliers be scientifically important?
_______________________________________
```

**Part 3: Evaluate Finding #3 (2 minutes)**
```
Is the AI's assessment of missing data mechanism testable?
☐ Yes ☐ No

How would you verify if income data is truly MCAR?
_______________________________________

What problems could arise from accepting this without 
verification?
_______________________________________

What would you do instead?
_______________________________________
```

**Critical Analysis of AI Findings:**

### Finding #1 Analysis: Water Source & Illness

**What's Valid:**
- ✓ Descriptive statistics are probably accurate
- ✓ Difference between groups is observable
- ✓ Correlation coefficient is quantifiable

**What's Problematic:**

**1. Causation vs. Correlation:**
- ❌ AI jumped from correlation to causal recommendation
- ❌ Many confounding variables not considered:
  - Income differences (can municipal users afford better healthcare?)
  - Geographic clustering (municipal users in towns with hospitals?)
  - Household characteristics (size, age distribution)
  - Health behaviors (hygiene practices)

**2. Statistical Significance Not Reported:**
- Is the difference statistically significant?
- What's the confidence interval?
- What's the sample size in each group?
- Could this be due to chance?

**3. Weak Correlation Ignored:**
- r = 0.31 between bacterial count and illness is weak
- Only explains ~10% of variance (r² = 0.096)
- Suggests bacterial count is NOT the main driver
- Undermines water source → bacteria → illness hypothesis

**What You Should Do:**
```
☐ Run statistical test (t-test or Mann-Whitney U)
☐ Check for confounding variables (income, location, household size)
☐ Examine if bacterial count actually differs by water source
☐ Consider multivariate analysis (regression controlling for confounds)
☐ Look at geographic patterns (clustering by region?)
☐ Investigate outliers in each group
☐ Check temporal patterns (seasonal effects?)
```

**Revised Conclusion:**
"Well water users report more illness days, but causation is unclear. Confounding by socioeconomic factors likely. Need controlled analysis before policy recommendations."

---

### Finding #2 Analysis: Outliers

**Should You Remove 15 "Outlier" Households?**

**Answer: NO - At least not automatically**

**Why Outliers Might Be Legitimate:**
- Immunocompromised individuals (real higher illness rates)
- Households with young children or elderly (vulnerable populations)
- Chronic health conditions unrelated to water
- Living in specific contaminated areas (geographic cluster)
- Recall bias (some people report all minor illnesses)

**Why Outliers Might Be Errors:**
- Data entry: Entered "30" instead of "3"
- Unit confusion: Entered days per month instead of per year
- Misunderstood question: Reported household total vs. per person

**What You MUST Do Before Removing:**
```
☐ Examine those 15 records in detail - what else is unusual?
☐ Check if outliers cluster (same location, water source, interviewer?)
☐ Look for patterns (all high income? all low income?)
☐ Contact original researchers if possible (are these known cases?)
☐ Consider if outliers represent important vulnerable population
☐ Check if removing them changes conclusions dramatically
```

**Best Practice:**

1. Analyze data WITH outliers
2. Analyze data WITHOUT outliers
3. Compare results
4. Report both analyses
5. Discuss why you made final decision

Alternative to Removal:

- Use robust statistical methods (median instead of mean)
- Use transformation (log-transform to reduce outlier influence)
- Include as sensitivity analysis
- Model separately if distinct population


### Finding #3 Analysis: Missing Data Mechanism

Is Income Data "Missing Completely at Random" (MCAR)? <br>
Answer: Probably NOT - Need to Test<br>

Why AI's Assumption is Dangerous: <br>
MCAR means: Missingness is unrelated to ANY variable (observed or unobserved)

Example: Coin flip determined whether income was recorded

More Likely Scenarios:

MAR (Missing at Random):

- High-income people less likely to report (related to observed income)
- Lower education less likely to complete survey (related to observed education)
- Younger people skip financial questions (related to observed age)

MNAR (Missing Not at Random):

- People with very low income refuse to report (related to unobserved true income)
- Households receiving government benefits skip income questions

How to Test:

```python
# Check if missingness relates to other variables
import pandas as pd

# Create missingness indicator
df['income_missing'] = df['income'].isna()

# Compare groups on other variables
print("Comparison of characteristics by income missingness:")
print(df.groupby('income_missing')[['age', 'education_years', 
                                     'household_size', 'illness_days']].mean())

# Statistical test
from scipy.stats import ttest_ind
has_income = df[df['income_missing'] == False]['illness_days']
missing_income = df[df['income_missing'] == True]['illness_days']
t_stat, p_value = ttest_ind(has_income, missing_income)
print(f"Illness days differ by income missingness? p = {p_value:.3f}")
```

**If missingness is related to other variables → NOT MCAR**

**Consequences of Wrong Assumption:**
- Listwise deletion: Biased results if MAR or MNAR
- Mean imputation: Artificially reduces variance, biases relationships
- Analysis may favor certain groups

**Better Approaches:**
- Multiple imputation (accounts for uncertainty)
- Sensitivity analysis (compare methods)
- Model missingness explicitly
- Report amount and pattern of missingness

**Key Lessons:**

**AI Can:**
- ✓ Perform calculations accurately
- ✓ Generate standard analyses quickly
- ✓ Identify patterns in data

**AI Cannot (Yet):**
- ✗ Apply domain knowledge about context
- ✗ Distinguish causation from correlation
- ✗ Make nuanced decisions about outliers
- ✗ Test missing data mechanisms properly
- ✗ Consider ethical implications
- ✗ Know field-specific conventions

**Your Responsibility:**
- Question AI's assumptions
- Apply domain expertise
- Verify statistical claims
- Consider alternative explanations
- Make final judgments about data treatment

**Golden Rule:**
*AI generates hypotheses and suggestions. Humans must verify, contextualize, and decide.*

---

## AI-Assisted EDA Workflow:

**Prompt to Claude/ChatGPT:**
```
I've uploaded a cleaned dataset about household water quality 
and health outcomes in rural Arizona. Please conduct a 
comprehensive exploratory data analysis:

1. DATA OVERVIEW:
   - Dimensions, data types
   - Missing value summary
   - Key variable distributions

2. UNIVARIATE ANALYSIS:
   - Summary statistics for numeric variables
   - Frequency distributions for categorical variables
   - Identify any concerning patterns or outliers

3. BIVARIATE ANALYSIS:
   - Correlations between numeric variables
   - Relationships between health outcomes and water quality
   - Differences across household types (well vs municipal)

4. VISUALIZATIONS:
   - Distribution plots for key variables
   - Correlation heatmap
   - Comparison plots for main groups
   - Any other plots that reveal interesting patterns

5. PRELIMINARY INSIGHTS:
   - Notable patterns or trends
   - Potential relationships to investigate
   - Data quality concerns remaining
   - Suggested next steps for analysis

Generate Python code for each analysis with clear output and 
visualizations. Include interpretations of what the results mean.
```
**AI-Generated EDA Output Example:**

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('rural_water_health_cleaned.csv')

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS: RURAL ARIZONA WATER & HEALTH")
print("=" * 70)

# ===== 1. DATA OVERVIEW =====
print("\n📊 DATA OVERVIEW")
print(f"Rows: {len(df)}")
print(f"Columns: {len(df.columns)}")
print(f"\nData types:\n{df.dtypes.value_counts()}")
print(f"\nMemory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# Missing values
missing = df.isnull().sum()
missing_pct = 100 * missing / len(df)
missing_df = pd.DataFrame({
    'Missing_Count': missing,
    'Missing_Percent': missing_pct
}).sort_values('Missing_Percent', ascending=False)
print("\n🔍 Missing Values:")
print(missing_df[missing_df.Missing_Count > 0])

# ===== 2. UNIVARIATE ANALYSIS =====
print("\n\n📈 NUMERIC VARIABLE SUMMARY")
numeric_cols = df.select_dtypes(include=[np.number]).columns
print(df[numeric_cols].describe())

# Distribution plots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Distributions of Key Numeric Variables', fontsize=16)

for idx, col in enumerate(['household_size', 'ph_level', 
                           'bacterial_count', 'illness_days',
                           'income_thousands', 'water_usage_gallons']):
    ax = axes[idx // 3, idx % 3]
    ax.hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
    ax.set_title(col)
    ax.set_ylabel('Frequency')
    
    # Add statistics
    mean_val = df[col].mean()
    median_val = df[col].median()
    ax.axvline(mean_val, color='red', linestyle='--', 
               label=f'Mean: {mean_val:.2f}')
    ax.axvline(median_val, color='green', linestyle='--', 
               label=f'Median: {median_val:.2f}')
    ax.legend()

plt.tight_layout()
plt.show()

# Categorical variables
print("\n\n📊 CATEGORICAL VARIABLE FREQUENCIES")
categorical_cols = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts())
    print(f"Unique values: {df[col].nunique()}")

# ===== 3. BIVARIATE ANALYSIS =====
print("\n\n🔗 CORRELATIONS")
corr_matrix = df[numeric_cols].corr()
print(corr_matrix)

# Correlation heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": .8})
plt.title('Correlation Matrix: Water Quality & Health Variables')
plt.tight_layout()
plt.show()

# Key relationship: Water source vs health outcomes
print("\n\n💧 WATER SOURCE COMPARISON")
water_health = df.groupby('water_source_clean').agg({
    'illness_days': ['mean', 'median', 'std'],
    'ph_level': 'mean',
    'bacterial_count': 'mean'
}).round(2)
print(water_health)

# Visualization: Health outcomes by water source
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Illness days by water source
df.boxplot(column='illness_days', by='water_source_clean', ax=axes[0])
axes[0].set_title('Illness Days by Water Source')
axes[0].set_xlabel('Water Source')
axes[0].set_ylabel('Days of Illness (per year)')

# Bacterial count by water source
df.boxplot(column='bacterial_count', by='water_source_clean', ax=axes[1])
axes[1].set_title('Bacterial Count by Water Source')
axes[1].set_xlabel('Water Source')
axes[1].set_ylabel('Bacterial Count (CFU/100ml)')

plt.suptitle('')  # Remove default title
plt.tight_layout()
plt.show()

# ===== 4. KEY INSIGHTS =====
print("\n\n💡 PRELIMINARY INSIGHTS")

# Correlation insights
high_corr = corr_matrix[(corr_matrix > 0.5) & (corr_matrix < 1.0)]
print("\n🔴 Strong positive correlations (>0.5):")
for i in range(len(high_corr)):
    for j in range(i+1, len(high_corr)):
        if not pd.isna(high_corr.iloc[i, j]) and high_corr.iloc[i, j] > 0.5:
            print(f"  {high_corr.index[i]} ↔ {high_corr.columns[j]}: "
                  f"{high_corr.iloc[i, j]:.3f}")

# Water source insights
well_illness = df[df.water_source_clean == 'Well']['illness_days'].mean()
muni_illness = df[df.water_source_clean == 'Municipal']['illness_days'].mean()
print(f"\n🏥 Health outcome comparison:")
print(f"  Well users: {well_illness:.2f} illness days/year (avg)")
print(f"  Municipal users: {muni_illness:.2f} illness days/year (avg)")
print(f"  Difference: {abs(well_illness - muni_illness):.2f} days "
      f"({'Well worse' if well_illness > muni_illness else 'Municipal worse'})")

# Outliers
print("\n⚠️  Potential outliers detected:")
for col in ['household_size', 'illness_days', 'bacterial_count']:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    print(f"  {col}: {len(outliers)} outliers "
          f"({100*len(outliers)/len(df):.1f}%)")

print("\n\n📋 RECOMMENDED NEXT STEPS:")
print("1. Investigate outliers in household_size and illness_days")
print("2. Statistical test: Is difference in illness_days by water "
      "source significant?")
print("3. Examine if bacterial_count mediates relationship between "
      "water source and illness")
print("4. Consider multivariate analysis controlling for income "
      "and household size")
print("5. Check for geographic clustering of health outcomes")
```

----

## AI-Generated Pipeline Structure

```python
"""
Water Quality & Health Data Cleaning Pipeline
University of Arizona - Public Health Department

Author: Maria Rodriguez
Created: 2024-01-20
Last Modified: 2024-01-25

This pipeline standardizes and cleans household water quality 
and health survey data for analysis.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cleaning_pipeline.log'),
        logging.StreamHandler()
    ]
)

class WaterHealthDataCleaner:
    """
    Comprehensive data cleaning pipeline for water health survey data.
    """
    
    def __init__(self, input_path, output_dir='cleaned_data'):
        """
        Initialize cleaner with input data.
        
        Args:
            input_path: Path to raw data CSV
            output_dir: Directory to save cleaned outputs
        """
        self.input_path = Path(input_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.df = None
        self.df_original = None
        self.cleaning_log = []
        
        logging.info(f"Initialized cleaner for {input_path}")
    
    def load_data(self):
        """Load raw data and create backup."""
        try:
            self.df = pd.read_csv(self.input_path)
            self.df_original = self.df.copy()
            logging.info(f"Loaded {len(self.df)} records, "
                        f"{len(self.df.columns)} columns")
            self._log_step('load_data', 
                          f"Initial load: {len(self.df)} records")
        except Exception as e:
            logging.error(f"Failed to load data: {e}")
            raise
    
    def remove_empty_rows(self):
        """Remove completely empty rows."""
        initial_count = len(self.df)
        self.df = self.df.dropna(how='all')
        removed = initial_count - len(self.df)
        
        if removed > 0:
            logging.info(f"Removed {removed} completely empty rows")
            self._log_step('remove_empty_rows', 
                          f"Removed {removed} empty rows")
    
    def standardize_dates(self, date_column='LastVisit'):
        """Convert dates to YYYY-MM-DD format."""
        logging.info(f"Standardizing {date_column}")
        
        def parse_date(date_str):
            if pd.isna(date_str):
                return pd.NaT
            
            # Try multiple formats
            for fmt in ['%Y-%m-%d', '%m/%d/%Y', '%d-%b-%y', '%Y/%m/%d']:
                try:
                    return pd.to_datetime(date_str, format=fmt)
                except:
                    continue
            
            # If no format works, log and return NaT
            logging.warning(f"Could not parse date: {date_str}")
            return pd.NaT
        
        original_missing = self.df[date_column].isna().sum()
        self.df[date_column] = self.df[date_column].apply(parse_date)
        new_missing = self.df[date_column].isna().sum()
        
        unparseable = new_missing - original_missing
        if unparseable > 0:
            logging.warning(f"{unparseable} dates could not be parsed")
        
        self._log_step('standardize_dates', 
                      f"Standardized {date_column}, "
                      f"{unparseable} unparseable")
    
    def clean_income(self, income_column='household_income'):
        """Standardize income to numeric thousands."""
        logging.info(f"Cleaning {income_column}")
        
        def clean_income_value(value):
            if pd.isna(value) or value in ['NA', 'N/A', 'n/a', '']:
                return pd.NA
            
            value = str(value).strip().replace('$', '').replace(',', '')
            
            if value.lower().endswith('k'):
                try:
                    return float(value[:-1])
                except:
                    return pd.NA
            
            try:
                num = float(value)
                return num / 1000 if num > 1000 else num
            except:
                logging.warning(f"Could not parse income: {value}")
                return pd.NA
        
        original_missing = self.df[income_column].isna().sum()
        self.df[f'{income_column}_clean'] = \
            self.df[income_column].apply(clean_income_value)
        new_missing = self.df[f'{income_column}_clean'].isna().sum()
        
        self._log_step('clean_income',
                      f"Cleaned {income_column}, "
                      f"missing: {original_missing} → {new_missing}")
    
    def standardize_categorical(self, column, mapping):
        """
        Standardize categorical variable using mapping dictionary.
        
        Args:
            column: Column name to standardize
            mapping: Dict mapping original values to standard values
        """
        logging.info(f"Standardizing categorical: {column}")
        
        def standardize_value(value):
            if pd.isna(value) or value == '':
                return 'Unknown'
            
            value_lower = str(value).strip().lower()
            
            if value_lower in mapping:
                return mapping[value_lower]
            else:
                logging.warning(f"Unexpected value in {column}: {value}")
                return 'FLAGGED_FOR_REVIEW'
        
        self.df[f'{column}_clean'] = self.df[column].apply(standardize_value)
        
        # Log transformation summary
        value_counts = self.df[f'{column}_clean'].value_counts()
        self._log_step('standardize_categorical',
                      f"{column}: {dict(value_counts)}")
    
    def validate_ranges(self, validations):
        """
        Validate numeric columns are within expected ranges.
        
        Args:
            validations: Dict of {column: (min, max)} tuples
        """
        logging.info("Validating numeric ranges")
        
        for column, (min_val, max_val) in validations.items():
            out_of_range = self.df[
                (self.df[column] < min_val) | (self.df[column] > max_val)
            ]
            
            if len(out_of_range) > 0:
                logging.warning(f"{column}: {len(out_of_range)} values "
                              f"outside range [{min_val}, {max_val}]")
                logging.warning(f"Out of range values: "
                              f"{out_of_range[column].tolist()}")
                
                self._log_step('validate_ranges',
                              f"{column}: {len(out_of_range)} out of range")
    
    def remove_duplicates(self, subset=None):
        """Remove duplicate records."""
        initial_count = len(self.df)
        self.df = self.df.drop_duplicates(subset=subset)
        removed = initial_count - len(self.df)
        
        if removed > 0:
            logging.info(f"Removed {removed} duplicate records")
            self._log_step('remove_duplicates', 
                          f"Removed {removed} duplicates")
    
    def generate_report(self):
        """Generate comprehensive cleaning report."""
        report = {
            'original_records': len(self.df_original),
            'final_records': len(self.df),
            'original_columns': len(self.df_original.columns),
            'final_columns': len(self.df.columns),
            'cleaning_steps': len(self.cleaning_log),
            'timestamp': datetime.now().isoformat()
        }
        
        # Create cleaning log dataframe
        log_df = pd.DataFrame(self.cleaning_log)
        
        return report, log_df
    
    def save_outputs(self, cleaned_filename='data_cleaned.csv'):
        """Save cleaned data, log, and report."""
        # Save cleaned data
        cleaned_path = self.output_dir / cleaned_filename
        self.df.to_csv(cleaned_path, index=False)
        logging.info(f"Saved cleaned data to {cleaned_path}")
        
        # Save cleaning log
        report, log_df = self.generate_report()
        log_path = self.output_dir / 'cleaning_log.csv'
        log_df.to_csv(log_path, index=False)
        logging.info(f"Saved cleaning log to {log_path}")
        
        # Save summary report
        import json
        report_path = self.output_dir / 'cleaning_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        logging.info(f"Saved report to {report_path}")
        
        return cleaned_path, log_path, report_path
    
    def _log_step(self, step_name, description):
        """Internal method to log cleaning steps."""
        self.cleaning_log.append({
            'step': step_name,
            'description': description,
            'timestamp': datetime.now().isoformat()
        })
    
    def run_full_pipeline(self):
        """Execute complete cleaning pipeline."""
        logging.info("=" * 60)
        logging.info("STARTING FULL CLEANING PIPELINE")
        logging.info("=" * 60)
        
        # Define categorical mappings
        water_source_mapping = {
            'well': 'Well',
            'private well': 'Well',
            'municipal': 'Municipal',
            'city water': 'Municipal',
            'public': 'Municipal',
            'tap': 'Municipal',
            'rain': 'Rainwater',
            'rainwater': 'Rainwater',
        }
        
        # Define range validations
        range_validations = {
            'household_size': (1, 20),
            'ph_level': (0, 14),
            'illness_days': (0, 365),
            'income_thousands': (0, 500),
        }
        
        # Execute pipeline steps
        self.load_data()
        self.remove_empty_rows()
        self.standardize_dates('LastVisit')
        self.clean_income('household_income')
        self.standardize_categorical('water_source', water_source_mapping)
        self.validate_ranges(range_validations)
        self.remove_duplicates()
        
        # Save outputs
        paths = self.save_outputs()
        
        logging.info("=" * 60)
        logging.info("PIPELINE COMPLETE")
        logging.info(f"Cleaned data saved to: {paths[0]}")
        logging.info("=" * 60)
        
        return self.df

# ===== USAGE EXAMPLE =====
if __name__ == "__main__":
    cleaner = WaterHealthDataCleaner(
        input_path='data_raw.csv',
        output_dir='cleaned_data'
    )
    
    df_clean = cleaner.run_full_pipeline()
    
    print("\nCleaning Summary:")
    report, log = cleaner.generate_report()
    print(f"Original records: {report['original_records']}")
    print(f"Final records: {report['final_records']}")
    print(f"Cleaning steps executed: {report['cleaning_steps']}")
```
----

Created: 03/25/2026 (C. Lizárraga) <br>
Updated: 04/01/2026 (C. Lizárraga)

