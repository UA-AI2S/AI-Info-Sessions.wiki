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

**AI-Assisted EDA Workflow:**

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



