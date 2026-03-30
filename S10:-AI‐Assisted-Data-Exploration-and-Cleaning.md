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

