**Example Conversation with Claude:**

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

