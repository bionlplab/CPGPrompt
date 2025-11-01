import json
import pandas as pd
import os

def json_to_csv(json_file, csv_file=None):
    """
    Convert JSON vignettes file to CSV format.
    
    Args:
        json_file (str): Path to the JSON file
        csv_file (str): Path for output CSV file (optional)
    """
    
    if csv_file is None:
        base_name = os.path.splitext(json_file)[0]
        csv_file = f"{base_name}.csv"
    
    # Load JSON data
    print(f"Loading data from {json_file}...")
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    list_columns = ['positive_features', 'negative_features', 'criteria']
    for col in list_columns:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: str(x) if x is not None else '')
    
    # Save to CSV
    df.to_csv(csv_file, index=False)
            
    return df

if __name__ == "__main__":
    
    df = json_to_csv('vignettes_data_lbp.json')