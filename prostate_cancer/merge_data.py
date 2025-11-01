import os
import json
import pandas as pd

# Mapping of JSON filenames to categories
category_mapping = {
    "vignettes_single_positive.json": "single positive",
    "vignettes_negation.json": "no action",
    "vignettes_neg_pos.json": "negative positive"
}


# List of all JSON filenames
json_files = category_mapping.keys()

# Load data from all JSON files and merge into a single list
all_data = []
for file in json_files:
    file_path = file
    try:
        with open(file_path, "r") as f:
            data = json.load(f)
            # Add category column to each record
            for record in data:
                record["category"] = category_mapping[file]
            all_data.extend(data)  # Assuming each file contains a list of cases
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

# Convert to DataFrame
df = pd.DataFrame(all_data)

# Save to CSV
df.to_csv("vignettes_data_pc.csv", index=False)

print("CSV file saved successfully!")