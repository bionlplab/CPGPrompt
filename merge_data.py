import os
import json
import pandas as pd

# Mapping of JSON filenames to categories
category_mapping = {
    "vignettes_single_pos_criteria.json": "single positive",
    "vignettes_single_pos_feature.json": "single positive",
    "vignettes_neg_criteria.json": "no action",
    "vignettes_neg_neg_feature.json": "no action",
    "vignettes_neg_pos_criteria.json": "negative positive",
    "vignettes_neg_pos_feature.json": "negative positive",
    "vignettes_pos_pos_criteria.json": "multi positive",
    "vignettes_pos_pos_feature.json": "multi positive"
}

vignette_dir = "vignettes_part"

# List of all JSON filenames
json_files = category_mapping.keys()

# Load data from all JSON files and merge into a single list
all_data = []
for file in json_files:
    file_path = os.path.join(vignette_dir, file)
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
df.to_csv("vignettes_data.csv", index=False)

print("CSV file saved successfully!")
