import json

# Step 1: Load JSON as-is
with open("decision_trees_output_symbol.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Step 2: Strip whitespace from all dictionary keys
def strip_keys(obj):
    if isinstance(obj, dict):
        return {k.strip(): strip_keys(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [strip_keys(i) for i in obj]
    else:
        return obj

cleaned_data = strip_keys(data)

# Step 3: Save clean UTF-8 JSON (with readable ≥ µ etc.)
with open("decision_trees_output_symbol_cleaned.json", "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, indent=2, ensure_ascii=False)

print("✅ Saved cleaned JSON with readable UTF-8 characters.")