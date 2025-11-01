import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

from collections import Counter

# Load the dataset
df = pd.read_csv("lower_back_pain_results_medium.csv")

print("=== DATASET OVERVIEW ===")
print(f"Total cases: {len(df)}")
print(f"Columns: {list(df.columns)}")

# Category distribution
print("\nCategory Distribution:")
print(df['category'].value_counts())

# Show unique actions vs diagnoses
print(f"\nUnique Actions ({len(df['action'].unique())}):")
for i, action in enumerate(sorted(df['action'].unique()), 1):
    print(f"  {i}: {action}")

print(f"\nUnique Diagnoses ({len(df['diagnosis'].unique())}):")
for i, diagnosis in enumerate(sorted(df['diagnosis'].unique()), 1):
    print(f"  {i}: {diagnosis}")

# Analyze action-diagnosis pairs
print("\n=== ACTION-DIAGNOSIS PAIRS ===")
pair_counts = Counter(zip(df['action'], df['diagnosis']))
print("Most common pairs:")
for (action, diagnosis), count in pair_counts.most_common(15):
    print(f"  {action} -> {diagnosis}: {count}")

# Fix labels
def normalize_label(label):
    """Normalize labels to fix the End vs End of Decision Tree issue"""
    if label == "End":
        return "End of Decision Tree"
    if label == "No specific action required":
        return "End of Decision Tree"
    return label

# Apply correction
df['action'] = df['action'].apply(normalize_label)
df['diagnosis'] = df['diagnosis'].apply(normalize_label)

print("\n=== PERFORMANCE METRICS ===")

# Performance
correct = (df['action'] == df['diagnosis']).sum()
accuracy = correct / len(df)
print(f"Accuracy: {accuracy:.3f} ({correct}/{len(df)})")

# Performance by category
print("\n=== ACCURACY BY CATEGORY ===")
for category in df['category'].unique():
    cat_data = df[df['category'] == category]
    cat_correct = (cat_data['action'] == cat_data['diagnosis']).sum()
    cat_accuracy = cat_correct / len(cat_data)
    print(f"{category}: {cat_accuracy:.3f} ({cat_correct}/{len(cat_data)})")

# Calculate detailed metrics using labels
print("\n=== METRICS ===")

# Get all unique labels for encoding
all_labels = list(set(df['action'].unique()) | set(df['diagnosis'].unique()))
label_encoder = LabelEncoder().fit(all_labels)

y_true = label_encoder.transform(df['action'])
y_pred = label_encoder.transform(df['diagnosis'])

# Calculate metrics
accuracy = accuracy_score(y_true, y_pred)
precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
    y_true, y_pred, average='macro', zero_division=0
)
precision_micro, recall_micro, f1_micro, _ = precision_recall_fscore_support(
    y_true, y_pred, average='micro', zero_division=0
)

print(f"Accuracy: {accuracy:.3f}")
print(f"Macro Precision: {precision_macro:.3f}")
print(f"Macro Recall: {recall_macro:.3f}")
print(f"Macro F1-Score: {f1_macro:.3f}")
print(f"Micro Precision: {precision_micro:.3f}")
print(f"Micro Recall: {recall_micro:.3f}")
print(f"Micro F1-Score: {f1_micro:.3f}")

# Binary classification
def to_binary(label):
    return 0 if label == "End of Decision Tree" else 1

df['action_binary'] = df['action'].apply(to_binary)
df['diagnosis_binary'] = df['diagnosis'].apply(to_binary)

binary_accuracy = accuracy_score(df['action_binary'], df['diagnosis_binary'])
binary_precision, binary_recall, binary_f1, _ = precision_recall_fscore_support(
    df['action_binary'], df['diagnosis_binary'], average='binary', zero_division=0
)

print(f"\n=== BINARY CLASSIFICATION METRICS ===")
print(f"Binary Accuracy: {binary_accuracy:.3f}")
print(f"Binary Precision: {binary_precision:.3f}")
print(f"Binary Recall: {binary_recall:.3f}")
print(f"Binary F1-Score: {binary_f1:.3f}")

# Confusion Matrix
print("\n=== CONFUSION MATRIX ===")
cm = confusion_matrix(y_true, y_pred)
labels = label_encoder.classes_

# Create confusion matrix plot
plt.figure(figsize=(12, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=labels, yticklabels=labels)
plt.title('Confusion Matrix: True Actions vs Predicted Diagnoses')
plt.xlabel('Predicted Diagnosis')
plt.ylabel('True Action')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

# Classification report
print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_true, y_pred, target_names=labels, zero_division=0))

# Examples
print("\n=== ERROR ANALYSIS ===")
errors = df[df['action'] != df['diagnosis']]
print(f"Total errors: {len(errors)}")

if len(errors) > 0:
    print("\nError breakdown by category:")
    error_by_cat = errors['category'].value_counts()
    for cat, count in error_by_cat.items():
        print(f"  {cat}: {count}")
    
    print("\nMost common errors:")
    error_patterns = Counter(zip(errors['action'], errors['diagnosis']))
    for (action, diagnosis), count in error_patterns.most_common(5):
        print(f"  Expected: {action}")
        print(f"  Got: {diagnosis}")
        print(f"  Count: {count}\n")

print("\n=== SUMMARY ===")
print(f"System Accuracy {accuracy:.3f}")
print(f"Binary Classification Accuracy {binary_accuracy:.3f}")