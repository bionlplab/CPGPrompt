import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, top_k_accuracy_score
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("decision_tree_results5.csv")

# Encode labels into numerical values
label_encoder = LabelEncoder()
df['action_encoded'] = label_encoder.fit_transform(df['action'])
df['diagnosis_encoded'] = label_encoder.transform(df['diagnosis'])

# Extract true labels and predictions
y_true = df['action_encoded']
y_pred = df['diagnosis_encoded']

accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average='macro', zero_division=1
)

# Confusion Matrix
conf_matrix = confusion_matrix(y_true, y_pred)

# Display results
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (Macro): {precision:.4f}")
print(f"Recall (Macro): {recall:.4f}")
print(f"F1-score (Macro): {f1:.4f}")



# Plot Confusion Matrix
plt.figure(figsize=(12, 8))
sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.xticks(rotation=90)
plt.show()
