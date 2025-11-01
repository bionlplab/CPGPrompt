import json
from pydantic import BaseModel
from typing import List, Optional
import os
import re
import ast
import pandas as pd
import networkx as nx
import random
import itertools
from openai import AzureOpenAI

endpoint = ""
model_name = "gpt-4o"
DEPLOYMENT_NAME = "gpt-4o"

subscription_key = ""
api_version = "2024-12-01-preview"

client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)


# Load your decision tree JSON
with open("decision_trees_output_pc2.json", "r") as f:
    data = json.load(f)

single_positive_dict = {}

# Normalize keys for safety
subtrees = {k.lower(): v["nodes"] for k, v in data.items() if k != "symptoms"}

# Loop through symptoms
for symptom_node in data["symptoms"]["nodes"]:
    symptom = symptom_node["name"]
    action_key = symptom_node["yes_action"].lower().strip()

    if action_key in subtrees:
        for condition_node in subtrees[action_key]:
            condition = condition_node["name"]
            condition_action = condition_node["yes_action"]

            # If this condition leads to another subtree (like "nomograms")
            next_action_key = condition_action.lower().strip()
            if next_action_key in subtrees:
                for final_node in subtrees[next_action_key]:
                    final_condition = final_node["name"]
                    final_action = final_node["yes_action"]

                    # Add triple key
                    single_positive_dict[(symptom, condition, final_condition)] = final_action
            else:
                # Add regular (symptom, condition) pair
                single_positive_dict[(symptom, condition)] = condition_action

# Print a few samples
#for k, v in list(single_positive_dict.items())[-5:]:
#    print(f"{k} → {v}")

# Generate neg-pos feature list
neg_pos_list = []
neg_symptom_pool = [node["name"] for node in data["symptoms"]["nodes"]]
for i, neg_symptom in enumerate(neg_symptom_pool):
    for j in range(i + 1, len(neg_symptom_pool)):
        pos_symptom = neg_symptom_pool[j]

        # Match all positive entries that start with this symptom
        for pos_key, action in single_positive_dict.items():
            if pos_key[0] == pos_symptom:
                neg_pos_list.append({
                    "neg_pos": [neg_symptom, pos_key],  # negated symptom + positive full key
                    "action": action
                })


# Generate vignettes for single positive features
def single_feature_vignette(feature_tuple: tuple) -> str:
    features_str = ", ".join(feature_tuple)
    feature_description = "\n".join(f"- {f}" for f in feature_tuple)
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a prostate cancer decision support dataset.
    Create a realistic **short medical note** that includes **all** of the following clinical features:

    {feature_description}

    #### **Instructions:**
    1. Write a **concise patient case** that clearly includes **each of the above features**.
    2. Mimic the **style of a clinical report** written by a healthcare provider.
    3. Use **realistic medical terminology** to describe age, presentation, examination, and relevant findings.
    4. The case **must explicitly state that the patient has {features_str}**.
    5. The note must be **medically accurate** and **not include treatment plans**.
    6. Keep it short, focused, and realistic.

    ---

    #### **Example for:**
    ('Suspicious low back pain such as that associated with reproducible percussion tenderness', 'Prostate is hard or irregular on DRE')

    **Generated Clinical Note:**  
    *"A 74-year-old male presents with persistent low back pain that is aggravated by percussion over the lumbar spine. The patient denies recent trauma or infection. Digital rectal examination reveals a firm, irregular prostate suggestive of malignancy. No other systemic symptoms are noted."*

    ---

    #### **Now generate a clinical vignette (less than 100 words) for the following features:**
    {feature_description}
        """


    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    # Parse the response
    response = completion.choices[0].message.content.strip()

    return response

vignette_data = []

def generate_single_positive_vignettes():
    for feature, action in single_positive_dict.items():
        feature_name = feature
        action = action
        # Generate vignette text
        vignette_text = single_feature_vignette(feature_name)
        # Create a vignette entry
        vignette_entry = {
            "positive_features": feature_name,  # List of positively diagnosed features
            "negative_features": None,  
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)

def neg_pos_feature_vignette(neg_symptom: str, pos_key: tuple) -> str:
    pos_features_str = ", ".join(pos_key)
    pos_feature_description = "\n".join(f"- {f}" for f in pos_key)

    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a prostate cancer decision support dataset.

    Create a realistic **short clinical note** that reflects the following:
    - The patient **does NOT have**: {neg_symptom}
    - The patient **does have**:
    {pos_feature_description}

    #### **Instructions:**
    1. Start with a brief clinical context (e.g., patient age, reason for visit).
    2. Clearly state that the patient **does NOT** present with "{neg_symptom}".
    3. Then, describe a realistic progression that includes **all positive features** listed above.
    4. Use **realistic medical terminology** to describe age, presentation, examination, and relevant findings.
    5. The case **must explicitly state that the patient has {pos_features_str}**.
    6. Mimic the **style of a clinical report** written by a healthcare provider.
    7. The note must be **medically accurate** and **not include treatment plans**.
    8. Keep it short, focused, and realistic.

    ---

    #### **Example:**
    Negative: "Suspicious low back pain such as that associated with reproducible percussion tenderness"  
    Positive: ("Severe bone pain", "Prostate is hard or irregular on DRE")

    **Generated Clinical Note:**  
    *"A 76-year-old man was evaluated for generalized discomfort and weight loss. He explicitly denied experiencing any lower back pain or spinal tenderness. However, he did report severe pelvic bone pain that worsened over several weeks. Digital rectal examination revealed a firm, irregular prostate suggestive of malignancy."*

    ---

    #### **Now generate a clinical vignette (less than 100 words) for:**
    Negative: "{neg_symptom}"  
    Positive:
    {pos_feature_description}
    """

    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    return completion.choices[0].message.content.strip()

def generate_neg_pos_vignettes():
    for pair in neg_pos_list:
        node1, node2 = pair["neg_pos"]
        action = pair["action"]

        vignette_text = neg_pos_feature_vignette(node1, node2)

        vignette_entry = {
            "positive_features": [node2],  # the (symptom, condition) or (symptom, condition, final_condition)
            "negative_features": [node1],  # the negated symptom
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)

    return vignette_data

def negation_only_vignette(symptom: str) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a prostate cancer decision support dataset.

    Create a realistic **short clinical note** where the patient:
    - **Does present** with the following symptom: "{symptom}"
    - **Has NOT undergone** any digital rectal exam (DRE) or PSA testing

    #### **Instructions:**
    1. Start with a brief clinical context (e.g., patient age, reason for visit).
    2. Write a concise clinical vignette describing a typical patient who presents with the symptom "{symptom}".
    3. Make it **explicitly clear** that no PSA test or DRE was performed.
    4. Mimic the **style of a clinical report** written by a healthcare provider.
    5. The note must be **medically accurate** and **not include treatment plans**.
    6. Keep it short, focused, and realistic.

    ---

    #### **Example for:**
    Symptom: "Weight loss, especially in the elderly"

    **Generated Clinical Note:**  
    *"An 82-year-old man presents with unintentional weight loss of approximately 8 kg over the past 3 months. He denies changes in appetite or physical activity. The patient has not undergone a digital rectal examination or PSA testing at this time."*

    ---

    #### **Now generate a clinical vignette (less than 100 words) for the symptom:**
    "{symptom}"
    """

    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    return completion.choices[0].message.content.strip()

def generate_negation_only_vignettes():
    for symptom in neg_symptom_pool:
        text = negation_only_vignette(symptom)
        vignette_entry = {
            "positive_features": None,
            "negative_features": [symptom],
            "action": "End of Decision Tree",
            "text": text
        }
        vignette_data.append(vignette_entry)

    return vignette_data


generate_single_positive_vignettes()
with open('vignettes_single_positive.json', 'w') as output_file:
    json.dump(vignette_data, output_file, indent=4)

generate_neg_pos_vignettes()
with open('vignettes_neg_pos.json', 'w') as output_file:
    json.dump(vignette_data, output_file, indent=4)

generate_negation_only_vignettes()
with open('vignettes_negation.json', 'w') as output_file:
    json.dump(vignette_data, output_file, indent=4)
