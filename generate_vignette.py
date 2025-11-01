from pydantic import BaseModel
from typing import List, Optional
import os
import re
import ast
import pandas as pd
import json
import networkx as nx
import random
import itertools
from openai import AzureOpenAI
os.environ["AZURE_OPENAI_KEY"] = ""
os.environ["AZURE_OPENAI_ENDPOINT"] = ""

API_BASE = os.getenv("AZURE_OPENAI_ENDPOINT")
API_KEY = os.getenv("AZURE_OPENAI_KEY")
DEPLOYMENT_NAME = 'gpt-4o-2'
API_VERSION = '2024-08-01-preview'

client = AzureOpenAI(
    api_key=API_KEY,
    api_version=API_VERSION,
    base_url=API_BASE
)

with open("merged_decision_tree.json", "r") as file:
    data = json.load(file)
# Extract feature names
# Simple feature list
feature_action = {node["name"]: node["yes_action"] for node in data["nodes"][0:18]}
feature_action[data['nodes'][22]['name']] = data['nodes'][22]['yes_action']

# Criteria feature list
criteria_action = {node["name"]: {"criteria": node["criteria"], "min_criteria": node["min_criteria"], "action": node["yes_action"]} for node in data["nodes"][18:22]}
for feature, details in criteria_action.items():
    if details["criteria"] and details["min_criteria"]:
        details["combinations"] = [
            list(comb) for comb in itertools.chain.from_iterable(
                itertools.combinations(details["criteria"], r) 
                for r in range(details["min_criteria"], len(details["criteria"]) + 1)
            )
        ]
    else:
        details["combinations"] = []

# Generate neg-pos feature list (20 pairs)
ordered_feature_names = list(feature_action.keys())
neg_pos_list = []
while len(neg_pos_list) < 20:
    node1, node2 = random.sample(ordered_feature_names, 2)
    if ordered_feature_names.index(node1) < ordered_feature_names.index(node2):  # Ensure order
        neg_pos_list.append({
            "neg_pos": [node1, node2],
            "action1": feature_action[node1],
            "action2": feature_action[node2]
        })
# Generate neg-pos criteria list (10 pairs)
ordered_criteria_names = list(criteria_action.keys())
neg_pos_criteria_list = []
while len(neg_pos_criteria_list) < 10:
    node1 = random.choice(ordered_feature_names[:19])
    node2 = random.choice(ordered_criteria_names)
    if criteria_action[node2]["combinations"]:  # Ensure node2 has combinations
        combination_choice = random.choice(criteria_action[node2]["combinations"])
        neg_pos_criteria_list.append({
            "neg_pos": [node1, node2],
            "combination": combination_choice,
            "action1": feature_action[node1],
            "action2": criteria_action[node2]["action"]
        })

# Generate neg criteria list (not enough criteria to make a diagnosis)
neg_criteria_action = {
    node["name"]: {
        "criteria": node["criteria"],
        "min_criteria": node["min_criteria"],
        "action": node["yes_action"]
    } 
    for node in data["nodes"][18:22]
}
for feature, details in neg_criteria_action.items():
    if details["criteria"] and details["min_criteria"] > 1:  # Ensure min_criteria > 1 to avoid empty ranges
        all_combinations = [
            list(comb) for comb in itertools.chain.from_iterable(
                itertools.combinations(details["criteria"], r) 
                for r in range(1, min(details["min_criteria"], len(details["criteria"])))  # Avoid exceeding available criteria
            )
        ]
        details["combinations"] = random.sample(all_combinations, min(3, len(all_combinations)))  # Select up to 3 random combinations
    else:
        details["combinations"] = []


def single_feature_vignette(feature: str) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** that strictly describes a patient case related to the feature **{feature}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** that clearly corresponds to **{feature}** and does NOT include symptoms unrelated to this feature.
    2. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    3. Use **realistic medical terminology** to describe symptoms, history, and clinical presentation.
    4. The case **must explicitly state that the patient was diagnosed** with **{feature}**.
    5. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    6. **Do NOT include details about patient management, admission, or treatment recommendations.**
    7. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{feature}**.

    ---

    #### **Example for Thunderclap Headache**
 
    **Generated Clinical Note:**  
    *"A 49-year-old male arrived at the emergency department with a sudden and severe onset headache described as the 'worst headache of his life.' The headache reached maximum intensity within seconds. The patient reported being in his usual state of health until the headache began explosively while watching television. He also noted a brief episode of nausea but denied any preceding aura or visual changes. Neurological examination revealed no focal deficits. A non-contrast CT scan of the brain showed no acute hemorrhage. Due to the abrupt nature and intensity of the headache, a lumbar puncture was performed, revealing xanthochromia. The clinical findings and diagnostic studies led to the diagnosis of a Thunderclap headache, likely secondary to a subarachnoid hemorrhage."*

    ---

    #### **Now generate a clinical vignette for the feature: {feature}**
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


def single_criteria_vignette(feature: str, selected_criteria: list) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** for a patient that meets the following criteria for **{feature}**.

    #### **Selected Criteria:**
    - {selected_criteria}

    #### **Instructions:**
    1. Generate a **concise patient case** that **explicitly mentions** the selected criteria.
    2. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    3. Use **realistic medical terminology** to describe symptoms, history, and clinical presentation.
    4. The case **must explicitly state that the patient was diagnosed** with **{feature}** after meeting the necessary criteria.
    5. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    6. **Do NOT include details about patient management, admission, or treatment recommendations.**
    7. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{feature}**.

    ---

    #### **Example for Diagnose Migraine Without Aura**

    **Generated Clinical Note:**  
    *"A 34-year-old female presented with complaints of recurrent moderate to severe headaches occurring several times per month. She reported that her headaches were frequently accompanied by nausea and increased sensitivity to light. The pain was described as pulsating and worsened by routine physical activity. She denied any visual aura before the headaches. Based on the clinical presentation and fulfillment of diagnostic criteria, she was diagnosed with Migraine Without Aura."*

    ---

    #### **Now generate a clinical vignette for the feature: {feature}**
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

def neg_pos_feature_vignette(node1: str, node2: str) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** that describes a patient case where the patient **does not** have **{node1}** but **does** have **{node2}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** where the absence of **{node1}** is explicitly mentioned (e.g., "The patient denies symptoms consistent with {node1}").
    2. The case should clearly describe symptoms, history, and clinical presentation corresponding to **{node2}**.
    3. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    4. Use **realistic medical terminology** to describe symptoms and clinical findings.
    5. The case **must explicitly state that the patient was diagnosed** with **{node2}**.
    6. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    7. **Do NOT include details about patient management, admission, or treatment recommendations.**
    8. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{node2}**.

    ---

    #### **Example**
 
    **Generated Clinical Note:**  
    *"A 52-year-old female presents to the clinic with complaints of severe eye pain, headache, and blurred vision. She reports that symptoms developed acutely over the past several hours and were associated with nausea. The patient denies experiencing a sudden, thunderclap onset headache and has no history of similar episodes. On examination, her right pupil is mid-dilated and non-reactive to light, with marked conjunctival injection. Intraocular pressure is elevated. Given the constellation of symptoms and exam findings, she was diagnosed with Acute Angle-Closure Glaucoma."*

    ---

    #### **Now generate a clinical vignette where the patient does not have {node1} but does have {node2}**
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

def neg_pos_criteria_vignette(node1: str, node2: str, selected_criteria: list) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** for a patient who **does not** have **{node1}** but **does** have **{node2}**, meeting the necessary diagnostic criteria.

    #### **Selected Criteria for {node2}:**
    - {", ".join(selected_criteria)}

    #### **Instructions:**
    1. The case must **explicitly state that the patient does not have {node1}** (e.g., "The patient denies symptoms consistent with {node1}").
    2. The case must **explicitly confirm a diagnosis of {node2}** after meeting the necessary criteria.
    3. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    4. Use **realistic medical terminology** to describe symptoms, history, and clinical presentation.
    5. Ensure that the selected criteria are **clearly described in the note**.
    6. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    7. **Do NOT include details about patient management, admission, or treatment recommendations.**
    8. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{node2}**.

    ---

    #### **Example for Diagnosing Migraine Without Aura (while ruling out Thunderclap Headache)**

    **Generated Clinical Note:**  
    *"A 34-year-old female presented with complaints of recurrent moderate to severe headaches occurring several times per month. She reported that her headaches were frequently accompanied by nausea and increased sensitivity to light. The pain was described as pulsating and worsened by routine physical activity. She denied any visual aura before the headaches. The patient explicitly denied experiencing a sudden, explosive onset headache consistent with a Thunderclap Headache. Based on the clinical presentation and fulfillment of diagnostic criteria, she was diagnosed with Migraine Without Aura."*

    ---

    #### **Now generate a clinical vignette where the patient does not have {node1} but does have {node2}, meeting the specified criteria.**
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

def pos_pos_feature_vignette(node1: str, node2: str) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** that describes a patient case where the patient **has both** **{node1}** and **{node2}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** that explicitly describes the presence of **both {node1} and {node2}**.
    2. The case should clearly outline symptoms, history, and clinical presentation corresponding to both conditions.
    3. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    4. Use **realistic medical terminology** to describe symptoms and clinical findings.
    5. The case **must explicitly state that the patient was diagnosed** with **both {node1} and {node2}**.
    6. Ensure that the symptoms described are compatible with both conditions without contradicting medical plausibility.
    7. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    8. **Do NOT include details about patient management, admission, or treatment recommendations.**
    9. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{node1} and {node2}**.

    ---

    #### **Example**
 
    **Generated Clinical Note:**  
    *"A 52-year-old female presents to the clinic with complaints of severe eye pain, headache, and blurred vision. She reports that symptoms developed acutely over the past several hours and were associated with nausea. The patient also describes a sudden, explosive-onset headache that reached maximum intensity within seconds, occurring while she was watching television earlier in the day. She denies any prior similar episodes. On examination, her right pupil is mid-dilated and non-reactive to light, with marked conjunctival injection. Intraocular pressure is elevated. A neurological assessment revealed no focal deficits. Due to the abrupt onset and intensity of the headache, a lumbar puncture was performed, revealing xanthochromia. Given the constellation of symptoms and exam findings, she was diagnosed with both Acute Angle-Closure Glaucoma and Thunderclap Headache, likely secondary to a subarachnoid hemorrhage."*

    ---

    #### **Now generate a clinical vignette where the patient has both {node1} and {node2}.**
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

def pos_pos_criteria_vignette(node1: str, node2: str, selected_criteria: list) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a realistic **short medical note** for a patient who **has both** **{node1}** and **{node2}**, meeting the necessary diagnostic criteria for **{node2}**.

    #### **Selected Criteria for {node2}:**
    - {", ".join(selected_criteria)}

    #### **Instructions:**
    1. The case must **explicitly state that the patient has both {node1} and {node2}**.
    2. The case must **clearly describe symptoms, history, and clinical presentation** corresponding to **both conditions**.
    3. The note should mimic the **style of a clinical report** written by a prescribing clinician.
    4. Use **realistic medical terminology** to describe symptoms and clinical findings.
    5. The case **must explicitly confirm a diagnosis of {node2}**, ensuring that the patient meets the necessary criteria.
    6. Ensure that the selected criteria for **{node2}** are **clearly described in the note**.
    7. **Do NOT include features or symptoms that might lead to confusion with other headache-related conditions.**
    8. **Do NOT include details about patient management, admission, or treatment recommendations.**
    9. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **both {node1} and {node2}**.

    ---

    #### **Example**
 
    **Generated Clinical Note:**  
    *"A 48-year-old male presented to the emergency department with a severe, explosive-onset headache described as the worst in his life, reaching maximum intensity within seconds. He also reported recurrent episodic headaches characterized by unilateral pulsating pain, nausea, and photophobia over the past year. The patient noted that his current headache differed in quality from previous episodes. On examination, no focal neurological deficits were found. Due to the abrupt onset and intensity of the headache, a lumbar puncture was performed, revealing xanthochromia, confirming the presence of a Thunderclap Headache. Additionally, his history of recurrent episodic headaches with associated symptoms met the criteria for Migraine Without Aura."*

    ---

    #### **Now generate a clinical vignette where the patient has both {node1} and {node2}, meeting the specified criteria.**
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

def neg_neg_feature_vignette(node1: str, node2: str) -> str:
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a **short medical note** that describes a patient who **explicitly denies both {node1} and {node2}**, ensuring that no other headache-related condition is mentioned or diagnosed.

    #### **Instructions:**
    1. The patient should **explicitly deny experiencing symptoms associated with both {node1} and {node2}**.
    2. The case should **mimic a clinical report** written by a clinician conducting a neurological evaluation.
    3. Use **realistic medical terminology** to describe the evaluation process.
    4. The patient **should NOT be diagnosed** with any headache-related disorder.
    5. **Do NOT include a positive diagnosis of any headache-related condition, aside from the explicitly negated features ({node1} and {node2}).**
    6. Keep the note **concise, medically accurate, and focused on ruling out these specific headache-related conditions**.

    ---

    #### **Negative Mentions**
    - The patient explicitly denies symptoms associated with {node1}.
    - The patient explicitly denies symptoms associated with {node2}.

    ---

    #### **Example:**
 
    **Generated Clinical Note:**  
    *"A 42-year-old male presented to the clinic for a general wellness check-up. He reported no significant health concerns and denied experiencing any recent headaches or neurological symptoms. The patient explicitly denied symptoms consistent with both Migraine with Aura and Thunderclap Headache, stating that he has never experienced sudden, severe headaches, visual disturbances, nausea, or photophobia. Physical examination revealed normal cranial nerve function, no focal neurological deficits, and stable vital signs. Given the absence of headache-related symptoms, no further evaluation was deemed necessary."*

    ---

    #### **Now generate a clinical vignette where the patient explicitly denies both {node1} and {node2}, ensuring that no other headache-related condition is diagnosed.**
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

def neg_criteria_vignette(feature: str, selected_criteria: list, all_criteria: list) -> str:
    denied_criteria = [c for c in all_criteria if c not in selected_criteria]  # Exclude selected criteria
    positive_mentions = "\n".join([f"- The patient reports {criterion}." for criterion in selected_criteria])
    negative_mentions = "\n".join([f"- The patient explicitly denies {criterion}." for criterion in denied_criteria])

    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a headache diagnosis dataset. 
    Your task is to create a **short medical note** that describes a patient who has some criteria for **{feature}** but does not meet the minimum required criteria for diagnosis.

    #### **Instructions:**
    1. The case should **explicitly mention the selected criteria** that the patient meets.
    2. The case should **explicitly deny the remaining criteria** that are part of the full diagnostic list but are NOT present in the selected criteria.
    3. The note should mimic the **style of a clinical report** written by a clinician evaluating the patient's symptoms.
    4. The case **must explicitly state that the patient does not meet the necessary criteria** for a diagnosis of **{feature}**.
    5. **Do NOT include any positive diagnosis for {feature} or any other headache-related conditions.**
    6. Keep the note **concise, medically accurate, and focused on evaluating the criteria**.

    ---

    #### **Positive Criteria Present**
    {positive_mentions}

    #### **Negative Criteria (Not Present)**
    {negative_mentions}

    ---

    #### **Example:**
 
    **Generated Clinical Note:**  
    *"A 45-year-old male presents with complaints of moderate, throbbing headaches occurring sporadically over the past few months. He reports that the headaches are sometimes accompanied by mild photophobia. However, he explicitly denies experiencing nausea, phonophobia, or visual aura. Neurological examination is unremarkable. Although some symptoms are suggestive of Migraine Without Aura, the patient does not meet the full diagnostic criteria due to the absence of key features. No definitive diagnosis of Migraine Without Aura is made at this time."*

    ---

    #### **Now generate a clinical vignette where the patient has some but not enough criteria for {feature}, ensuring that the condition cannot be diagnosed.**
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

def generate_single_feature_vignettes():
    for feature, action in feature_action.items():
        feature_name = feature
        action = action

        # Generate vignette text
        vignette_text = single_feature_vignette(feature_name)

        # Create a vignette entry
        vignette_entry = {
            "positive_features": [feature_name],  # List of positively diagnosed features
            "n_positive_features": 1,  # Always one positive feature per vignette
            "negative_features": None,  
            "n_negative_features": 0,
            "criteria": None,  
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)

def generate_single_criteria_vignettes():
    for feature, details in criteria_action.items():
        for criteria_list in details["combinations"]:
            vignette_text = single_criteria_vignette(feature, criteria_list)
            vignette_entry = {
                "positive_features": [feature],
                "n_positive_features": 1,
                "negative_features": None,
                "n_negative_features": 0,
                "criteria": criteria_list,
                "action": details["action"],
                "text": vignette_text,
            }
            vignette_data.append(vignette_entry)

def generate_neg_pos_vignettes():
    for pair in neg_pos_list:
        node1, node2 = pair["neg_pos"]
        action = pair["action2"]
        vignette_text = neg_pos_feature_vignette(node1, node2)
        vignette_entry = {
            "positive_features": [node2],  # Node 2 is the positive feature
            "n_positive_features": 1,
            "negative_features": [node1],  # Node 1 is the negative feature
            "n_negative_features": 1,
            "criteria": None,  
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)
    return vignette_data

def generate_neg_pos_criteria_vignettes():
    for pair in neg_pos_criteria_list:
        node1, node2 = pair["neg_pos"]
        combination = pair["combination"]
        action = pair["action2"]
        vignette_text = neg_pos_criteria_vignette(node1, node2, combination)

        vignette_entry = {
            "positive_features": [node2],  # Node 2 is the positive feature
            "n_positive_features": 1,
            "negative_features": [node1],  # Node 1 is the negative feature
            "n_negative_features": 1,
            "criteria": combination,  # Selected criteria for node2
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)
    return vignette_data

def generate_pos_pos_vignettes():
    for pair in neg_pos_list:
        node1, node2 = pair["neg_pos"]
        action = pair["action1"]
        vignette_text = pos_pos_feature_vignette(node1, node2)
        vignette_entry = {
            "positive_features": [node1, node2],  # Node 2 is the positive feature
            "n_positive_features": 2,
            "negative_features": None,  # Node 1 is the negative feature
            "n_negative_features": 0,
            "criteria": None,  
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)
    return vignette_data

def generate_pos_pos_criteria_vignettes():
    for pair in neg_pos_criteria_list:
        node1, node2 = pair["neg_pos"]
        combination = pair["combination"]
        action = pair["action1"]
        vignette_text = pos_pos_criteria_vignette(node1, node2, combination)

        vignette_entry = {
            "positive_features": [node1, node2],  # Node 2 is the positive feature
            "n_positive_features": 2,
            "negative_features": None,  # Node 1 is the negative feature
            "n_negative_features": 0,
            "criteria": combination,  # Selected criteria for node2
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)
    return vignette_data

def generate_neg_neg_vignettes():
    for pair in neg_pos_list:
        node1, node2 = pair["neg_pos"]
        action = "End of Decision Tree"
        vignette_text = neg_neg_feature_vignette(node1, node2)
        vignette_entry = {
            "positive_features": None,  
            "n_positive_features": 0,
            "negative_features": [node1, node2],  
            "n_negative_features": 2,
            "criteria": None,  
            "action": action,
            "text": vignette_text,
        }

        vignette_data.append(vignette_entry)
    return vignette_data

def generate_neg_criteria_vignettes():
    for feature, details in neg_criteria_action.items():
        for criteria_list in details["combinations"]:
            vignette_text = neg_criteria_vignette(feature, criteria_list, details["criteria"])
            vignette_entry = {
                "positive_features": None,  # No diagnosis is made
                "n_positive_features": 0,
                "negative_features": [feature],  # Feature is not diagnosed due to insufficient criteria
                "n_negative_features": 1,
                "criteria": criteria_list,  # The insufficient set of criteria
                "action": "End of Decision Tree",
                "text": vignette_text,
            }
            vignette_data.append(vignette_entry)
    return vignette_data

''' 
with open('vignettes.json', 'w') as output_file:
    json.dump(vignette_data, output_file, indent=4)
'''

#generate_single_feature_vignettes()
#generate_single_criteria_vignettes()
#generate_neg_pos_vignettes()
#generate_neg_pos_criteria_vignettes()
#generate_pos_pos_vignettes()
#generate_pos_pos_criteria_vignettes()
#generate_neg_neg_vignettes()
generate_neg_criteria_vignettes()
with open('vignettes_neg_criteria.json', 'w') as output_file:
    json.dump(vignette_data, output_file, indent=4)
