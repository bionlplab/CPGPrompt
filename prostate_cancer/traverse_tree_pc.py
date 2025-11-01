from pydantic import BaseModel
from typing import List, Optional
import os
import re
import ast
import pandas as pd
import json
import networkx as nx
from openai import AzureOpenAI
from pydantic import ValidationError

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


# Load vignettes data from the saved file
vignettes_data = pd.read_csv('vignettes_data_pc.csv')

# Function to rephrase a question using the LLM
def rephrase_question(question: str) -> str:
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are an assistant specialized in improving and rephrasing questions to make them grammatically correct and easy to understand."},
            {"role": "user", "content": f"Please rephrase the following question: '{question}'"}
        ],
    )
    return response.choices[0].message.content.strip()

# Function to ask GPT-4o for a decision
def ask_gpt_for_decision(patient_text, question):
    """Query GPT-4o to determine Yes/No response based on the patient case text after rephrasing the question."""
    
    # Rephrase the question first using the LLM
    rephrased_question = rephrase_question(question)
    
    prompt = f"""
    You are a medical AI assistant evaluating clinical vignettes.
    Below is a patient's case description:

    {patient_text}

    Based on this case, please answer the following question strictly as 'Yes' or 'No':

    {rephrased_question}
    """
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a medical AI assistant evaluating clinical vignettes."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2  # Reduce randomness for consistent decisions
    )
    gpt_response = response.choices[0].message.content.strip().lower()
    
    return "yes" if "yes" in gpt_response else "no"


def traverse_tree_with_gpt(data, patient_text, current_section="symptoms"):
    traversal_log = []
    nodes = data[current_section]["nodes"]
    node_map = {node["name"]: node for node in nodes}
    current_node = nodes[0]  # start with the first node

    while True:
        question = f"Does the patient have: {current_node['name']}?"
        rephrased = rephrase_question(question)
        response = ask_gpt_for_decision(patient_text, rephrased)
        traversal_log.append(f"{rephrased} → {response.capitalize()}")

        if response == "yes":
            yes_action = current_node["yes_action"]
            if yes_action.lower().strip() in data:
                # Go into another subtree
                traversal_log.append(f"Entering subtree: {yes_action}")
                return traverse_tree_with_gpt(data, patient_text, yes_action.lower().strip())
            else:
                # Final recommendation
                traversal_log.append(f"Final Recommendation: {yes_action}")
                return yes_action, traversal_log
        elif response == "no":
            next_node_name = current_node["no_node"]
            if next_node_name == "End of Decision Tree":
                traversal_log.append("End of Decision Tree reached.")
                return next_node_name, traversal_log
            elif next_node_name in node_map:
                current_node = node_map[next_node_name]
            else:
                traversal_log.append(f"Error: Could not find node '{next_node_name}' in section '{current_section}'.")
                return next_node_name, traversal_log
        else:
            traversal_log.append("Invalid GPT response, expected 'yes' or 'no'.")
            return "Invalid response", traversal_log


# Load tree
with open("decision_trees_output_pc2.json", "r", encoding="utf-8") as f:
    decision_tree_data = json.load(f)

# Run traversal for each vignette
results = vignettes_data["text"].apply(
    lambda text: traverse_tree_with_gpt(decision_tree_data, text)
)

# Extract results
diagnoses, logs = zip(*results)

# Save to DataFrame
vignettes_data["diagnosis"] = diagnoses
vignettes_data["traversal_steps"] = [json.dumps(step_log, indent=2) for step_log in logs]

# Export
vignettes_data.to_csv("vignettes_with_diagnosis_pc.csv", index=False)
