from pydantic import BaseModel
from typing import List, Optional
import os
import re
import ast
import pandas as pd
import json
import networkx as nx
from openai import AzureOpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from pydantic import ValidationError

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

# Load decision trees from the saved file
with open('merged_decision_tree.json', 'r') as input_file:
    combined_decision_data = json.load(input_file)

# Load vignettes data from the saved file
vignettes_data = pd.read_csv('vignettes_data.csv')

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

'''
# Function to traverse the decision tree with criteria evaluation
def traverse_decision_tree(tree_json):
    current_node = tree_json["nodes"][0]  # Start at the first node
    
    while True:
        print(f"Checking: {current_node['name']}")
        
        # If the node has criteria, check them one by one
        if current_node["criteria"] and current_node["min_criteria"]:
            yes_count = 0
            for condition in current_node["criteria"]:
                question = rephrase_question(f"Does the patient have {condition}?")
                response = input(f"{question} (Yes/No): ").strip().lower()
                if response == "yes":
                    yes_count += 1
                
                # If minimum criteria are met, go to yes_action
                if yes_count >= current_node["min_criteria"]:
                    next_node_name = current_node["yes_action"]
                    break
            else:
                next_node_name = current_node["no_node"]
        else:
            question = rephrase_question(f"Does the patient have {current_node['name']}?")
            response = input(f"{question} (Yes/No): ").strip().lower()
            next_node_name = current_node["yes_action"] if response == "yes" else current_node["no_node"]
        
        if next_node_name == "End of Decision Tree" or next_node_name.startswith("Refer to"):
            print(f"Diagnosis complete: {next_node_name}")
            break
        
        # Find the next node in the tree
        next_node = next((node for node in tree_json["nodes"] if node["name"] == next_node_name), None)
        
        if not next_node:
            print(f"Error: Next node '{next_node_name}' not found in decision tree.")
            break
        
        current_node = next_node


traverse_decision_tree(combined_decision_data)
'''

# Function to traverse the decision tree with GPT and save steps
def traverse_decision_tree_with_gpt(tree_json, patient_text):
    """Traverse the decision tree using GPT-4o responses instead of manual input, storing steps."""
    current_node = tree_json["nodes"][0]  # Start at the first node
    traversal_steps = []

    while True:
        step_log = f"Checking: {current_node['name']}"
        traversal_steps.append(step_log)

        # If the node has criteria, check them one by one
        if current_node["criteria"] and current_node["min_criteria"]:
            yes_count = 0
            for condition in current_node["criteria"]:
                question = rephrase_question(f"Does the patient have {condition}?")
                response = ask_gpt_for_decision(patient_text, question)
                step_log = f"{question} {response.capitalize()}"
                traversal_steps.append(step_log)

                if response == "yes":
                    yes_count += 1
                
                if yes_count >= current_node["min_criteria"]:
                    next_node_name = current_node["yes_action"]
                    break
            else:
                next_node_name = current_node["no_node"]
        else:
            question = rephrase_question(f"Does the patient have {current_node['name']}?")
            response = ask_gpt_for_decision(patient_text, question)
            step_log = f"{question} {response.capitalize()}"
            traversal_steps.append(step_log)
            next_node_name = current_node["yes_action"] if response == "yes" else current_node["no_node"]

        if next_node_name == "End of Decision Tree" or next_node_name.startswith("Refer to"):
            step_log = f"Diagnosis complete: {next_node_name}"
            traversal_steps.append(step_log)
            return next_node_name, traversal_steps
        
        next_node = next((node for node in tree_json["nodes"] if node["name"] == next_node_name), None)
        if not next_node:
            return next_node_name, traversal_steps

        current_node = next_node
'''
# Run the traversal for first 5 patient cases
vignettes_data["diagnosis"], vignettes_data["traversal_steps"] = zip(*vignettes_data["text"].iloc[:5].apply(
    lambda patient_text: traverse_decision_tree_with_gpt(combined_decision_data, patient_text)
))

# Save results
vignettes_data.to_csv("decision_tree_results.csv", index=False)
'''
# Run the traversal for first 5 patient cases
results = vignettes_data["text"].apply(
    lambda patient_text: traverse_decision_tree_with_gpt(combined_decision_data, patient_text)
)

# Extract diagnoses and traversal steps
diagnoses, traversal_steps = zip(*results)

# Convert traversal steps (lists) into JSON strings for storage
vignettes_data["diagnosis"] = diagnoses
vignettes_data["traversal_steps"] = [json.dumps(steps) for steps in traversal_steps]

# Save results
vignettes_data.to_csv("decision_tree_results_rephrased.csv", index=False)