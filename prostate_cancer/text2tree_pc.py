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

# Define the JSON schema
class Node(BaseModel):
    name: str
    yes_action: Optional[str]
    no_node: Optional[str]

class DecisionTree(BaseModel):
    nodes: List[Node]


endpoint = ""
model_name = "gpt-4o"
deployment = "gpt-4o"

subscription_key = ""
api_version = "2024-12-01-preview"

client = AzureOpenAI(
    api_version=api_version,
    azure_endpoint=endpoint,
    api_key=subscription_key,
)

# Read prompts from a text file
def read_prompts_from_file(file_path: str) -> dict:
    prompts = {}
    current_prompt_name = None
    current_prompt_content = []

    with open(file_path, 'r') as file:
        for line in file:
            if line.startswith("###"):
                if current_prompt_name:
                    prompts[current_prompt_name] = "\n".join(current_prompt_content).strip()
                    current_prompt_content = []
                current_prompt_name = line.strip("### ").lower()
            else:
                current_prompt_content.append(line.strip())

        if current_prompt_name:
            prompts[current_prompt_name] = "\n".join(current_prompt_content).strip()

    return prompts
'''
# Function to generate a decision tree from a prompt
def generate_decision_tree(prompt: str) -> dict:
    prompt_content = (f'I have a medical guideline for headache emergencies. Please help me create a decision tree based on the following text. Each node should check for a specific feature (e.g., thunderclap headache, fever, etc.). '
                      f'If the feature is present, specify the action to take. If the feature is absent, move to the next node. Here is the text:\n\n'
                      f'{prompt}\n\n'
                      'Please format the decision tree as a JSON object with the following schema:\n'
                      '- nodes: A list of nodes, where each node has:\n'
                      '- name: The name of the node (e.g., "Thunderclap Headache?").\n'
                      '- yes_action: The action to take if the condition is met (e.g., "Refer and Investigate").\n'
                      '- no_node: The next node to check if the condition is not met (e.g., "Fever and Meningismus?").')

    completion = client.beta.chat.completions.parse(
        model= deployment,
        messages=[
            {"role": "system", "content": "You are an expert at structured data extraction. You will be given unstructured text and should convert it into the given JSON schema."},
            {"role": "user", "content": prompt_content}
        ],
        response_format={"type": "json_object"}
    )

    # Parse the response
    response_json = completion.choices[0].message.content

    # Validate and parse the JSON response using Pydantic
    decision_tree = DecisionTree.model_validate_json(response_json)
    return decision_tree.model_dump()
'''
# Function to generate a decision tree from a prompt
def generate_decision_tree(prompt: str) -> dict:
    prompt_content = (
        f"You are an expert at structured data extraction. Please convert the following medical diagnostic text into a structured JSON format representing a decision tree.\n\n"
        f"{prompt}\n\n"
        "The JSON format should follow this schema:\n"
        "- nodes: A list of nodes, where each node has:\n"
        "  - name: The name of the node (e.g., 'Suspicious low back pain such as that associated with reproducible percussion tenderness', 'Prostate is hard or irregular on DRE', 'Prostate is hard or irregular on DRE and the age-based PSA level is elevated but <10 µg/L').\n"
        "  - yes_action: The action to take if the condition is met (e.g., 'Actions for patients with unexplained symptoms of metastatic prostate cancer', 'Actions for patients with LUTS', 'Actions for patients with incidental elevated PSA results', 'Nomograms').\n"
        "  - no_node: The next node's name to check if the condition is not met.\n"
        "Every node must contain BOTH 'yes_action' and 'no_node'. If 'no_node' is missing, set it explicitly to 'End of Decision Tree'.\n"
        "Please rewrite any special symbols (e.g., ≥, ≤, µg/L) using plain English equivalents (e.g., 'greater than or equal to', 'less than or equal to', 'micrograms per liter') for better readability and compatibility."
    )

    completion = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": "You are an expert at structured data extraction. You will be given unstructured text and should convert it into the given JSON schema."},
            {"role": "user", "content": prompt_content}
        ],
        response_format={"type": "json_object"},
    )

    # Parse the response
    response_json = completion.choices[0].message.content

    # Validate and parse the JSON response using Pydantic
    decision_tree = DecisionTree.model_validate_json(response_json)
    return decision_tree.model_dump()

# Main execution
prompts = read_prompts_from_file("text_prostrate_cancer_guideline.txt")
decision_trees = {}
for name, prompt in prompts.items():
    decision_trees[name] = generate_decision_tree(prompt)

# Save decision trees to a file
with open('decision_trees_output_pc2.json', 'w') as output_file:
    json.dump(decision_trees, output_file, indent=2)

print("Decision trees generated and saved successfully.")


