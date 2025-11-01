import os
import json
import pandas as pd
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

def load_decision_tree(tree_file):
    """Load the decision tree."""
    with open(tree_file, 'r') as file:
        return json.load(file)
        
def load_vignettes_data(vignettes_file):
    """Load vignettes data from JSON or CSV file."""
    if vignettes_file.endswith('.json'):
        with open(vignettes_file, 'r') as file:
            vignettes_data = json.load(file)
        return pd.DataFrame(vignettes_data)
    elif vignettes_file.endswith('.csv'):
        return pd.read_csv(vignettes_file)
    
def rephrase_question(question):
    """Rephrase a question using the LLM to make it more clear and medically appropriate."""
    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are an assistant specialized in improving and rephrasing medical questions to make them grammatically correct, clear, and appropriate for clinical assessment."},
            {"role": "user", "content": f"Please rephrase the following question to make it clear and appropriate for assessing a lower back pain patient: '{question}'"}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content.strip()

def generate_decision(patient_text, question):
    """Query GPT-4o to determine Yes/No response based on the patient case text."""
    
    rephrased_question = rephrase_question(question)
    
    prompt = f"""
    You are a medical AI assistant evaluating clinical vignettes for lower back pain patients.
    Below is a patient's case description:

    {patient_text}

    Based on this case, please answer the following question strictly as 'Yes' or 'No':

    {rephrased_question}

    Important guidelines:
    - Answer only 'Yes' or 'No'
    - Base your answer strictly on the information provided in the case
    - If the information is not clearly stated, answer 'No'
    - Consider the clinical context of lower back pain assessment
    """

    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a medical AI assistant specialized in lower back pain evaluation. Always respond with only 'Yes' or 'No' based on the clinical information provided."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    
    gpt_response = response.choices[0].message.content.strip().lower()
    
    if "yes" in gpt_response:
        return "yes"
    elif "no" in gpt_response:
        return "no"
    else:
        print(f"Unexpected response format: {gpt_response}. Defaulting to 'no'")
        return "no"

def traverse_tree(tree_json, patient_text):
    """Traverse the decision tree."""
    
    if not tree_json or "nodes" not in tree_json or len(tree_json["nodes"]) == 0:
        return "Error: No decision tree nodes found", ["Error: No decision tree nodes found"]
    
    current_node = tree_json["nodes"][0]  # Start at the first node
    traversal_steps = []
    max_steps = 50
    step_count = 0

    while step_count < max_steps:
        step_count += 1
        step_log = f"Step {step_count}: Checking '{current_node['name']}'"
        traversal_steps.append(step_log)

        if current_node.get("criteria") and current_node.get("min_criteria"):
            yes_count = 0
            criteria_results = []
            
            for condition in current_node["criteria"]:
                question = f"Does the patient's management include {condition}?"
                response = generate_decision(patient_text, question)
                criteria_results.append(f"  - {condition}: {response.capitalize()}")
                
                if response == "yes":
                    yes_count += 1
                
                if yes_count >= current_node["min_criteria"]:
                    next_node_name = current_node["yes_action"]
                    break
            else:
                next_node_name = current_node["no_node"]
            
            criteria_log = f"  Criteria evaluation ({yes_count}/{current_node['min_criteria']} required):"
            traversal_steps.append(criteria_log)
            traversal_steps.extend(criteria_results)
            
        else:
            question = f"Does the patient have {current_node['name']}?"
            response = generate_decision(patient_text, question)
            step_log = f"  Question: {rephrase_question(question)}"
            traversal_steps.append(step_log)
            step_log = f"  Answer: {response.capitalize()}"
            traversal_steps.append(step_log)
            
            next_node_name = current_node["yes_action"] if response == "yes" else current_node["no_node"]

        if next_node_name == "End of Decision Tree" or next_node_name.startswith("Refer") or next_node_name.startswith("Implement") or next_node_name.startswith("Apply"):
            step_log = f"Final decision: {next_node_name}"
            traversal_steps.append(step_log)
            return next_node_name, traversal_steps
        
        next_node = next((node for node in tree_json["nodes"] if node["name"] == next_node_name), None)
        
        if not next_node:
            error_msg = f"Error: Next node '{next_node_name}' not found in decision tree"
            traversal_steps.append(error_msg)
            return next_node_name, traversal_steps

        current_node = next_node

    warning_msg = f"Warning: Maximum steps ({max_steps}) exceeded."
    traversal_steps.append(warning_msg)
    return "Max steps exceeded", traversal_steps

def process_vignettes(tree_file, vignettes_file, output_file):
    """Process vignettes and save results."""

    print("Loading decision tree...")
    combined_decision_data = load_decision_tree(tree_file)
    if not combined_decision_data:
        return
    
    print("Loading vignettes data...")
    vignettes_data = load_vignettes_data(vignettes_file)
    if vignettes_data is None:
        return

    print(f"Processing {len(vignettes_data)} vignettes...")
    
    results = []
    for idx, row in vignettes_data.iterrows():
        patient_text = row['text']
        print(f"Processing vignette {idx + 1}/{len(vignettes_data)}...")
        diagnosis, traversal_steps = traverse_tree(combined_decision_data, patient_text)
        results.append((diagnosis, traversal_steps))

    diagnoses, traversal_steps_list = zip(*results)
    
    vignettes_data["diagnosis"] = diagnoses
    vignettes_data["traversal_steps"] = [json.dumps(steps) for steps in traversal_steps_list]
    
    # Save results
    vignettes_data.to_csv(output_file, index=False)
    print(f"\nResults saved to '{output_file}'")
    
    # Print summary
    print("\nDiagnosis Summary:")
    diagnosis_counts = vignettes_data["diagnosis"].value_counts()
    for diagnosis, count in diagnosis_counts.items():
        print(f"  {diagnosis}: {count}")

def main():
    print("Starting Lower Back Pain Decision Tree Traversal...")

    tree_file = "decision_tree_lower_back_pain.json"
    vignettes_file = "vignettes_data_lbp.json"
    output_file = "lower_back_pain_results_short.csv"
        
    process_vignettes(tree_file, vignettes_file, output_file)

if __name__ == "__main__":
    main()