from openai import AzureOpenAI
import os
import json

os.environ["AZURE_OPENAI_KEY"] = ""
os.environ["AZURE_OPENAI_ENDPOINT"] = ""

API_BASE = os.getenv("AZURE_OPENAI_ENDPOINT")
API_KEY = os.getenv("AZURE_OPENAI_KEY")
DEPLOYMENT_NAME = 'gpt-4o'
API_VERSION = '2025-01-01-preview'

client = AzureOpenAI(
    api_key=API_KEY,
    api_version=API_VERSION,
    azure_endpoint=API_BASE
)

# Red flags
red_flags = [
    "Features of Cauda Equina Syndrome including sudden onset or loss of bladder/bowel control, saddle anaesthesia",
    "Severe worsening pain, especially at night or when lying down", 
    "Significant trauma",
    "Weight loss, history of cancer, fever",
    "Use of steroids or intravenous drugs",
    "Patient with first episode over 50 years old",
    "Widespread neurological signs"
]

# Timeline and management features
timeline_management_features = [
    "Pain onset within 12 weeks - first episode",
    "Pain onset within 12 weeks - not improving after 1-6 weeks", 
    "Pain onset more than 12 weeks - mild to moderate",
    "Pain onset more than 12 weeks - moderate to severe"
]

feature_action = {
    # Red flags
    "Features of Cauda Equina Syndrome including sudden onset or loss of bladder/bowel control, saddle anaesthesia": "Refer for immediate evaluation and treatment - emergency room, relevant specialist",
    "Severe worsening pain, especially at night or when lying down": "Urgent referral within 24-48 hours",
    "Significant trauma": "Urgent referral within 24-48 hours",
    "Weight loss, history of cancer, fever": "Urgent referral within 24-48 hours", 
    "Use of steroids or intravenous drugs": "Urgent referral within 24-48 hours",
    "Patient with first episode over 50 years old": "Soon referral within weeks",
    "Widespread neurological signs": "Soon referral within weeks",
    
    # Timeline and management
    "Pain onset within 12 weeks - first episode": "Standard acute care management",
    "Pain onset within 12 weeks - not improving after 1-6 weeks": "Consider referral to specialist",
    "Pain onset more than 12 weeks - mild to moderate": "Chronic pain management approach", 
    "Pain onset more than 12 weeks - moderate to severe": "Enhanced chronic pain management"
}

def single_feature_vignette(feature: str) -> str:
    """Generate a vignette for a single lower back pain feature."""
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a lower back pain diagnosis dataset. 
    Your task is to create a realistic **short medical note** that strictly describes a patient case related to the feature **{feature}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** that clearly corresponds to **{feature}** and does NOT include symptoms unrelated to this feature.
    2. The note should mimic the **style of a clinical report** written by a primary care physician.
    3. Use **realistic medical terminology** to describe symptoms, history, and clinical presentation.
    4. The case **must explicitly mention the presence of {feature}**.
    5. **Do NOT include features or symptoms that might lead to confusion with other back pain conditions.**
    6. **Do NOT include details about patient management, treatment recommendations, or referrals.**
    7. Keep the note **medically accurate, concise, and focused** on the defining characteristics of **{feature}**.
    8. **Do NOT include extraneous symptoms that are unrelated.**

    #### **Example for Cauda Equina Syndrome**
    A 45-year-old male presented to the emergency department with severe lower back pain that began 2 days ago after lifting heavy boxes. He reports new onset urinary retention and difficulty with bowel control. On examination, he demonstrates saddle anaesthesia with decreased sensation in the perianal area and bilateral lower extremity weakness. Straight leg raise test is positive bilaterally. The clinical presentation is consistent with features of Cauda Equina Syndrome including sudden onset of bladder/bowel control issues and saddle anaesthesia.

    #### **Now generate a clinical vignette (maximum 75 words) for the feature: {feature}**
    """

    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    return completion.choices[0].message.content.strip()

def neg_pos_feature_vignette(node1: str, node2: str) -> str:
    """Generate a vignette where patient doesn't have node1 but has node2."""
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a lower back pain diagnosis dataset. 
    Your task is to create a realistic **short medical note** that describes a patient case where the patient **does not** have **{node1}** but **does** have **{node2}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** where the absence of **{node1}** is explicitly mentioned (e.g., "The patient denies {node1}").
    2. The case should clearly describe symptoms, history, and clinical presentation corresponding to **{node2}**.
    3. The note should mimic the **style of a clinical report** written by a primary care physician.
    4. Use **realistic medical terminology** to describe symptoms and clinical findings.
    5. The case **must explicitly confirm the presence of {node2}**.
    6. **Do NOT include details about patient management or treatment recommendations.**
    7. Keep the note **medically accurate, concise, and focused** on the clinical presentation.
    9. **Do NOT include extraneous symptoms that are unrelated.**

    #### **Now generate a clinical vignette (maximum 75 words) where the patient does not have {node1} but does have {node2}**
    """

    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    return completion.choices[0].message.content.strip()

def pos_pos_feature_vignette(node1: str, node2: str) -> str:
    """Generate a vignette where patient has both node1 and node2."""
    prompt_content = f"""
    You are a medical expert generating synthetic clinical vignettes for a lower back pain diagnosis dataset. 
    Your task is to create a realistic **short medical note** that describes a patient case where the patient **has both** **{node1}** and **{node2}**. 

    #### **Instructions:**
    1. Generate a **concise patient case** that explicitly describes the presence of **both {node1} and {node2}**.
    2. The case should clearly outline symptoms, history, and clinical presentation corresponding to both conditions.
    3. The note should mimic the **style of a clinical report** written by a primary care physician.
    4. Use **realistic medical terminology** to describe symptoms and clinical findings.
    5. The case **must explicitly state that the patient has both conditions**.
    6. Ensure that the symptoms described are compatible with both conditions without contradicting medical plausibility.
    7. **Do NOT include details about patient management or treatment recommendations.**
    8. Keep the note **medically accurate, concise, and focused** on the clinical presentation.
    9. **Do NOT include extraneous symptoms that are unrelated.**

    #### **Now generate a clinical vignette (maximum 75 words) where the patient has both {node1} and {node2}.**
    """

    completion = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": "You are a highly knowledgeable medical expert trained in clinical reasoning and documentation. Your task is to generate synthetic **medical vignettes** that accurately reflect real-world clinical cases."},
            {"role": "user", "content": prompt_content}
        ]
    )

    return completion.choices[0].message.content.strip()

def generate_vignettes(n=100):
    
    vignettes_per_category = n // 3
    vignette_data = []
    
    print(f"Generating {n} vignettes with {vignettes_per_category} per category...")
    
    all_features = red_flags + timeline_management_features
    
    print(f"\n1. Generating {vignettes_per_category} single positive vignettes...")
    single_positive_count = 0
    
    while single_positive_count < vignettes_per_category:
        feature = all_features[single_positive_count % len(all_features)]
        
        try:
            vignette_text = single_feature_vignette(feature)
            vignette_entry = {
                "positive_features": [feature],
                "n_positive_features": 1,
                "negative_features": None,
                "n_negative_features": 0,
                "criteria": None,
                "action": feature_action[feature],
                "text": vignette_text,
                "category": "single positive"
            }
            vignette_data.append(vignette_entry)
            single_positive_count += 1
            print(f"  Generated single positive {single_positive_count}/{vignettes_per_category}: {feature[:50]}...")
        except Exception as e:
            print(f"  Error: {e}")
            single_positive_count += 1
    
    print(f"\n2. Generating {vignettes_per_category} negative positive vignettes...")
    neg_pos_count = 0
    
    while neg_pos_count < vignettes_per_category:
        try:
            i = neg_pos_count % len(all_features)
            node1 = all_features[i]
            node2 = all_features[(i + 1) % len(all_features)]
            
            vignette_text = neg_pos_feature_vignette(node1, node2)
            vignette_entry = {
                "positive_features": [node2],
                "n_positive_features": 1,
                "negative_features": [node1],
                "n_negative_features": 1,
                "criteria": None,
                "action": feature_action[node2],
                "text": vignette_text,
                "category": "negative positive"
            }
            vignette_data.append(vignette_entry)
            neg_pos_count += 1
            print(f"  Generated negative positive {neg_pos_count}/{vignettes_per_category}: -{node1[:30]}... +{node2[:30]}...")
        except Exception as e:
            print(f"  Error: {e}")
            neg_pos_count += 1
    
    print(f"\n3. Generating {vignettes_per_category} multi positive vignettes...")
    multi_pos_count = 0
    
    while multi_pos_count < vignettes_per_category:
        try:
            i = multi_pos_count * 2
            node1 = all_features[i % len(all_features)]
            node2 = all_features[(i + 1) % len(all_features)]
            vignette_text = pos_pos_feature_vignette(node1, node2)
            
            action1 = feature_action[node1]
            action2 = feature_action[node2]
            
            if "emergency" in action1.lower():
                chosen_action = action1
            elif "emergency" in action2.lower():
                chosen_action = action2
            elif "urgent" in action1.lower():
                chosen_action = action1
            elif "urgent" in action2.lower():
                chosen_action = action2
            else:
                chosen_action = action1
            
            vignette_entry = {
                "positive_features": [node1, node2],
                "n_positive_features": 2,
                "negative_features": None,
                "n_negative_features": 0,
                "criteria": None,
                "action": chosen_action,
                "text": vignette_text,
                "category": "multi positive"
            }
            
            vignette_data.append(vignette_entry)
            multi_pos_count += 1
            print(f"  Generated multi positive {multi_pos_count}/{vignettes_per_category}")
        except Exception as e:
            print(f"  Error: {e}")
            multi_pos_count += 1
    
    print(f"\n Generated {len(vignette_data)} total vignettes")
    print(f"   Single positive: {len([v for v in vignette_data if v['category'] == 'single positive'])}")
    print(f"   Negative positive: {len([v for v in vignette_data if v['category'] == 'negative positive'])}")
    print(f"   Multi positive: {len([v for v in vignette_data if v['category'] == 'multi positive'])}")
    
    return vignette_data

if __name__ == "__main__":
    print("Starting Lower Back Pain Vignette Generation...")
    
    vignettes = generate_vignettes(n=100)
    
    with open('vignettes_data_lbp.json', 'w') as f:
        json.dump(vignettes, f, indent=4)
    
    print(f"\nGenerated {len(vignettes)} vignettes and saved to 'vignettes_data_lbp.json'")
    
    categories = {}
    actions = {}
    for v in vignettes:
        cat = v['category']
        action = v['action']
        categories[cat] = categories.get(cat, 0) + 1
        actions[action] = actions.get(action, 0) + 1
    
    print("\nFinal Vignette Distribution:")
    print("=" * 40)
    for cat, count in categories.items():
        percentage = (count / len(vignettes)) * 100
        print(f"  {cat}: {count} ({percentage:.1f}%)")