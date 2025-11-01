import os
import json
import base64
from openai import AzureOpenAI
import fitz
from io import BytesIO
from PIL import Image

def pdf_to_image(pdf_path, zoom=2):
    pdf_document = fitz.open(pdf_path)
    base64_images = []
    
    for page_num in range(pdf_document.page_count):
        page = pdf_document[page_num]
        
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        
        # Convert to image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        
        # Convert to base64 format
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=95)
        img_base64 = base64.b64encode(buffered.getvalue()).decode('utf-8')
        base64_images.append(img_base64)
    
    pdf_document.close()
    return base64_images

def load_template(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def convert_pdf_to_decision_tree(pdf_path, json_example_path, azure_endpoint, api_key, deployment_name, zoom=2):
    # Convert PDF to images
    base64_images = pdf_to_image(pdf_path, zoom=zoom)
    
    # Load JSON example
    json_example = load_template(json_example_path)
    
    client = AzureOpenAI(
        azure_endpoint=azure_endpoint,
        api_key=api_key,
        api_version="2024-02-15-preview"
    )
    
    # Prompt
    content = [
        {
            "type": "text",
            "text": f"""I'm sharing a clinical guideline document with you. Please convert it into a tree-based decision format matching the JSON structure I'll provide.

            Here is the JSON format I want you to follow:

            {json.dumps(json_example, indent=2)}

            Please analyze the guideline document and convert it into the same tree-based JSON format. Follow these requirements:
            1. Use the exact same structure as the example (nodes, edges, decision points, actions, etc.)
            2. Capture all clinical decision points from the guideline
            3. Include all relevant conditions, actions, and pathways
            4. Maintain the logical flow of the decision tree
            5. Return ONLY valid JSON in your response, no additional text

            Here is the guideline document to convert:"""
        }
    ]
    
    for idx, img_base64 in enumerate(base64_images):
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{img_base64}"
            }
        })
    
    response = client.chat.completions.create(
        model=deployment_name,
        messages=[
            {
                "role": "system",
                "content": "You are an expert at analyzing clinical guidelines and converting them into structured decision tree formats. You output valid JSON only."
            },
            {
                "role": "user",
                "content": content
            }
        ],
        max_tokens=16000,
        temperature=0.3,
        response_format={"type": "json_object"}
    )
    
    return response.choices[0].message.content

if __name__ == "__main__":

    PDF_PATH = "Lower back pain.pdf"
    JSON_EXAMPLE_PATH = "../merged_decision_tree.json"

    os.environ["AZURE_OPENAI_KEY"] = ""
    os.environ["AZURE_OPENAI_ENDPOINT"] = ""

    API_BASE = os.getenv("AZURE_OPENAI_ENDPOINT")
    API_KEY = os.getenv("AZURE_OPENAI_KEY")
    DEPLOYMENT_NAME = 'gpt-4o'
    
    # Convert PDF to decision tree JSON
    result_json = convert_pdf_to_decision_tree(
        pdf_path=PDF_PATH,
        json_example_path=JSON_EXAMPLE_PATH,
        azure_endpoint=API_BASE,
        api_key=API_KEY,
        deployment_name=DEPLOYMENT_NAME,
    )
    
    decision_tree = json.loads(result_json)
    
    # Save to file
    output_path = "lower_back_pain_decision_tree.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(decision_tree, f, indent=2, ensure_ascii=False)
    
    print(json.dumps(decision_tree, indent=2))
