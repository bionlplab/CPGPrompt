import pandas as pd
from docx import Document
from docx.shared import Pt
import os
import re

def clean_vignette_text(text):
    """
    Clean the vignette text
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    
    # Remove "Generated Clinical Note:" or similar headers
    text = re.sub(r'Generated Clinical Note:', '', text, flags=re.IGNORECASE)
    
    # Remove asterisks and quotes from beginning and end
    text = text.strip()
    text = text.strip('*"\'')
    text = text.strip()
    
    # Remove markdown formatting
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    
    # Clean up extra whitespace
    text = ' '.join(text.split())
    
    return text

def csv_to_word(csv_file, word_file=None):
    """
    Convert CSV to Word document.
    """
    
    if word_file is None:
        base_name = os.path.splitext(os.path.basename(csv_file))[0]
        word_file = f"{base_name}_individual_pages.docx"
    
    # Load CSV
    print(f"Loading {csv_file}...")
    df = pd.read_csv(csv_file)
        
    print(f"Loaded {len(df)} rows from CSV")
    
    doc = Document()
    
    vignettes_processed = 0
    for idx, row in df.iterrows():
        vignette_para = doc.add_paragraph()
        vignette_run = vignette_para.add_run(f"Vignette {idx + 1}:")
        vignette_run.font.name = 'Calibri'
        vignette_run.font.size = Pt(11)
        
        # Add cleaned clinical text
        if 'text' in row and pd.notna(row['text']):
            cleaned_text = clean_vignette_text(row['text'])
            if cleaned_text:
                text_para = doc.add_paragraph()
                text_run = text_para.add_run(cleaned_text)
                text_run.font.name = 'Calibri'
                text_run.font.size = Pt(11)
        
        # Add empty line before Action
        doc.add_paragraph()
        
        # Add Action label
        action_label_para = doc.add_paragraph()
        action_label_run = action_label_para.add_run("Action:")
        action_label_run.font.name = 'Calibri'
        action_label_run.font.size = Pt(11)
        
        # Add action text
        if 'action' in row and pd.notna(row['action']):
            action_para = doc.add_paragraph()
            action_run = action_para.add_run(str(row['action']))
            action_run.font.name = 'Calibri'
            action_run.font.size = Pt(11)
        
        # Add page break
        if idx < len(df) - 1:
            doc.add_page_break()
            
        vignettes_processed += 1
            
    word_file = os.path.abspath(word_file)    
    doc.save(word_file)

    return word_file

if __name__ == "__main__":
        
    files_to_convert = [
        'vignettes_data_lbp.csv',
        '../vignettes_data.csv',
        '../prostate_cancer/vignettes_data_pc.csv'
    ]
    
    for file in files_to_convert:
        csv_to_word(file)