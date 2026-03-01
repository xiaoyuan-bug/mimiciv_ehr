import pandas as pd
import torch
from transformers import BertTokenizer, BertModel
import os
import sys
import numpy as np
from sklearn.decomposition import PCA
import ast

# File paths
input_file = '/ibex/project/c2205/xiaoyuan/mimiciv/notes/lab_prescrb_demo_adms_org_final_with_ner_pca.csv'
output_dir = '/ibex/project/c2205/xiaoyuan/mimiciv/notes'
output_file = os.path.join(output_dir, 'lab_prescrb_demo_adms_org_final_with_ner_pca_noteemb128.csv')

# Load ClinicalBERT model and tokenizer
print("Loading Bio_ClinicalBERT model...")
model_name = "emilyalsentzer/Bio_ClinicalBERT"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertModel.from_pretrained(model_name)
print("✓ Bio_ClinicalBERT loaded successfully")

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
print(f"Using device: {device}")

def convert_ner_to_text(ner_str):
    """Convert NER list string to text"""
    try:
        if pd.isna(ner_str) or ner_str == '[]' or ner_str == '':
            return ""
        entities = ast.literal_eval(ner_str)
        return " ".join([str(entity) for entity in entities if str(entity).strip()])
    except (ValueError, SyntaxError):
        return ""

def combine_ner_columns(row):
    """Combine three NER columns into one text"""
    ner_columns = ['output_terms_nlp_sci_lg', 'output_terms_nlp_bc5cdr', 'output_terms_nlp_bionlp13cg']
    
    combined_text = []
    for col in ner_columns:
        if col in row.index:
            text = convert_ner_to_text(row[col])
            if text:
                combined_text.append(text)
    
    return " ".join(combined_text) if combined_text else ""

def get_note_embedding(text):
    """Convert text to ClinicalBERT embedding"""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return None
    
    text = str(text).strip()
    
    inputs = tokenizer(text, padding=True, max_length=512, truncation=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    embedding = outputs.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
    return embedding

# Process CSV in chunks
chunk_size = 500
print(f"Processing with chunk size: {chunk_size}")

# First pass: collect all embeddings to fit PCA for 128D
print("\nFirst pass: Collecting embeddings for PCA...")
all_embeddings = []

for i, chunk in enumerate(pd.read_csv(input_file, chunksize=chunk_size)):
    print(f"Processing chunk {i + 1} for embedding collection...")
    
    for idx, row in chunk.iterrows():
        combined_ner_text = combine_ner_columns(row)
        embedding = get_note_embedding(combined_ner_text)
        if embedding is not None:
            all_embeddings.append(embedding)
    
    print(f"Chunk {i + 1} processed. Valid embeddings so far: {len(all_embeddings)}")
    sys.stdout.flush()

# Fit PCA to 128 dimensions
if len(all_embeddings) > 0:
    print(f"\nFitting PCA on {len(all_embeddings)} valid embeddings...")
    embeddings_array = np.array(all_embeddings)
    
    pca_components = 128  # First reduce to 128D
    pca = PCA(n_components=pca_components)
    pca.fit(embeddings_array)
    
    # Calculate mean embedding for NaN replacement
    mean_embedding = np.mean(embeddings_array, axis=0)
    mean_embedding_pca = pca.transform(mean_embedding.reshape(1, -1)).flatten()
    
    print(f"PCA fitted. Reduced from 768 to {pca_components} dimensions")
    print(f"Explained variance ratio: {pca.explained_variance_ratio_.sum():.3f}")

# Second pass: Transform and save 128D embeddings
print("\nSecond pass: Transforming to 128D and saving...")

for i, chunk in enumerate(pd.read_csv(input_file, chunksize=chunk_size)):
    print(f"Processing chunk {i + 1} for final output...")
    
    chunk_embeddings_128d = []
    
    for idx, row in chunk.iterrows():
        combined_ner_text = combine_ner_columns(row)
        embedding = get_note_embedding(combined_ner_text)
        
        if embedding is not None:
            embedding_128d = pca.transform(embedding.reshape(1, -1)).flatten()
        else:
            embedding_128d = mean_embedding_pca
        
        # Convert to string format for storage (like your reference code)
        embedding_str = np.array2string(embedding_128d, separator=' ', max_line_width=np.inf)[1:-1]
        chunk_embeddings_128d.append(embedding_str)
    
    # Add embedding column
    chunk['note_embedding'] = chunk_embeddings_128d
    
    # Save chunk
    if i == 0:
        chunk.to_csv(output_file, index=False, mode='w')
    else:
        chunk.to_csv(output_file, index=False, mode='a', header=False)
    
    print(f"Saved chunk {i + 1}")
    sys.stdout.flush()

print(f"\n✅ 128D embedding generation complete!")
print(f"Results saved to: {output_file}")
print(f"Added column: note_embedding (128D as string)")