import pandas as pd
from collections import Counter
import os
import ast
import sys
import numpy as np
from sklearn.decomposition import IncrementalPCA
from joblib import dump

# Define file and directory paths
input_file = './notes/lab_prescrb_demo_adms_org_final_with_ner.csv'  
output_dir = './notes'
tool_dir = './tool'

# Create directories if they don't exist
os.makedirs(output_dir, exist_ok=True)
os.makedirs(tool_dir, exist_ok=True)

def convert_and_preprocess(ner_str):
    """Safely convert and preprocess the NER field"""
    try:
        if pd.isna(ner_str) or ner_str == '[]' or ner_str == '':
            return []
        entities = ast.literal_eval(ner_str)
        return list(set(entity.strip().rstrip(',') for entity in entities if entity.strip()))
    except (ValueError, SyntaxError):
        return []

print("Starting NER PCA Embedding Process...")

# Initialize counters for entities from all NER columns
ner_columns = ['output_terms_nlp_sci_lg', 'output_terms_nlp_bc5cdr', 
               'output_terms_nlp_bionlp13cg', 'all_ner']

overall_entity_counts = Counter()

# First pass: Count entity frequencies
chunk_size = 5000
chunks = pd.read_csv(input_file, chunksize=chunk_size)

for i, chunk in enumerate(chunks):
    print(f"Processing chunk {i + 1} for entity counting...")
    
    for col in ner_columns:
        if col in chunk.columns:
            # Convert and preprocess NER results
            chunk[col] = chunk[col].astype(str).map(convert_and_preprocess)
            
            # Explode and count entities
            exploded_entities = chunk[col].explode()
            overall_entity_counts.update(exploded_entities.dropna())
    
    print(f"Chunk {i + 1} processed. Total unique entities: {len(overall_entity_counts)}")
    sys.stdout.flush()

# Filter entities that appear more than 5 times
filtered_entities = {entity: count for entity, count in overall_entity_counts.items() 
                    if count > 5 and entity != ''}

print(f"Filtered entities (count > 5): {len(filtered_entities)} (from {len(overall_entity_counts)} total)")

# Show top entities
print("\nTop 10 most frequent entities:")
for entity, count in Counter(filtered_entities).most_common(10):
    print(f"  {entity}: {count}")

# Initialize Incremental PCA
n_components = 20
ipca = IncrementalPCA(n_components=n_components)

# Second pass: Fit PCA
chunks = pd.read_csv(input_file, chunksize=chunk_size)

print("\nFitting Incremental PCA...")
for i, chunk in enumerate(chunks):
    # Process all NER columns
    all_entities_in_chunk = []
    
    for col in ner_columns:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).map(convert_and_preprocess)
    
    # For each row, combine all entities from all NER columns (选项B)
    for idx, row in chunk.iterrows():
        row_entities = []
        for col in ner_columns:
            if col in chunk.columns:
                row_entities.extend(row[col])
        all_entities_in_chunk.append(list(set(row_entities)))  # Remove duplicates within row
    
    # Create entity count matrix
    entity_counts_matrix = np.array([
        [entities.count(entity) for entity in filtered_entities.keys()] 
        for entities in all_entities_in_chunk
    ])
    
    # Fit Incremental PCA
    if entity_counts_matrix.size > 0:
        ipca.partial_fit(entity_counts_matrix)
    
    print(f"Fitted PCA on chunk {i + 1}")
    sys.stdout.flush()

# Third pass: Transform and save
output_file = os.path.join(output_dir, 'lab_prescrb_demo_adms_org_final_with_ner_pca.csv')
chunks = pd.read_csv(input_file, chunksize=chunk_size)

print("\nTransforming data with PCA...")
for i, chunk in enumerate(chunks):
    # Process NER columns
    all_entities_in_chunk = []
    
    for col in ner_columns:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype(str).map(convert_and_preprocess)
    
    # Combine entities for each row (选项B: 合并所有NER列)
    for idx, row in chunk.iterrows():
        row_entities = []
        for col in ner_columns:
            if col in chunk.columns:
                row_entities.extend(row[col])
        all_entities_in_chunk.append(list(set(row_entities)))
    
    # Create entity count matrix
    entity_counts_matrix = np.array([
        [entities.count(entity) for entity in filtered_entities.keys()] 
        for entities in all_entities_in_chunk
    ])
    
    # Transform with PCA
    if entity_counts_matrix.size > 0:
        X_reduced = ipca.transform(entity_counts_matrix)
    else:
        X_reduced = np.zeros((len(chunk), n_components))
    
    # Create PCA DataFrame
    pca_df = pd.DataFrame(X_reduced, columns=[f'entity_pca_{j}' for j in range(n_components)])
    
    # Combine with original data
    original_data = chunk.reset_index(drop=True)
    final_chunk = pd.concat([original_data, pca_df], axis=1)
    
    # Save chunk
    final_chunk.to_csv(output_file, mode='a', 
                      header=not os.path.exists(output_file), index=False)
    
    print(f"Saved chunk {i + 1}")
    sys.stdout.flush()

# Save filtered entities
filtered_entities_df = pd.DataFrame(list(filtered_entities.items()), 
                                  columns=['Entity', 'Count'])
filtered_entities_df.to_csv(os.path.join(output_dir, 'filtered_entities.csv'), index=False)

# Save PCA model
pca_model_path = os.path.join(tool_dir, 'entity_pca_model.joblib')
dump(ipca, pca_model_path)

print("\n PCA embedding complete!")
print(f"Results saved to: {output_file}")
print(f"Filtered entities saved to: {os.path.join(output_dir, 'filtered_entities.csv')}")
print(f"PCA model saved to: {pca_model_path}")
print(f"Added {n_components} PCA dimensions: entity_pca_0 to entity_pca_{n_components-1}")
print(f"Final dataset includes original data + 20 PCA entity features")