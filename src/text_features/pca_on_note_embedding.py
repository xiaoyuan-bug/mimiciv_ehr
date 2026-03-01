import pandas as pd
import numpy as np
from sklearn.decomposition import IncrementalPCA
from joblib import dump
import os
import sys

# 修复核心：处理空值的embedding转换函数
def safe_embedding_conversion(x):
    try:
        # 处理nan值
        if pd.isna(x):
            return np.zeros(128)  # 128维零向量
            
        # 处理字符串格式
        return np.fromstring(x.strip('[]').replace('\n',''), sep=' ')
        
    except Exception as e:
        print(f"Error processing value: {x}")
        return np.zeros(128)

# 文件路径配置
input_file = '/ibex/project/c2205/xiaoyuan/mimiciv/notes/lab_prescrb_demo_adms_org_final_with_ner_pca_noteemb128.csv'
output_file = '/ibex/project/c2205/xiaoyuan/mimiciv/notes/lab_prescrb_demo_adms_org_final_with_ner_pca_noteemb20.csv'

# 初始化增量PCA
n_components = 20
chunk_size = 500  # 根据你的要求
ipca = IncrementalPCA(n_components=n_components)

count = 0
# 第一阶段：增量拟合PCA
print("Stage 1: Fitting Incremental PCA from 128D to 20D...")
for chunk in pd.read_csv(input_file, chunksize=chunk_size):
    print(f'processing chunk {count} ...')
    count+=1
    try:
        # 安全转换
        chunk['note_embedding'] = chunk['note_embedding'].apply(safe_embedding_conversion)
        
        # 过滤无效数据
        valid_embeddings = np.stack([x for x in chunk['note_embedding'] if x is not None and len(x) == 128])
        
        # 增量拟合
        if len(valid_embeddings) > 0:
            ipca.partial_fit(valid_embeddings)
            
    except Exception as e:
        print(f"Error during PCA fitting: {str(e)}")
        continue

print(f"PCA fitting completed. Explained variance: {ipca.explained_variance_ratio_.sum():.3f}")

# 第二阶段：应用PCA转换
print("Stage 2: Applying PCA transformation...")
for i, chunk in enumerate(pd.read_csv(input_file, chunksize=chunk_size)):
    try:
        # 安全转换
        chunk['note_embedding'] = chunk['note_embedding'].apply(safe_embedding_conversion)
        
        # 获取有效索引
        valid_idx = chunk['note_embedding'].apply(lambda x: x is not None and len(x) == 128)
        
        if valid_idx.sum() > 0:
            valid_embeddings = np.stack(chunk[valid_idx]['note_embedding'].values)
            
            # PCA转换
            reduced_embeddings = ipca.transform(valid_embeddings)
            
            # 重建DataFrame
            pca_columns = [f'note_emb_{j}' for j in range(n_components)]
            reduced_df = pd.DataFrame(reduced_embeddings, columns=pca_columns)
            
            # 合并原始数据
            final_df = pd.concat([
                chunk[valid_idx].reset_index(drop=True).drop(columns=['note_embedding']),
                reduced_df
            ], axis=1)
            
            # 保存结果
            mode = 'w' if i == 0 else 'a'
            header = (i == 0)
            final_df.to_csv(output_file, mode=mode, header=header, index=False)
            
            print(f"Processed and saved chunk {i}")
        
    except Exception as e:
        print(f"Error in chunk {i}: {str(e)}")
        continue

# 保存PCA模型
model_dir = './tool/'
os.makedirs(model_dir, exist_ok=True)
dump(ipca, os.path.join(model_dir, 'note_embedding_pca_20d_model.joblib'))
print('PCA kernel for note embedding (128D->20D) saved')

print(f"\n Final result saved to: {output_file}")
print(f"Added 20 columns: note_emb_0 to note_emb_19")