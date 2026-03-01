import spacy
import nltk
import sys
import scispacy
import pandas as pd
import numpy as np
from nltk.stem.wordnet import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords 
import re
from tqdm import tqdm
import os

# 下载NLTK数据
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
nltk.download('wordnet')

def name_extractor(text):
    """提取文本中的名词（医学术语通常是名词）"""
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    output = []
    for i in range(len(tagged)):
        if tagged[i][1] in ['NN', 'NNP', 'NNS', 'NNPS']:
            output.append(tagged[i][0])
    output_sentence = ' '.join(output)
    return output_sentence

def processor(sentence, minimum_length=3):
    """文本预处理：去停用词、词形还原、去重、过滤短词"""
    stop_words = set(stopwords.words('english')) 
    lemmatizer = WordNetLemmatizer()
    sentence_lower = sentence.lower()
    tmp = [re.sub('[^A-Za-z]+', '', i) for i in word_tokenize(sentence_lower)]
    sentence_lower_nospecialchar = [i for i in tmp if len(i) > 0]
    sentence_lower_nospecialchar_nostopword = [w for w in sentence_lower_nospecialchar if w not in stop_words] 
    sentence_lower_nospecialchar_nostopword_lemmatized = [lemmatizer.lemmatize(i, pos='n') for i in sentence_lower_nospecialchar_nostopword] 
    sentence_lower_nospecialchar_nostopword_lemmatized_deduplicated = list(set(sentence_lower_nospecialchar_nostopword_lemmatized))
    sentence_lower_nospecialchar_nostopword_lemmatized_deduplicated_fileteredshorts = [i for i in sentence_lower_nospecialchar_nostopword_lemmatized_deduplicated if len(i) > minimum_length]
    output_sentence = ' '.join(sentence_lower_nospecialchar_nostopword_lemmatized_deduplicated_fileteredshorts)
    return output_sentence

# 加载 NER 模型
print("Loading NER models...")
nlp_sci_lg = spacy.load("en_core_sci_lg")
print("✓ en_core_sci_lg loaded")
nlp_bc5cdr = spacy.load("en_ner_bc5cdr_md")
print("✓ en_ner_bc5cdr_md loaded")
nlp_bionlp13cg = spacy.load("en_ner_bionlp13cg_md")
print("✓ en_ner_bionlp13cg_md loaded")

# 文件路径
input_path = '/ibex/project/c2205/xiaoyuan/mimiciv/processed/lab_prescrb_demo_adms_org_final_processed.csv'
output_dir = './notes'
output_path = os.path.join(output_dir, 'lab_prescrb_demo_adms_org_final_with_ner.csv')

# 创建输出目录
os.makedirs(output_dir, exist_ok=True)

# 读取数据
print("\nLoading data...")
df_final = pd.read_csv(input_path)
print(f"Data loaded. Shape: {df_final.shape}")
print(f"Comments column info:")
print(f"  - Total rows: {len(df_final)}")
print(f"  - Non-null comments: {df_final['comments'].notna().sum()}")

# 显示示例comments
print(f"\nSample comments:")
for i, comment in enumerate(df_final['comments'].dropna().head(3)):
    print(f"  {i+1}: {str(comment)[:100]}...")

# 初始化NER结果字典（和你的sample代码一样的结构）
ner_results = {
    'output_terms_nlp_sci_lg': [],
    'output_terms_nlp_bc5cdr': [],
    'output_terms_nlp_bionlp13cg': [],
    'all_ner': []  # 合并所有模型结果
}

# 处理每个comment
print(f"\nProcessing {len(df_final)} comments...")
total_comments = len(df_final)

for i, comment in enumerate(df_final['comments']):
    if isinstance(comment, str):
        # 预处理文本（和你的sample代码一样）
        input_sentence = processor(name_extractor(comment))
        
        # 使用三个NER模型提取实体
        doc_sci_lg = nlp_sci_lg(input_sentence)
        sci_ents = [ent.text for ent in doc_sci_lg.ents]
        
        doc_bc5cdr = nlp_bc5cdr(input_sentence)
        bc5cdr_ents = [ent.text for ent in doc_bc5cdr.ents]
        
        doc_bionlp13cg = nlp_bionlp13cg(input_sentence)
        bionlp_ents = [ent.text for ent in doc_bionlp13cg.ents]
        
        # 合并并去重所有模型的结果
        combined_ents = list(set(sci_ents + bc5cdr_ents + bionlp_ents))
        
        # 存储结果
        ner_results['output_terms_nlp_sci_lg'].append(sci_ents)
        ner_results['output_terms_nlp_bc5cdr'].append(bc5cdr_ents)
        ner_results['output_terms_nlp_bionlp13cg'].append(bionlp_ents)
        ner_results['all_ner'].append(combined_ents)
    else:
        # 非字符串的comment（空值等）返回空列表
        ner_results['output_terms_nlp_sci_lg'].append([])
        ner_results['output_terms_nlp_bc5cdr'].append([])
        ner_results['output_terms_nlp_bionlp13cg'].append([])
        ner_results['all_ner'].append([])
    
    # 显示进度（和你的sample代码一样的格式）
    progress = (i + 1) / total_comments * 100
    sys.stdout.write(f"\rProcessing: {progress:.1f}%")
    sys.stdout.flush()

print("\n\nAdding NER results to dataframe...")

# 将NER结果添加到数据框（和你的sample代码一样的结构）
df_final_with_ner = df_final.assign(
    output_terms_nlp_sci_lg=ner_results['output_terms_nlp_sci_lg'],
    output_terms_nlp_bc5cdr=ner_results['output_terms_nlp_bc5cdr'],
    output_terms_nlp_bionlp13cg=ner_results['output_terms_nlp_bionlp13cg'],
    all_ner=ner_results['all_ner']
)

# 保存结果
df_final_with_ner.to_csv(output_path, index=False)

print(f"\n🎉 NER processing completed!")
print(f"Results saved to: {output_path}")

# 生成统计信息
non_empty_ner = sum(1 for result in ner_results['all_ner'] if len(result) > 0)
print(f"\nStatistics:")
print(f"  - Total processed: {len(df_final)}")
print(f"  - Rows with extracted entities: {non_empty_ner}")
print(f"  - Rows without entities: {len(df_final) - non_empty_ner}")
print(f"  - Success rate: {non_empty_ner/len(df_final)*100:.1f}%")

# 显示示例NER结果
print(f"\nSample NER results:")
examples_shown = 0
for i, (comment, ner_result) in enumerate(zip(df_final['comments'], ner_results['all_ner'])):
    if isinstance(comment, str) and len(ner_result) > 0 and examples_shown < 3:
        print(f"  Example {examples_shown + 1}:")
        print(f"    Original: {str(comment)[:80]}...")
        print(f"    Entities: {ner_result[:5]}{'...' if len(ner_result) > 5 else ''}")
        examples_shown += 1

print("\n All done!")