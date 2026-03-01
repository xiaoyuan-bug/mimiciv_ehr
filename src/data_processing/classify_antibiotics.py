#!/usr/bin/env python3
"""
Classify drugs from prescriptions.csv into antibiotic categories
Based on medical/pharmacological knowledge
"""

import pandas as pd
import re
from collections import defaultdict

# Comprehensive antibiotic classification based on medical knowledge
ANTIBIOTIC_CATEGORIES = {
    'antibiotics_exposure_aminoglycoside': {
        'generic_names': [
            'gentamicin', 'tobramycin', 'amikacin', 'streptomycin',
            'neomycin', 'kanamycin', 'paromomycin', 'netilmicin',
            'spectinomycin', 'framycetin'
        ],
        'brand_names': [
            'garamycin', 'nebcin', 'amikin', 'neo-fradin'
        ],
        'patterns': [
            r'gentamicin', r'tobramycin', r'amikacin', r'streptomycin',
            r'neomycin', r'kanamycin', r'paromomycin', r'netilmicin',
            r'mycin.*sulfate'
        ]
    },
    
    'antibiotics_exposure_sulfamethoxazole': {
        'generic_names': [
            'sulfamethoxazole', 'trimethoprim', 'cotrimoxazole',
            'sulfisoxazole', 'sulfadiazine', 'sulfasalazine',
            'sulfacetamide', 'sulfadoxine', 'sulfanilamide'
        ],
        'brand_names': [
            'bactrim', 'septra', 'cotrim', 'sulfatrim'
        ],
        'patterns': [
            r'sulfameth', r'trimethoprim', r'bactrim', r'septra',
            r'cotrimoxazole', r'tmp[/-]?smx', r'sulfa[a-z]+',
            r'cotrim', r'sulfatrim'
        ]
    },
    
    'antibiotics_exposure_fluoroquinolone': {
        'generic_names': [
            'ciprofloxacin', 'levofloxacin', 'moxifloxacin', 'ofloxacin',
            'norfloxacin', 'gemifloxacin', 'delafloxacin', 'gatifloxacin',
            'enoxacin', 'lomefloxacin', 'sparfloxacin', 'grepafloxacin',
            'trovafloxacin', 'clinafloxacin', 'sitafloxacin', 'prulifloxacin'
        ],
        'brand_names': [
            'cipro', 'levaquin', 'avelox', 'floxin', 'noroxin', 'factive'
        ],
        'patterns': [
            r'ciprofloxacin', r'levofloxacin', r'moxifloxacin', r'ofloxacin',
            r'norfloxacin', r'gemifloxacin', r'[a-z]*floxacin',
            r'cipro\b', r'levaquin', r'avelox'
        ]
    },
    
    'antibiotics_exposure_cephalosporin': {
        'generic_names': [
            # 1st generation
            'cefazolin', 'cephalexin', 'cefadroxil', 'cephalothin', 'cephapirin', 'cephradine',
            # 2nd generation
            'cefuroxime', 'cefoxitin', 'cefotetan', 'cefaclor', 'cefprozil', 'loracarbef', 'cefmetazole',
            # 3rd generation
            'ceftriaxone', 'cefotaxime', 'ceftazidime', 'cefixime', 'cefpodoxime', 'ceftibuten',
            'cefdinir', 'cefditoren', 'cefoperazone', 'ceftizoxime',
            # 4th generation
            'cefepime', 'cefpirome',
            # 5th generation
            'ceftaroline', 'ceftobiprole',
            # Others
            'ceftolozane', 'cefiderocol'
        ],
        'brand_names': [
            'ancef', 'keflex', 'rocephin', 'claforan', 'fortaz', 'maxipime', 'teflaro', 'duricef'
        ],
        'patterns': [
            r'cef[a-z]+', r'cephalexin', r'cefazolin', r'cefuroxime',
            r'ceftriaxone', r'cefepime', r'ceftazidime', r'cefotaxime',
            r'cephalosporin', r'ancef', r'keflex', r'rocephin'
        ]
    },
    
    'antibiotics_exposure_polymyxin': {
        'generic_names': [
            'polymyxin', 'colistin', 'polymyxin b', 'polymyxin e', 'colistimethate'
        ],
        'brand_names': [
            'coly-mycin'
        ],
        'patterns': [
            r'polymyxin', r'colistin', r'polymixin', r'colistimethate',
            r'coly[- ]?mycin'
        ]
    },
    
    'antibiotics_exposure_nitrofurantoin': {
        'generic_names': [
            'nitrofurantoin', 'nitrofurazone', 'furazolidone', 'nifuroxazide'
        ],
        'brand_names': [
            'macrodantin', 'macrobid', 'furadantin', 'nitrofuran'
        ],
        'patterns': [
            r'nitrofurantoin', r'macrodantin', r'macrobid', r'furadantin',
            r'nitrofura[a-z]+'
        ]
    },
    
    'antibiotics_exposure_carbapenem': {
        'generic_names': [
            'meropenem', 'imipenem', 'ertapenem', 'doripenem',
            'biapenem', 'panipenem', 'tebipenem', 'razupenem'
        ],
        'brand_names': [
            'merrem', 'primaxin', 'invanz', 'doribax'
        ],
        'patterns': [
            r'meropenem', r'imipenem', r'ertapenem', r'doripenem',
            r'carbapenem', r'[a-z]*penem', r'merrem', r'primaxin'
        ]
    },
    
    # Additional categories for comprehensive classification
    'antibiotics_exposure_penicillin': {
        'generic_names': [
            'penicillin', 'amoxicillin', 'ampicillin', 'oxacillin',
            'nafcillin', 'dicloxacillin', 'piperacillin', 'ticarcillin',
            'mezlocillin', 'azlocillin', 'carbenicillin', 'methicillin',
            'cloxacillin', 'flucloxacillin', 'phenoxymethylpenicillin'
        ],
        'brand_names': [
            'amoxil', 'augmentin', 'unasyn', 'zosyn', 'timentin'
        ],
        'patterns': [
            r'penicillin', r'amoxicillin', r'ampicillin', r'oxacillin',
            r'nafcillin', r'[a-z]*cillin', r'amoxil', r'augmentin', r'zosyn'
        ]
    },
    
    'antibiotics_exposure_macrolide': {
        'generic_names': [
            'azithromycin', 'erythromycin', 'clarithromycin', 'roxithromycin',
            'spiramycin', 'telithromycin', 'fidaxomicin', 'josamycin'
        ],
        'brand_names': [
            'zithromax', 'z-pak', 'biaxin', 'ery-tab', 'erythrocin'
        ],
        'patterns': [
            r'azithromycin', r'erythromycin', r'clarithromycin', r'[a-z]*thromycin',
            r'zithromax', r'z[- ]?pak', r'biaxin'
        ]
    },
    
    'antibiotics_exposure_tetracycline': {
        'generic_names': [
            'tetracycline', 'doxycycline', 'minocycline', 'tigecycline',
            'eravacycline', 'omadacycline', 'sarecycline', 'demeclocycline'
        ],
        'brand_names': [
            'vibramycin', 'doryx', 'minocin', 'tygacil', 'nuzyra'
        ],
        'patterns': [
            r'tetracycline', r'doxycycline', r'minocycline', r'tigecycline',
            r'[a-z]*cycline', r'vibramycin', r'doryx'
        ]
    },
    
    'antibiotics_exposure_glycopeptide': {
        'generic_names': [
            'vancomycin', 'teicoplanin', 'telavancin', 'dalbavancin',
            'oritavancin', 'ramoplanin', 'decaplanin'
        ],
        'brand_names': [
            'vancocin', 'firvanq', 'vibativ', 'dalvance', 'orbactiv'
        ],
        'patterns': [
            r'vancomycin', r'teicoplanin', r'[a-z]*vancin',
            r'vancocin', r'dalvance'
        ]
    },
    
    'antibiotics_exposure_lincosamide': {
        'generic_names': [
            'clindamycin', 'lincomycin', 'pirlimycin'
        ],
        'brand_names': [
            'cleocin', 'dalacin'
        ],
        'patterns': [
            r'clindamycin', r'lincomycin', r'cleocin', r'dalacin'
        ]
    },
    
    'antibiotics_exposure_oxazolidinone': {
        'generic_names': [
            'linezolid', 'tedizolid', 'radezolid', 'eperezolid'
        ],
        'brand_names': [
            'zyvox', 'sivextro'
        ],
        'patterns': [
            r'linezolid', r'tedizolid', r'[a-z]*zolid', r'zyvox'
        ]
    },
    
    'antibiotics_exposure_metronidazole': {
        'generic_names': [
            'metronidazole', 'tinidazole', 'ornidazole', 'secnidazole'
        ],
        'brand_names': [
            'flagyl', 'tindamax', 'solosec'
        ],
        'patterns': [
            r'metronidazole', r'tinidazole', r'[a-z]*idazole', r'flagyl'
        ]
    }
}


def classify_drug(drug_name):
    """
    Classify a drug into antibiotic categories
    Returns: list of matched categories
    """
    if pd.isna(drug_name):
        return []
    
    drug_lower = str(drug_name).lower().strip()
    matched_categories = []
    
    for category, info in ANTIBIOTIC_CATEGORIES.items():
        # Check patterns
        for pattern in info['patterns']:
            if re.search(pattern, drug_lower):
                matched_categories.append(category)
                break
    
    return matched_categories


def main():
    print("Loading prescriptions data...")
    # Read only the drug column for efficiency
    df = pd.read_csv('./prescriptions.csv', usecols=['drug'])
    
    print(f"Total prescriptions: {len(df)}")
    print(f"Unique drugs: {df['drug'].nunique()}")
    
    # Get unique drugs
    unique_drugs = df['drug'].dropna().unique()
    print(f"Processing {len(unique_drugs)} unique drugs...")
    
    # Classify each drug
    drug_classification = defaultdict(list)
    
    for drug in unique_drugs:
        categories = classify_drug(drug)
        for category in categories:
            drug_classification[category].append(drug)
    
    # Print results
    print("\n" + "="*80)
    print("ANTIBIOTIC CLASSIFICATION RESULTS")
    print("="*80)
    
    for category in sorted(ANTIBIOTIC_CATEGORIES.keys()):
        drugs = sorted(drug_classification[category])
        print(f"\n{category}:")
        print(f"  Total drugs matched: {len(drugs)}")
        if len(drugs) > 0:
            print(f"  Sample drugs (first 20):")
            for drug in drugs[:20]:
                print(f"    - {drug}")
    
    # Save complete classification to file
    print("\n" + "="*80)
    print("Saving complete classification to file...")
    
    with open("./processed/drug_classification_complete.txt", "w") as f:
        f.write("COMPLETE ANTIBIOTIC DRUG CLASSIFICATION\n")
        f.write("="*80 + "\n\n")
        
        for category in sorted(ANTIBIOTIC_CATEGORIES.keys()):
            drugs = sorted(drug_classification[category])
            f.write(f"\n{category}:\n")
            f.write(f"Total matched drugs: {len(drugs)}\n")
            f.write("-"*80 + "\n")
            for drug in drugs:
                f.write(f"  - {drug}\n")
    
    print("Saved to: ./processed/drug_classification_complete.txt")
    
    # Generate Python code for the patterns
    print("\n" + "="*80)
    print("Generating updated antibiotic_patterns dictionary...")
    
    with open("./processed/antibiotic_patterns_updated.py", "w") as f:
        f.write("# Updated antibiotic patterns based on actual data analysis\n")
        f.write("# Generated by classify_antibiotics.py\n\n")
        f.write("antibiotic_patterns = {\n")
        
        for i, (category, info) in enumerate(ANTIBIOTIC_CATEGORIES.items()):
            f.write(f"    '{category}': [\n")
            for pattern in info['patterns']:
                f.write(f"        r'{pattern}',\n")
            f.write(f"    ]")
            if i < len(ANTIBIOTIC_CATEGORIES) - 1:
                f.write(",")
            f.write("\n")
        
        f.write("}\n")
    
    print("Saved to: ./processed/antibiotic_patterns_updated.py")
    
    # Generate statistics
    print("\n" + "="*80)
    print("STATISTICS")
    print("="*80)
    total_classified = sum(len(drugs) for drugs in drug_classification.values())
    print(f"Total unique drugs classified: {total_classified}")
    print(f"Total unique drugs in dataset: {len(unique_drugs)}")
    print(f"Classification rate: {total_classified/len(unique_drugs)*100:.2f}%")
    
    # Find most common categories
    print("\nTop categories by number of unique drugs:")
    category_counts = [(cat, len(drugs)) for cat, drugs in drug_classification.items()]
    category_counts.sort(key=lambda x: x[1], reverse=True)
    for cat, count in category_counts[:10]:
        print(f"  {cat}: {count} drugs")


if __name__ == "__main__":
    main()
