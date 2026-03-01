# Refined antibiotic patterns based on medical knowledge
# Eliminates false positives (e.g., morphine sulfate, magnesium sulfate)

antibiotic_patterns = {
    'antibiotics_exposure_aminoglycoside': [
        r'gentamicin', r'tobramycin', r'amikacin', r'streptomycin', 
        r'neomycin', r'kanamycin', r'paromomycin', r'netilmicin',
        r'spectinomycin', r'framycetin'
    ],
    'antibiotics_exposure_sulfamethoxazole': [
        # Only match true sulfonamide antibiotics, not sulfates
        r'\bsulfameth(?!asone)', r'\btrimethoprim\b', r'\bbactrim\b', r'\bseptra\b', 
        r'\bcotrimoxazole\b', r'\btmp[/-]?smx\b',
        r'\bsulfisoxazole\b', r'\bsulfadiazine\b', r'\bsulfasalazine\b',
        r'\bsulfacetamide\b', r'\bsulfadoxine\b', r'\bcotrim\b', r'\bsulfatrim\b',
        # Exclude non-antibiotic sulfates
        r'(?<!morphine )(?<!magnesium )(?<!ferrous )(?<!albuterol )(?<!atropine )(?<!codeine )sulfameth'
    ],
    'antibiotics_exposure_fluoroquinolone': [
        r'ciprofloxacin', r'levofloxacin', r'moxifloxacin', r'ofloxacin',
        r'norfloxacin', r'gemifloxacin', r'delafloxacin', r'gatifloxacin',
        r'[a-z]*floxacin',  # Catch all fluoroquinolones
        r'\bcipro\b', r'\blevaquin\b', r'\bavelox\b', r'\bfloxin\b'
    ],
    'antibiotics_exposure_cephalosporin': [
        # Match all cephalosporin generations
        r'cef[a-z]+',  # Generic cef- pattern
        # 1st generation
        r'cephalexin', r'cefazolin', r'cefadroxil', r'cephalothin',
        # 2nd generation
        r'cefuroxime', r'cefoxitin', r'cefotetan', r'cefaclor', r'cefprozil',
        # 3rd generation
        r'ceftriaxone', r'cefotaxime', r'ceftazidime', r'cefixime', r'cefpodoxime', 
        r'ceftibuten', r'cefdinir', r'cefoperazone',
        # 4th generation
        r'cefepime', r'cefpirome',
        # 5th generation
        r'ceftaroline', r'ceftobiprole',
        # Others
        r'ceftolozane', r'cefiderocol', r'ceftazidime.*avibactam',
        # Brand names
        r'cephalosporin', r'\bancef\b', r'\bkeflex\b', r'\brocephin\b'
    ],
    'antibiotics_exposure_polymyxin': [
        r'polymyxin', r'colistin', r'polymixin', r'colistimethate',
        r'coly[- ]?mycin'
    ],
    'antibiotics_exposure_nitrofurantoin': [
        r'nitrofurantoin', r'nitrofurazone', r'furazolidone', 
        r'macrodantin', r'macrobid', r'furadantin', r'\bnitrofuran\b'
    ],
    'antibiotics_exposure_carbapenem': [
        r'meropenem', r'imipenem', r'ertapenem', r'doripenem', 
        r'biapenem', r'panipenem', r'tebipenem',
        r'carbapenem', r'[a-z]*penem',
        r'\bmerrem\b', r'\bprimaxin\b', r'\binvanz\b'
    ],
    'antibiotics_exposure_penicillin': [
        # Beta-lactam antibiotics
        r'penicillin', r'amoxicillin', r'ampicillin', r'oxacillin',
        r'nafcillin', r'dicloxacillin', r'piperacillin', r'ticarcillin',
        r'mezlocillin', r'azlocillin', r'carbenicillin', r'methicillin',
        r'cloxacillin', r'flucloxacillin',
        r'[a-z]*cillin',  # Catch all penicillins
        # Combinations and brand names
        r'amoxil', r'augmentin', r'\bzosyn\b', r'\bunasyn\b', r'\btimentin\b'
    ],
    'antibiotics_exposure_macrolide': [
        r'azithromycin', r'erythromycin', r'clarithromycin', r'roxithromycin',
        r'spiramycin', r'telithromycin', r'fidaxomicin',
        r'[a-z]*thromycin',  # Catch all macrolides
        r'\bzithromax\b', r'z[- ]?pak', r'\bbiaxin\b', r'ery[- ]?tab'
    ],
    'antibiotics_exposure_tetracycline': [
        r'tetracycline', r'doxycycline', r'minocycline', r'tigecycline',
        r'eravacycline', r'omadacycline', r'sarecycline', r'demeclocycline',
        r'[a-z]*cycline',  # Catch all tetracyclines
        r'\bvibramycin\b', r'\bdoryx\b', r'\bminocin\b', r'\btygacil\b'
    ],
    'antibiotics_exposure_glycopeptide': [
        r'vancomycin', r'teicoplanin', r'telavancin', r'dalbavancin',
        r'oritavancin', r'ramoplanin',
        r'[a-z]*vancin',  # Catch vancomycin derivatives
        r'\bvancocin\b', r'\bfirvanq\b', r'\bdalvance\b', r'\borbactiv\b'
    ],
    'antibiotics_exposure_lincosamide': [
        r'clindamycin', r'lincomycin', r'pirlimycin',
        r'\bcleocin\b', r'\bdalacin\b'
    ],
    'antibiotics_exposure_oxazolidinone': [
        r'linezolid', r'tedizolid', r'radezolid', r'eperezolid',
        r'[a-z]*zolid',  # Catch all oxazolidinones
        r'\bzyvox\b', r'\bsivextro\b'
    ],
    'antibiotics_exposure_metronidazole': [
        r'metronidazole', r'tinidazole', r'ornidazole', r'secnidazole',
        r'[a-z]*idazole',  # Catch all nitroimidazoles
        r'\bflagyl\b', r'\btindamax\b', r'\bsolosec\b'
    ]
}

# Additional antibiotic classes that may be useful
additional_antibiotic_patterns = {
    'antibiotics_exposure_rifamycin': [
        r'rifampin', r'rifampicin', r'rifabutin', r'rifaximin', r'rifapentine'
    ],
    'antibiotics_exposure_fosfomycin': [
        r'fosfomycin', r'monurol'
    ],
    'antibiotics_exposure_daptomycin': [
        r'daptomycin', r'cubicin'
    ],
    'antibiotics_exposure_bacitracin': [
        r'bacitracin'
    ]
}
