

#!/usr/bin/env python
# coding: utf-8

# In[13]:


import pickle

import pandas as pd
import openml
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier

get_ipython().run_line_magic('matplotlib', 'inline')


# In[14]:


print(f'pandas=={pd.__version__}')
print(f'numpy=={np.__version__}')
print(f'sklearn=={sklearn.__version__}')


# In[15]:


# fumction for loadind data
def load_data():
    # Fetch dataset 38 directly from OpenML via ID
    # 'as_frame=True' forces scikit-learn to parse the ARFF file directly into a clean Pandas DataFrame
    print("Downloading and parsing data...")
    oml_data = fetch_openml(data_id=38, as_frame=True, parser="auto")
    # Extract the DataFrame
    df = oml_data.frame
    df = df.drop(columns=['TBG'], errors='ignore')
    categorical = df.select_dtypes(exclude=['number']).columns  
    for col in categorical:
        df[col] = df[col].fillna(df[col].mode()) 
    numerical = df.select_dtypes(include=['number']).columns
    for col in numerical:
        df[col] = df[col].fillna(df[col].median())

    df = df.replace('?', np.nan) # 1. Replace '?' with real NaN across the whole DataFrame
    df['sex'] = df['sex'].fillna(df['sex'].mode()[0])# 2. Fill 'sex' using .mode()[0] (note the [0] at the end!)

    return(df)









# In[16]:


def train_model(df):
    numerical = ['age', 'TSH', 'T3', 'TT4', 'T4U', 'FTI']
    categorical = [
        'sex', 'on_thyroxine', 'query_on_thyroxine', 'on_antithyroid_medication',
        'sick', 'pregnant', 'thyroid_surgery', 'I131_treatment',
        'query_hypothyroid', 'query_hyperthyroid', 'lithium', 'goitre',
        'tumor', 'hypopituitary', 'psych', 'TSH_measured', 'T3_measured',
        'TT4_measured', 'T4U_measured', 'FTI_measured', 'TBG_measured',
        'referral_source'
    ]

    y_train = df['Class']
    train_dict = df[categorical + numerical].to_dict(orient='records')

    pipeline = make_pipeline(
        DictVectorizer(sparse=False),
        RandomForestClassifier(
            n_estimators=200,      # Replace with your best_params_
            max_depth=20,          # Replace with your best_params_
            min_samples_split=2,   # Replace with your best_params_
            min_samples_leaf=1,    # Replace with your best_params_
            max_features='sqrt',   # Replace with your best_params_
            n_jobs=-1,             # Uses all CPU cores for faster training
            random_state=42
        )
    )

    pipeline.fit(train_dict, y_train)
    return pipeline


# In[17]:


def save_model(pipeline, output_file):
    with open(output_file, 'wb') as f_out:
        pickle.dump(pipeline, f_out)



# In[18]:


df = load_data()
pipeline = train_model(df)
save_model(pipeline, 'model.bin')

print('Model saved to model.bin')


# In[ ]:





# In[ ]:





# In[ ]:




