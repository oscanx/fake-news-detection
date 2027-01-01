#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pickle
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn


# In[2]:


# 1. Load the trained pipeline using pickle
model_file = 'model.bin'
with open(model_file, 'rb') as f_in:
    pipeline = pickle.load(f_in)

app = FastAPI(title="Thyroid Disease Prediction API")


# In[3]:


# 2. Define the input schema (matching your train.py features)
class PatientData(BaseModel):
    age: float
    TSH: float
    T3: float
    TT4: float
    T4U: float
    FTI: float
    sex: str
    on_thyroxine: str
    query_on_thyroxine: str
    on_antithyroid_medication: str
    sick: str
    pregnant: str
    thyroid_surgery: str
    I131_treatment: str
    query_hypothyroid: str
    query_hyperthyroid: str
    lithium: str
    goitre: str
    tumor: str
    hypopituitary: str
    psych: str
    TSH_measured: str
    T3_measured: str
    TT4_measured: str
    T4U_measured: str
    FTI_measured: str
    TBG_measured: str
    referral_source: str


# In[4]:


# 3. Create the prediction endpoint
@app.post("/predict")
def predict(patient: PatientData):
    patient_dict = patient.model_dump()

    prediction = pipeline.predict([patient_dict])[0]
    probabilities = pipeline.predict_proba([patient_dict])[0]

    classes = pipeline.classes_
    prob_dict = {str(cls): round(float(prob), 4) for cls, prob in zip(classes, probabilities)}

    return {
        "predicted_class": str(prediction),
        "probabilities": prob_dict
    }


# In[5]:


# 4. Run the server
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9696)


# In[ ]:




