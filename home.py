import pandas as pd
import matplotlib.pyplot as plt
import tensorflow
from tensorflow.keras.models import load_model
from tf_explain.core.grad_cam import GradCAM
from PIL import Image
import streamlit as st
import numpy as np
import warnings 
warnings.filterwarnings('ignore')



st.set_page_config("Melanoma Detection")

st.subheader("**Basic Infomation of Melanoma**")
    
st.info("""
**1. What is Melanoma?**\n
Melanoma is a cancer of the melanocytes, the cells in the skin that produce melanin, the pigment responsible for skin color. 
It is the most dangerous type of skin cancer, as it can spread quickly to other parts of the body if not found and treated early.\n""")
st.info("""
**2. Causes and Risk Factors:**\n
UV Radiation: The primary cause is exposure to ultraviolet (UV) rays from sunlight and tanning beds. 
Other Locations: While most commonly found on sun-exposed areas, it can also develop on skin not exposed to the sun or in other locations, such as the mouth or gastrointestinal tract. 
""")
st.info("""
**3. Diagnosis:**\n
Biopsy: The definitive way to diagnose melanoma is through a biopsy, where a small tissue sample is removed and examined under a microscope.
Sentinel Lymph Node Biopsy: For higher-risk cases, this procedure identifies the nearest lymph node that the cancer might spread to.
""")
st.info("""
**4. Treatment:**\n
Surgery: The main treatment is surgery to remove the tumor and a surrounding border of healthy tissue (wide excision). 
Adjuvant Therapies: For more advanced disease, treatments may include chemotherapy, immunotherapy, or radiation therapy. 
""")
st.info("""
            **Types:**\n
i) Melanoma is a type of skin cancer that develops from melanocytes — the pigment-producing cells in the skin.\n
ii) When these melanocytes grow abnormally but remain localized, they are benign (e.g., a common mole).\n
iii) When they start to invade nearby tissues or spread to other parts of the body, they are malignant — meaning cancerous melanoma.
""")
    
st.divider()
    
st.write("Some Examples : ")

benign=Image.open("benign.jpg")
malignant=Image.open('malignant.jpg')

col1,col2=st.columns(2)

with col1:
    st.image(benign,caption='Benign Melanoma Cells')
with col2:
    st.image(malignant,caption='Malignant Melanoma Cells')
    

    

        





    
