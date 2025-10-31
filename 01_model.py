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

@st.cache_resource
def load_models():
    model=load_model('model.keras')
    return model

model=load_models()

explainer=GradCAM()

st.title("Melanoma (Skin Cancer) Classifier")
st.markdown("#### This Model Classifes skin cells into Benign/Malignant Cells.")

with st.form("input_form"):
    img=st.file_uploader("Upload image of skin cells",['png','jpg','jpeg'])
    submitted=st.form_submit_button('Predict',type='primary')
    if submitted:
        if img is not None:
            img=Image.open(img)
            img=img.resize((256,256))
            col1,col2,col3=st.columns(3)
            with col2:
                st.image(img,caption="Uploaded Image")
            img=np.array(img)/255.0
            img=np.expand_dims(img,axis=0)
            with st.spinner("Predicting..."):
                y_pred=model.predict(img)[0][0]

                if y_pred>0.5:
                    st.error(f"**Malignant** Melanoma Cell -> {y_pred*100:.2f}%")
                else:
                    st.success(f"**Benign** Melanoma Cell -> {(1-y_pred)*100:.2f}%")
                
                st.write("GradCAM Explainer:")
                grid=explainer.explain(
                    model=model,
                    layer_name='conv4',
                    validation_data=(img,None),
                    class_index=0
                )
                col1,col2,col3=st.columns(3)
                with col2:
                    st.image(grid)

                st.info("""
                    **Note:**\n
                    1. **Bright yellow regions:** areas where the model focused most strongly when predicting the selected class (Here, Malignant Melanoma Cells).\n
                    2. **Green areas:** moderate influence.\n
                    3. **purple regions:** low or negligible influence in the model’s decision.
                """)
