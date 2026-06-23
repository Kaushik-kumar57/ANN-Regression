import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
import pickle

model = tf.keras.models.load_model('regression_model.h5')


with open("gender_label_encoder.pkl", 'rb') as file :
    gender_label_encoder = pickle.load(file)

with open("geo_one_hot_encoder.pkl", 'rb') as file :
    geo_one_hot_encoder = pickle.load(file)

with open('scaler.pkl', 'rb') as file :
    scaler = pickle.load(file)


# Streamlit App

st.title("Salary Prediction")



geography = st.selectbox('Geography', geo_one_hot_encoder.categories_[0])
gender = st.selectbox('Gender', gender_label_encoder.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
exited = st.selectbox('Exited', [0, 1])
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_number = st.selectbox('Is Active Member', [0, 1])


input_data = pd.DataFrame({
    'CreditScore' : [credit_score],
    'Gender' : [gender_label_encoder.transform([gender])[0]],
    'Age' : [age],
    'Tenure' : [tenure],
    'Balance' : [balance],
    'NumOfProducts' : [num_of_products],
    'HasCrCard' : [has_cr_card],
    'IsActiveMember' : [is_active_number],
    'Exited' :[exited]
})


geo_encoded = geo_one_hot_encoder.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded, columns=geo_one_hot_encoder.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

input_data_scaled = scaler.transform(input_data)

prediction = model.predict(input_data_scaled)
predicted_salary = prediction[0][0]


st.write(f"Predicted Estimated Salary : ${predicted_salary:.2f}")