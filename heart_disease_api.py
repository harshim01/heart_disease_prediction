import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load and prepare data
heart_data = pd.read_csv('heart_disease_data.csv')
X = heart_data.drop(columns='target', axis=1)
Y = heart_data['target']

# Train Logistic Regression Model
model = LogisticRegression()
model.fit(X, Y)

# Save the model
pickle.dump(model, open('model.pkl', 'wb'))

# Load the model
model = pickle.load(open('model.pkl', 'rb'))

# Streamlit app header
st.header('Heart Disease Prediction')

# Input fields with default values
age = st.text_input('Age (e.g., 45)', '25')
sex = st.text_input('Sex (0 = Female, 1 = Male)', '1')
cp = st.text_input('Chest Pain Type (0-3)', '1')
trestbps = st.text_input('Resting Blood Pressure (e.g., 120)', '120')
chol = st.text_input('Cholesterol Level (e.g., 200)', '200')
fbs = st.text_input('Fasting Blood Sugar > 120 mg/dl (1 = Yes, 0 = No)', '0')
restecg = st.text_input('Rest ECG (0-2)', '1')
thalach = st.text_input('Max Heart Rate Achieved (e.g., 150)', '150')
exang = st.text_input('Exercise Induced Angina (1 = Yes, 0 = No)', '0')
oldpeak = st.text_input('ST Depression (e.g., 1.0)', '0.0')
slope = st.text_input('Slope of Peak Exercise ST Segment (0-2)', '1')
ca = st.text_input('Number of Major Vessels (0-4)', '0')
thal = st.text_input('Thalassemia (0-3)', '1')

# Button to make predictions
if st.button('Predict'):
    # Prepare input data
    input_data = np.asarray([float(age), float(sex), float(cp), float(trestbps), float(chol),
                             float(fbs), float(restecg), float(thalach), float(exang), 
                             float(oldpeak), float(slope), float(ca), float(thal)]).reshape(1, -1)
    
    # Make prediction
    prediction = model.predict(input_data)

    # Display result immediately
    if prediction[0] == 0:
        st.success('The Person does **not** have Heart Disease')
    else:
        st.error('The Person **has** Heart Disease')
