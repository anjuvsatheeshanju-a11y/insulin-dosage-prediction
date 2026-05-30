import streamlit as st
from PIL import Image    # to load image
import joblib
import numpy as np
import xgboost as xgb 


model=joblib.load('XGB_model.pkl')
scaler=joblib.load('scaler.pkl')
le0=joblib.load('le0.pkl')
le1=joblib.load('le1.pkl')
le2=joblib.load('le2.pkl')
le3=joblib.load('le3.pkl')
target_encoder=joblib.load('target_encoder.pkl')
Scaler=joblib.load('transform.pkl')

st.title('Insulin dosage prediction')
st.header('Data Analysis')
st.subheader('Data Description')
st.write('Enter description here')


#user input
#pclass=st.number_input('Enter your PClass:')

options=['male','female']
gender=st.selectbox('Choose your Gender:',options)

age=st.number_input("Enter your Age:")
#sibsp=st.number_input('Enter your SibSp:')

#embarked_options=['C','Q','S']
options=['yes','no']
family_history=st.selectbox('Family History:',options)

#Embarked=st.selectbox('Choose your embarkation port:',embarked_options)
glucose_level =st.number_input("Enter the glucose level:")

options=['high','medium','low']
food_intake=st.selectbox('Food_intake:',options)

options=['insulin','oral','none']
previous_medications=st.selectbox('previous medicines:',options)

BMI=st.number_input("Enter your bmi:")

sleep_hours=st.number_input("Enter your sleeping hour:")


if st.button('Predict insulin dosage'):
    if gender and family_history:
        try:
            gender=le0.transform([gender])[0]
            family_history=le1.transform([family_history])[0]
            food_intake=le2.transform([food_intake])[0]
            previous_medications=le3.transform([previous_medications])[0]

            # model prediction
            prediction=model.predict(Scaler.transform([[ gender,
                    age,
                    family_history,
                    glucose_level,
                    food_intake,
                    previous_medications,
                    BMI,
                    sleep_hours]]))[0]

           # Output  project
            if prediction == 0:
                st.write('Prediction: Down')
            elif prediction == 1:
                st.write('Prediction: NO')
            elif prediction == 2:
                st.write('Prediction: Steady')
            else:
                st.write('Prediction: Up')

        except Exception as e:
            st.error(f"Error in prediction: {e}")
       
