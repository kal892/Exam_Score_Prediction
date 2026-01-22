import pandas as pd
import numpy as np
import streamlit as st
import pickle 

#page setup
st.set_page_config(page_icon='📑', page_title='Exam Score Prediction')

#load LR model
with open('LR_model.pkl', 'rb') as file:
    model= pickle.load(file)

#load dataset
df= pd.read_csv('cleaned_dataset.csv')

with st.sidebar:
    st.title('ScoreSense: EXAM SCORE PREDICTOR')
    st.image('https://play-lh.googleusercontent.com/RudMKosdsV49p9YThmwfZTguWiMUsv9ra7arZjXAkGse2gB0gfj791hVlLyQZ-gFKSo')
    st.subheader('Where habits meet academic outcomes!')


with st.container(border=True):
    st.subheader('INFORMATIONS REQUIRED: ')
    age= st.number_input("Age: ",min_value=18,max_value=100,step=5)

    gender= st.radio("Gender: ",options=["Male","Female"],horizontal=True)
    gender= 1 if gender=="Male" else 0

    study_hours_per_day= st.number_input('Study hours per day- ', min_value=0.0, max_value=24.0, step=0.1)

    social_media_hours= st.number_input('Time spent on Social media hours per day- ', min_value=0.0, max_value=24.0, step=0.1)

    netflix_hours= st.number_input('Time spent on Netflix hours per day- ', min_value=0.0, max_value=24.0, step=0.1)

    part_time_job= st.radio("Working anywhere part time? ",options=["Yes","No"],horizontal=True)
    part_time_job = 1 if part_time_job=="Yes" else 0

    attendance_percentage= st.number_input('Attendance Percentage:', min_value=0.0, max_value=100.0, step=0.5)

    sleep_hours= st.number_input('Sleeping hours per day- ', min_value=0.0, max_value=24.0, step=0.1)

    d={'Poor':0, 'Average':1, 'Good':2}
    diet_quality= st.selectbox("How is your diet quality?",options=d.keys())
    diet_quality = d[diet_quality]
    st.write(diet_quality)

    d1={'Poor':0, 'Average':1, 'Good':2}
    internet_quality= st.selectbox("How is your internet quality?",options=d.keys())
    internet_quality = d1[internet_quality]
    st.write(internet_quality)

    mental_health_rating= st.number_input('How would you rate your mental health on a scale of 1-10?', min_value=0, max_value=10, step=1)

    extracurricular_participation= st.radio("Any extra curicullar activities are you involved in?",options=["Yes","No"],horizontal=True)
    extracurricular_participation= 1 if extracurricular_participation=="Yes" else 0

    def normalize_hours(study, social, netflix, sleep):
        total = study + social + netflix + sleep

        if total > 24 and total != 0:
            study = (study / total) * 24
            social = (social / total) * 24
            netflix = (netflix / total) * 24
            sleep = (sleep / total) * 24

        return study, social, netflix, sleep
    
    if st.button('Predict'):

        # Check total BEFORE normalization
        total_hours = (
            study_hours_per_day +
            social_media_hours +
            netflix_hours +
            sleep_hours
        )

        # Normalize hours
        study_hours_per_day, social_media_hours, netflix_hours, sleep_hours = normalize_hours(
            study_hours_per_day,
            social_media_hours,
            netflix_hours,
            sleep_hours
        )

        # Show warning if adjustment happened
        if total_hours > 24:
            st.warning("Total daily hours exceeded 24. Values were automatically adjusted.")

        # NOW create data (using normalized values)
        data = np.array([[ 
            age,
            gender,
            study_hours_per_day,
            social_media_hours,
            netflix_hours,
            part_time_job,
            attendance_percentage,
            sleep_hours,
            diet_quality,
            internet_quality,
            mental_health_rating,
            extracurricular_participation
        ]], dtype=float)

        pred = model.predict(data)
        pred = np.clip(pred, 0, 100)

        st.write(f"Predicted Exam Score: {pred[0]:.2f}")



    # if st.button('Predict'):
    #     data = np.array([[ 
    #         age,
    #         gender,
    #         study_hours_per_day,
    #         social_media_hours,
    #         netflix_hours,
    #         part_time_job,
    #         attendance_percentage,
    #         sleep_hours,
    #         diet_quality,
    #         internet_quality,
    #         mental_health_rating,
    #         extracurricular_participation
    #     ]])

    #     study_hours_per_day, social_media_hours, netflix_hours, sleep_hours = normalize_hours(
    #         study_hours_per_day,social_media_hours,netflix_hours,sleep_hours)

    #     if study_hours_per_day + social_media_hours + netflix_hours + sleep_hours > 24:
    #         st.warning("Total daily hours exceeded 24. Values were automatically adjusted.")

    #     pred = model.predict(data)
    #     pred = np.clip(pred, 0, 100)
    #     st.write(f"Predicted Exam Score: {pred[0]:.2f}")




