import streamlit as st
import pandas as pd
import joblib
import numpy as np

st.set_page_config(page_title="CoD Advanced Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv('Cod_cwl_data_clean.csv')

@st.cache_resource
def load_advanced():    
    model = joblib.load('advanced_model.pkl')
    encoders = joblib.load('encoders.pkl')
    return model, encoders['mode'], encoders['map'], encoders['weapon']

df = load_data()
model, le_mode, le_map, le_weapon = load_advanced()

st.title("CoD Advanced Dashboard")
st.caption("Logistic regression model (~74.5% accuracy) with mode/map/weapon effects")

# Left: Exploration | Right: Predict
col_left, col_right = st.columns([1,1])

with col_left:
    st.header("Past Performance")
    mode_f = st.multiselect("Mode", df['mode'].unique())
    map_f = st.multiselect("Map", df['map'].unique())
    team_f = st.multiselect("Team", df['team'].unique())
    
    if not mode_f: mode_f = df['mode'].unique()
    if not map_f: map_f = df['map'].unique()
    if not team_f: team_f = df['team'].unique()
    
    df_f = df[df['mode'].isin(mode_f) & df['map'].isin(map_f) & df['team'].isin(team_f)]
    
    st.metric("Players", len(df_f))
    st.dataframe(df_f.groupby(['team','win?']).size().unstack(fill_value=0))

with col_right:
    st.header("Predict Team Win Probability")
    st.info("Adjust team-average statistics, mode, map and weapon to estimate win probability.")
    
    mode_pred = st.selectbox("Game Mode", le_mode.classes_)
    map_pred = st.selectbox("Map", le_map.classes_)
    weapon_pred = st.selectbox("Fave Weapon", le_weapon.classes_)
    
    col1, col2 = st.columns(2)
    kills = col1.slider("Avg Kills", 0, 40, 15)
    deaths = col2.slider("Avg Deaths", 0, 40, 15)
    headshots = st.slider("Headshots %", 0, 50, 20)
    score = st.slider("Avg Score", 0, 200, 90)
    
    kd_diff = kills - deaths
    features = np.array([[
        kills, deaths, kd_diff, kills/deaths if deaths>0 else 0, score, 
        headshots, 1000,  # damage placeholder
        le_weapon.transform([weapon_pred])[0],
        le_mode.transform([mode_pred])[0],
        le_map.transform([map_pred])[0]
    ]])
    
    prob = model.predict_proba(features)[0][1] * 100
    st.metric("Win Probability", f"{prob:.1f}%")
    
    st.caption("Key effects: K/D (+1.98), Mode (-0.83), Weapon Choice (+0.04).")

st.markdown("---")
st.caption("Imran Fazal, Farhan Fazal | AI5175 | Dataset: Kaggle CoD World League 2017-2019")
