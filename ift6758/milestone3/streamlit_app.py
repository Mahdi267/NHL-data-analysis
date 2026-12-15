# Task 3 : the streamlit app

import streamlit as st
import pandas as pd
import numpy as np
from streamlit import cache_data

from game_ping import game_ping
from serving_client import ServingClient
from shot_map import shot_map

import socket
import subprocess
import sys
import time
from pathlib import Path

import os

#----- Claude generated code to start flask app when starting streamlit app ----
APP_DIR = Path("serving")

SERVING_URL = os.environ.get("SERVING_URL")

def is_running(port=8000):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0

@st.cache_resource
def start_server():
    if is_running():
        return None  # already started elsewhere

    process = subprocess.Popen(
        [sys.executable, "-m", "waitress", "--host=127.0.0.1", "--port=8000", "app:app"],
        cwd=APP_DIR,
    )

    for _ in range(60):  # wait up to about 30 seconds
        if is_running():
            return process
        if process.poll() is not None:
            raise RuntimeError("Flask server crashed, check the terminal or flask.log")
        time.sleep(0.5)

    process.terminate()
    raise RuntimeError("Flask server did not start in time")

if SERVING_URL is None:
    start_server()
    SERVING_URL = "http://127.0.0.1:8000"

#-------------- End of Claude generated code -----------------------------------

features = ['game_seconds', 'period', 'x_coord', 'y_coord', 'last_x_coord', 
            'last_y_coord', 'time_from_last', 'distance_from_last', 'rebound', 
            'change_angle', 'speed', 'shot_type', 'last_event_type']
server = ServingClient(base_url=SERVING_URL)

st.title('Hockey Visualisation App')

with st.sidebar:
    # choosing model
    workspace = st.selectbox('Workspace',('model')) # name of our registry
    model = st.selectbox('Model',('logreg-distance-angle','logreg-angle','logreg-distance'))
    version = st.selectbox('Version',('v0')) # only v0 for those models in our registry
    if st.button('Load model'):
        # get the model by calling app.py
        with st.spinner("Downloading model..."):
            response = server.download_registry_model(workspace,model,version)
            result = response

        if result.get("success"):
            st.success(result.get("message", "Model loaded"))
            st.session_state.last_event_id = -1
            st.session_state.shot_table = pd.DataFrame()
            st.session_state.game_id = 0
        else:
            st.error(result.get("message", "Download failed"))

# choosing game id:
game_id = st.text_input('Game ID')

# if st.session_state variables don't exist yet, initialize them
# initalizing the last event id at -1  (using st.session_state so that it stays the same when you ping it)
if 'last_event_id' not in st.session_state:
    st.session_state.last_event_id = -1
if 'shot_table' not in st.session_state:
    st.session_state.shot_table = pd.DataFrame()
if 'game_id' not in st.session_state:
    st.session_state.game_id = 0

# Ping game: update shots and info
if st.button('Ping game'):
    # if the game id changes, need to update the session_states
    if st. session_state.game_id != game_id:
        st.session_state.game_id = game_id
        st.session_state.last_event_id = -1
        st.session_state.shot_table = pd.DataFrame()

    info = game_ping(game_id, st.session_state.last_event_id)
    
    # An invalid ID caused app to crash. This avoids that retruning error code. 
    if not isinstance(info, dict):
        st.error(f"Game not found (code {info}). Check the Game ID.")
        st.stop()

    # Team names:
    st.header(
        "Game "
        + str(game_id)
        + ": "
        + info["home_team"]
        + " vs "
        + info["away_team"]
    )

    # Show period and time left in period
    st.write(
        "Period "
        + str(info["period"])
        + "    -   "
        + str(info["period_time"])
        + " left"
    )

    if not info['shots'].empty:

        st.session_state.last_event_id = info['last_event_id']  # updating the last event seen


        # giving info['shots'] a new name to make writing it faster
        new_shots = info['shots']

        # shot event name that is "[team name] [shot/goal]" and would be the first column of the table
        new_shots['event_name'] = np.where(new_shots['is_goal'], 'Goal', 'Shot on goal')
        new_shots['team_event'] = np.where(new_shots['attacker']=='home', info['home_team'] + " " + new_shots['event_name'], info['away_team'] + " " + new_shots['event_name'])

        # get the goal probability from the model and add it to info['shots']
        new_shots = server.predict(new_shots)

        # Adding the new shots to the table
        st.session_state.shot_table = pd.concat([st.session_state.shot_table, new_shots.copy()])

        # Cleaning the table
        columns = st.session_state.shot_table.columns.values.tolist()
        columns.remove('team_event')
        columns.remove('event_name')
        columns = np.concatenate((['team_event'], columns))
        st.session_state.shot_table = st.session_state.shot_table.loc[:, columns]

    # showing the expected goals for each team
    # calculate sum of expected goals (xG)
    home_team_xg = round(np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='home']['goal_proba']),1)
    away_team_xg = round(np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='away']['goal_proba']),1)

    # Actual goals
    home_team_actual = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='home']['is_goal'].astype(int))
    away_team_actual = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='away']['is_goal'].astype(int))

    left_column, right_column = st.columns(2)
    left_column.metric(info['home_team'] + " xG (actual)", str(home_team_xg) + " (" + str(home_team_actual) + ")", round(home_team_xg-home_team_actual,1))
    right_column.metric(info['away_team'] + " xG (actual)", str(away_team_xg) + " (" + str(away_team_actual) + ")", round(away_team_xg-away_team_actual,1))

    # Display of rink with shot map
    st.subheader("Shot map")
    st.write("Bonus : each pin is a shot, colored according to goal probability acording to model. "
             "LStars are goals. Home team always attacks right for tidier display. "
             " Hovering pins gives more deatils.")
    st.plotly_chart(shot_map(st.session_state.shot_table, info['home_team'], info['away_team']))

    st.subheader("Data used for predictions (and predictions)")

    # Note: removed the event labeling because it was not behaving properly when reloading page several times.
    # also, should the numbers be 1-n (increasing in increments of 1?)
    #index = st.session_state.shot_table.index
    #st.session_state.shot_table.index = ["Event " + str(x) for x in index]

    # showing the table of shot events. Hide info for shot map
    st.table(st.session_state.shot_table.drop(columns=["x_map", "y_map"], errors="ignore"))

