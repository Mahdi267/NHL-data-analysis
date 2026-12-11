# Task 3 : the streamlit app

import streamlit as st
import pandas as pd
import numpy as np
from streamlit import cache_data

from game_ping import game_ping


st.title('Hockey Visualisation App')

with st.sidebar:
    # choosing model
    # Todo: could be changed to use selectbox instead
    workspace = st.selectbox('Workspace',('Workspace1','Workspace2'))
    model = st.selectbox('Model',('Model1','Model2'))
    version = st.selectbox('Version',('Version1','Version2'))
    if st.button('Load model'):
        # Todo: get the model by calling app.py
        # do any model specific pretreatment if necessary?
        pass

# choosing game id:
game_id = st.text_input('Game ID')

# if st.session_state variables dont exist yet, initialize them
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

    info = game_ping(game_id, st.session_state.last_event_id )

    st.session_state.last_event_id = info['last_event_id']  # updating the last event seen

    # for debugging
    #info

    # Team names:
    st.header("Game " + str(game_id) + ": " + info['home_team'] + " vs " + info['away_team'])

    # Show period and time left in period
    st.write("Period " + str(info['period']) + "    -   " + str(info['period_time']) + " left")

    # giving info['shots'] a new name to make writing it faster
    new_shots = info['shots']

    # Trying to create a shot event name that is "[team name] [shot/goal]" and would be the first column of the table
    #new_shots['event'] = np.where(new_shots['attacker']=='home', info['home_team'], info['away_team'])
    new_shots['event_name'] = np.where(new_shots['is_goal'], 'Goal', 'Shot on goal')
    new_shots['event'] = np.where(new_shots['attacker']=='home', info['home_team'] + " " + new_shots['event_name'], info['away_team'] + " " + new_shots['event_name'])

    # TODO: get the goal probability from the model and add it to info['shots']
    new_shots['xgoal'] = new_shots["is_goal"].astype(int)  # replace by correct values

    # Adding the new shots to the table
    st.session_state.shot_table = pd.concat([st.session_state.shot_table, new_shots.copy()])
    #st.session_state.shot_table = new_shots.copy()

    # showing the expected goals for each team
    # TODO: calculate sum of expected goals (xG)
    home_team_xg = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='home']['xgoal'])
    away_team_xg = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='away']['xgoal'])

    # Actual goals
    home_team_actual = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='home']['is_goal'].astype(int))
    away_team_actual = np.sum(st.session_state.shot_table[st.session_state.shot_table["attacker"]=='away']['is_goal'].astype(int))

    left_column, right_column = st.columns(2)
    left_column.metric(info['home_team'] + " xG (actual)", str(home_team_xg) + " (" + str(home_team_actual) + ")", home_team_xg-home_team_actual)
    right_column.metric(info['away_team'] + " xG (actual)", str(away_team_xg) + " (" + str(away_team_actual) + ")", away_team_xg-away_team_actual)

    st.subheader("Data used for predictions (and predictions)")

    # showing the table of shot events
    columns = info['shots'].columns.values
    columns = np.delete(columns,[len(columns)-2,len(columns)-3])
    columns = np.concatenate((['event'],columns))
    info['shots'] = info['shots'].loc[:,columns]

    index = info['shots'].index
    info['shots'].index = ["Event " + str(x) for x in index]

    st.table(info['shots'])

    #st.table(st.session_state.shot_table)


#last_event_id = info['last_event_id']


# 2026020465