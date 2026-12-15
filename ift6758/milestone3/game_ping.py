# Code for Task 1 : the function that pings games (returns new shot events, and also updated game info)


import requests
import numpy as np

import pandas as pd

from ift6758.milestone2.src.data_engineering import add_shot_geometry


# uses pieces of code from milestone 1 and 2
def game_ping(game_id, last_event_id = -1):
    """
    Function that returns updated game info and new shot events
    :param game_id: id of the game to ping
    :param last_event_id: id of the last shot event seen by the caller : only return events after this id. -1 returns all shot events of the game
    :return: a dict that includes team names, current score, time left in period, etc, and a list of new shot events
    dict has keys 'homeTeam_name', 'awayTeam_name', 'home_score', 'away_score', 'period', 'period_time', 'last_event_id' and 'shots'.
    'shots' is a df of shot events which include features 'distance', 'angles', 'empty_net', 'attacker'
    """

    if last_event_id is None:
        last_event_id = -1

    # get play by play from NHL API
    response = requests.get(f"https://api-web.nhle.com/v1/gamecenter/{game_id}/play-by-play", timeout=30)

    # Change error message?
    if str(response.status_code) != "200":
                # A status_code other than 200 means it was unsuccessful,
                # return status_code immediately
                return response.status_code

    game = response.json()

    # creating the dict
    ping = {}

    # adding the game info:
    # Build the team names
    ping["home_team"] = game["homeTeam"]["placeName"]["default"] + " " + game["homeTeam"]["commonName"]["default"]
    ping["away_team"] = game["awayTeam"]["placeName"]["default"] + " " + game["awayTeam"]["commonName"]["default"]

    # adding the period and time left in period
    ping["period"] = game["periodDescriptor"]["number"]
    ping["period_time"] = game["clock"]["timeRemaining"]

    # normalizing the df
    df_data = pd.json_normalize(game, "plays",  ["id", "season", ["homeTeam", "id"], ["homeTeam", "abbrev"], ["awayTeam", "id"], ["awayTeam", "abbrev"]])

    # add the home score and away score to the ping dict (using the info from the last goal event)
    last_goal = (df_data[df_data["typeDescKey"].isin(["goal"])])
    # if no goals have been scored yet in the game
    if last_goal.shape[0] < 1:
        print("No goal found")
        ping["home_score"] = 0
        ping["away_score"] = 0
    else:
        ping["home_score"] = last_goal.iloc[-1]["details.homeScore"]
        ping["away_score"] = last_goal.iloc[-1]["details.awayScore"]

    # remove events that are not shots or goals AND after last_event_id
    shots = df_data[(df_data["typeDescKey"].isin(["goal", "shot-on-goal"])) & (df_data["eventId"] > last_event_id)].copy()
    """ Note : Despite event ids not being chronological according to the game clock, 
        I found no instance of shots occurring after another shot with a higher game id.
        And assuming that event ids are chronological according to input time, this shouldn't be an issue.
    """
    print(shots)

    # add the event_id of the last shot event treated as the new 'last_event_id'
    # first check that there has been at least one new shot event
    if shots.shape[0] < 1 :
        print("No new shot events found")
        ping['last_event_id'] = last_event_id
        ping['shots'] = pd.DataFrame()
        return ping
    else:
        ping['last_event_id'] = shots.iloc[-1]["eventId"]
    print("No2" + str(shots))

    # create event columns 'empty_net', 'is_goal', 'distance' and 'angle'
    # empty net:
    shots['empty_net'] = shots["details.goalieInNetId"].isna()
    print("No3" + str(shots))

    # which team the shot belongs to: 'home' or 'away'
    # this could also be a binary variable if prefered
    #print(df_data["homeTeam.id"][0])
    shots["attacker"] = np.where(shots["details.eventOwnerTeamId"] == df_data["homeTeam.id"][0], "home", "away")
    print("No4" + str(shots))

    # calling function that adds distance and angles
    # renaming columns because angles_will expects certain names
    shots = shots.rename(columns={
        "id": "game_id",
        "homeTeam.id": "homeTeam_id",
        "eventId": "event_id",
        "season": "season",
        "situationCode": "situation_code",
        "periodDescriptor.number": "period",
        "timeInPeriod": "time",
        "details.shootingPlayerId": "shooter_id",
        "details.scoringPlayerId": "scorer_id",
        "typeDescKey": "event_type",
        "details.xCoord": "x_coord",
        "details.yCoord": "y_coord",
        "details.goalieInNetId": "goalie_id",
        "details.shotType": "shot_type",
        "details.eventOwnerTeamId": "team_id",
        "shooterName": "player",
        "shooterLastName": "player_last_name",
        "goalieName": "goalie",
        "goalieLastName": "goalie_last_name"
    })
    shots = add_shot_geometry(shots.rename(columns={"homeTeam_id": "home_team_id","homeTeamDefendingSide": "home_defending_side",}))  # pour ne pas envoyer des radians, on va utiliser ca pour faire une map dans le streamlit
    # This section is only necessary for shot mapping display in streamlit
    # Team shoots on sameside on the display not to mix team shot
    direction = shots["home_defending_side"].map({"left": 1, "right": -1})
    shots["x_map"] = direction * shots["x_coord"]
    shots["y_map"] = direction * shots["y_coord"]
    print("No5" + str(shots))

    # adding is_goal
    shots["is_goal"] = (shots["event_type"] == "goal")

    # only keep wanted columns
    final_columns = [
        "distance",
        "angle",
        "empty_net",
        "is_goal",
        "attacker",
        "x_map",
        "y_map",
    ]

    ping["shots"] = shots[final_columns].copy()

    return ping


if __name__ == "__main__":

    # test
    current_game = 2026020465
    last_event = 835  # first period: 435
    ping = game_ping(current_game, last_event)
    print(ping)
