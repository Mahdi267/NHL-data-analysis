import plotly.graph_objects as go


# derived from shot_maps.ipynb of milestone 1, which is derived from demo
def draw_rink(fig):
    fig.add_shape(type="rect", x0=-100, x1=100, y0=-42.5, y1=42.5, line_color="#7f95aa")
    for x, colour in [(-89, "#9bc2e6"), (-25, "#9bc2e6"), (0, "#e6a0a0"), (25, "#9bc2e6"), (89, "#9bc2e6")]:
        fig.add_vline(x=x, line_color=colour)
    fig.update_xaxes(range=[-103, 103], title="x (ft)", constrain="domain")
    fig.update_yaxes(range=[-46, 46], title="y (ft)", scaleanchor="x", scaleratio=1)
    fig.update_layout(template="plotly_white", height=460, margin=dict(l=55, r=25, t=55, b=50))
    return fig

# CODE TAKEN FROM PLOTLY DEMO and optimized with the help of Claude for tidier display than milestone 1
def shot_map(shots, home_team, away_team):
    fig = draw_rink(go.Figure())
    for is_goal, name, symbol, size in [(False, "Shot", "circle", 10), (True, "Goal", "star", 18)]:
        df = shots[shots["is_goal"] == is_goal]
        # Modified from heatmap to scatter cause less shot
        fig.add_trace(go.Scatter(
            x=df["x_map"], y=df["y_map"], mode="markers", name=name,
            text=df["team_event"], customdata=df["goal_proba"],
            # Gives the ability to show more deatil by overring over the point
            hovertemplate="%{text}<br>Goal prob : %{customdata:.1%}<extra></extra>",
            marker=dict(symbol=symbol, size=size, color=df["goal_proba"],
                        coloraxis="coloraxis", line=dict(width=1, color="black")),
        ))
    # Modified so each team has one side and shots are mirrored from original if from opposite sides.
    fig.update_layout(
        title=f"← {away_team} attacking   |   {home_team} attacking →",
        # Color range to display probability as color opacity
        coloraxis=dict(colorscale="Reds", cmin=0, cmax=0.4,
                       colorbar=dict(title="P(goal)", tickformat=".0%")),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig