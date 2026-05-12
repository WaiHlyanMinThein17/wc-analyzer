import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, dash_table
from pathlib import Path

# <<< Data Loading
df = pd.read_csv('data/players_clustered.csv')
profiles = pd.read_csv('data/cluster_profiles.csv')

CLUSTERING_FEATURES = [
    'xg_p90', 'shots_p90', 'shots_on_target_p90',
    'progressive_passes_p90', 'key_passes_p90', 'assists_p90',
    'tackles_p90', 'tackles_won_p90', 'interceptions_p90',
    'clearances_p90', 'pressures_p90', 'dribbles_completed_p90',
    'progressive_carries_p90', 'passes_completed_p90',
    'through_balls_p90', 'blocks_p90', 'fouls_won_p90',
]

ARCHETYPE_COLORS = {
    'Goal Threat': '#e95420',
    'Deep-Lying Playmaker': '#4ade80',
    'Press Machine': '#60a5fa',
    'Defensive Anchor': '#f59e0b',
    'Creative Dribbler': '#c084fc',
    'Box-to-Box': '#f472b6',
}
# >>> Data Loading

app = Dash(__name__)
app.title = "WC 2022 Player Style Analyzer"

# <<< Layout
app.layout = html.Div(style={
    'backgroundColor': '#0d0d0d',
    'minHeight': '100vh',
    'fontFamily': 'JetBrains Mono, monospace',
    'color': '#e8e8e8',
    'padding': '24px',
}, children=[

    # Header
    html.Div([
        html.P("~/wc-2022-analyzer", style={'color': '#e95420', 'fontSize': '13px', 'margin': '0'}),
        html.H1("World Cup 2022 Player Style Analyzer",
                style={'fontSize': '28px', 'fontWeight': 'bold', 'margin': '8px 0'}),
        html.P("K-Means clustering of 613 players into 6 playing-style archetypes using StatsBomb event data",
               style={'color': '#666', 'fontSize': '13px'}),
    ], style={'marginBottom': '32px', 'borderBottom': '1px solid #222', 'paddingBottom': '16px'}),

    # Filters Row
    html.Div([
        html.Div([
            html.Label("// nation", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '6px'}),
            dcc.Dropdown(
                id='nation-filter',
                options=[{'label': 'All Nations', 'value': 'All'}] +
                        [{'label': n, 'value': n} for n in sorted(df['nation'].unique())],
                value='All',
                style={'backgroundColor': '#161616', 'color': '#000', 'border': '1px solid #333'},
            ),
        ], style={'flex': '1', 'marginRight': '16px'}),

        html.Div([
            html.Label("// position", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '6px'}),
            dcc.Dropdown(
                id='position-filter',
                options=[{'label': 'All Positions', 'value': 'All'}] +
                        [{'label': p, 'value': p} for p in sorted(df['position'].unique())],
                value='All',
                style={'backgroundColor': '#161616', 'color': '#000', 'border': '1px solid #333'},
            ),
        ], style={'flex': '1', 'marginRight': '16px'}),

        html.Div([
            html.Label("// archetype", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '6px'}),
            dcc.Dropdown(
                id='archetype-filter',
                options=[{'label': 'All Archetypes', 'value': 'All'}] +
                        [{'label': a, 'value': a} for a in sorted(df['archetype'].unique())],
                value='All',
                style={'backgroundColor': '#161616', 'color': '#000', 'border': '1px solid #333'},
            ),
        ], style={'flex': '1'}),
    ], style={'display': 'flex', 'marginBottom': '32px'}),

    # PCA Scatter + Radar Row
    html.Div([
        # PCA Scatter
        html.Div([
            html.P("// pca cluster map", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '8px'}),
            dcc.Graph(id='pca-scatter', style={'height': '500px'}),
        ], style={'flex': '3', 'marginRight': '16px', 'backgroundColor': '#111',
                  'border': '1px solid #222', 'padding': '16px'}),

        # Radar Chart
        html.Div([
            html.P("// archetype radar", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '8px'}),
            dcc.Dropdown(
                id='radar-archetype',
                options=[{'label': a, 'value': a} for a in sorted(df['archetype'].unique())],
                value='Goal Threat',
                style={'backgroundColor': '#161616', 'color': '#000',
                       'border': '1px solid #333', 'marginBottom': '8px'},
            ),
            dcc.Graph(id='radar-chart', style={'height': '440px'}),
        ], style={'flex': '2', 'backgroundColor': '#111',
                  'border': '1px solid #222', 'padding': '16px'}),
    ], style={'display': 'flex', 'marginBottom': '24px'}),

    # Player Table
    html.Div([
        html.P("// player list", style={'color': '#e95420', 'fontSize': '11px', 'marginBottom': '8px'}),
        dash_table.DataTable(
            id='player-table',
            columns=[
                {'name': 'Player', 'id': 'player_name'},
                {'name': 'Nation', 'id': 'nation'},
                {'name': 'Position', 'id': 'position'},
                {'name': 'Archetype', 'id': 'archetype'},
                {'name': 'xG/90', 'id': 'xg_p90'},
                {'name': 'Prog Pass/90', 'id': 'progressive_passes_p90'},
                {'name': 'Tackles/90', 'id': 'tackles_p90'},
                {'name': 'Pressures/90', 'id': 'pressures_p90'},
                {'name': 'Minutes', 'id': 'minutes_played'},
            ],
            style_table={'overflowX': 'auto'},
            style_cell={
                'backgroundColor': '#111',
                'color': '#e8e8e8',
                'border': '1px solid #222',
                'fontSize': '12px',
                'padding': '8px',
                'fontFamily': 'JetBrains Mono, monospace',
            },
            style_header={
                'backgroundColor': '#161616',
                'color': '#e95420',
                'fontWeight': 'bold',
                'border': '1px solid #333',
            },
            style_data_conditional=[{
                'if': {'row_index': 'odd'},
                'backgroundColor': '#0d0d0d',
            }],
            page_size=15,
            sort_action='native',
            filter_action='native',
        ),
    ], style={'backgroundColor': '#111', 'border': '1px solid #222', 'padding': '16px'}),

    # Footer
    html.P("Built with StatsBomb open data · K-Means + PCA · Dash + Plotly",
           style={'color': '#333', 'fontSize': '11px', 'textAlign': 'center', 'marginTop': '24px'}),
])
# >>> Layout

# <<< Callbacks
@app.callback(
    [Output('pca-scatter', 'figure'),
     Output('player-table', 'data')],
    [Input('nation-filter', 'value'),
     Input('position-filter', 'value'),
     Input('archetype-filter', 'value')]
)
def update_scatter_and_table(nation, position, archetype):
    filtered = df.copy()
    if nation != 'All':
        filtered = filtered[filtered['nation'] == nation]
    if position != 'All':
        filtered = filtered[filtered['position'] == position]
    if archetype != 'All':
        filtered = filtered[filtered['archetype'] == archetype]

    fig = px.scatter(
        filtered,
        x='pca_x', y='pca_y',
        color='archetype',
        color_discrete_map=ARCHETYPE_COLORS,
        hover_name='player_name',
        hover_data={
            'nation': True,
            'position': True,
            'archetype': True,
            'xg_p90': ':.3f',
            'pca_x': False,
            'pca_y': False,
        },
        title=f'Player Style Clusters ({len(filtered)} players)',
    )
    fig.update_layout(
        paper_bgcolor='#111',
        plot_bgcolor='#0d0d0d',
        font_color='#e8e8e8',
        legend_title_text='Archetype',
        xaxis=dict(gridcolor='#222', title='PC1'),
        yaxis=dict(gridcolor='#222', title='PC2'),
    )

    table_cols = ['player_name', 'nation', 'position', 'archetype',
                  'xg_p90', 'progressive_passes_p90', 'tackles_p90',
                  'pressures_p90', 'minutes_played']
    return fig, filtered[table_cols].round(3).to_dict('records')


@app.callback(
    Output('radar-chart', 'figure'),
    Input('radar-archetype', 'value')
)
def update_radar(archetype):
    radar_features = [
        'xg_p90', 'shots_p90', 'progressive_passes_p90',
        'tackles_p90', 'interceptions_p90', 'pressures_p90',
        'dribbles_completed_p90', 'progressive_carries_p90',
    ]
    labels = [
        'xG', 'Shots', 'Prog Pass',
        'Tackles', 'Interceptions', 'Pressures',
        'Dribbles', 'Prog Carries',
    ]

    archetype_data = df[df['archetype'] == archetype][radar_features].mean()
    all_data = df[radar_features].mean()

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=archetype_data.values.tolist() + [archetype_data.values[0]],
        theta=labels + [labels[0]],
        fill='toself',
        name=archetype,
        line_color=ARCHETYPE_COLORS.get(archetype, '#e95420'),
        fillcolor=ARCHETYPE_COLORS.get(archetype, '#e95420'),
        opacity=0.6,
    ))

    fig.add_trace(go.Scatterpolar(
        r=all_data.values.tolist() + [all_data.values[0]],
        theta=labels + [labels[0]],
        fill='toself',
        name='Average',
        line_color='#555',
        fillcolor='#555',
        opacity=0.3,
    ))

    fig.update_layout(
        polar=dict(
            bgcolor='#0d0d0d',
            radialaxis=dict(visible=True, gridcolor='#333', color='#666'),
            angularaxis=dict(gridcolor='#333', color='#e8e8e8'),
        ),
        paper_bgcolor='#111',
        font_color='#e8e8e8',
        showlegend=True,
        legend=dict(bgcolor='#111'),
        margin=dict(l=40, r=40, t=40, b=40),
    )
    return fig
# >>> Callbacks

server = app.server

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8050)