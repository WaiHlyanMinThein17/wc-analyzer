import os
import time
import logging
import argparse
import requests
import pandas as pd
from pathlib import Path

# <<< Logging Setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)
# >>> Logging Setup

# StatsBomb open data URLs - free official football data
BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
WC_2022_ID = 43  # StatsBomb competition ID for FIFA World Cup 2022

class PlayerDataPipeline:
    def __init__(self, data_dir: Path = Path('./data')):
        self.data_dir = data_dir
        self.data_dir.mkdir(exist_ok=True)
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': 'WC-Analyzer/1.0'})

    def fetch_json(self, url: str, retries: int = 3) -> dict | list:
        """Fetch JSON from URL with retry logic."""
        for attempt in range(retries):
            try:
                response = self.session.get(url, timeout=10)
                response.raise_for_status()
                return response.json()
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1}/{retries} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(2 ** attempt)  # exponential backoff
                else:
                    raise

    def get_wc_matches(self) -> list[dict]:
        """Fetch all WC 2022 matches."""
        logger.info("Fetching WC 2022 matches...")
        seasons_url = f"{BASE_URL}/competitions.json"
        competitions = self.fetch_json(seasons_url)

        wc_competitions = [
            c for c in competitions
            if c['competition_id'] == WC_2022_ID
        ]

        if not wc_competitions:
            raise ValueError("WC 2022 competition not found in StatsBomb data")

        season_id = wc_competitions[0]['season_id']
        matches_url = f"{BASE_URL}/matches/{WC_2022_ID}/{season_id}.json"
        matches = self.fetch_json(matches_url)
        logger.info(f"Found {len(matches)} matches")
        return matches, season_id

    def get_player_stats(self, matches: list, season_id: int) -> pd.DataFrame:
        """Extract player stats from all matches."""
        logger.info("Extracting player stats from matches...")
        player_stats = {}

        for i, match in enumerate(matches):
            match_id = match['match_id']
            logger.info(f"Processing match {i+1}/{len(matches)}: "
                       f"{match['home_team']['home_team_name']} vs "
                       f"{match['away_team']['away_team_name']}")

            try:
                events_url = f"{BASE_URL}/events/{match_id}.json"
                events = self.fetch_json(events_url)
                self._process_match_events(events, player_stats, match)
            except Exception as e:
                logger.error(f"Failed to process match {match_id}: {e}")
                continue

        return pd.DataFrame.from_dict(player_stats, orient='index')

    def _process_match_events(
        self, events: list, player_stats: dict, match: dict
    ) -> None:
        """Process events from a single match and aggregate player stats."""
        for event in events:
            player = event.get('player')
            if not player:
                continue

            player_id = player['id']
            if player_id not in player_stats:
                # Determine team and nation
                team_name = event.get('team', {}).get('name', 'Unknown')
                player_stats[player_id] = {
                    'player_id': player_id,
                    'player_name': player['name'],
                    'team': team_name,
                    'position': self._get_position(event),
                    'nation': team_name,
                    # Attacking
                    'goals': 0,
                    'shots': 0,
                    'shots_on_target': 0,
                    'xg': 0.0,
                    'assists': 0,
                    'key_passes': 0,
                    # Passing
                    'passes': 0,
                    'passes_completed': 0,
                    'progressive_passes': 0,
                    'through_balls': 0,
                    # Defensive
                    'tackles': 0,
                    'tackles_won': 0,
                    'interceptions': 0,
                    'clearances': 0,
                    'blocks': 0,
                    # Possession
                    'dribbles': 0,
                    'dribbles_completed': 0,
                    'ball_receipts': 0,
                    'carries': 0,
                    'progressive_carries': 0,
                    'pressures': 0,
                    'fouls_committed': 0,
                    'fouls_won': 0,
                    'minutes_played': 0,
                    'matches_played': 0,
                }

            self._aggregate_event(player_stats[player_id], event)

    def _get_position(self, event: dict) -> str:
        """Extract position from event."""
        position = event.get('position', {})
        if position:
            return position.get('name', 'Unknown')
        return 'Unknown'

    def _aggregate_event(self, stats: dict, event: dict) -> None:
        """Aggregate a single event into player stats."""
        event_type = event.get('type', {}).get('name', '')

        if event_type == 'Shot':
            shot = event.get('shot', {})
            stats['shots'] += 1
            stats['xg'] += shot.get('statsbomb_xg', 0.0)
            if shot.get('outcome', {}).get('name') == 'Goal':
                stats['goals'] += 1
            if shot.get('outcome', {}).get('name') in ['Goal', 'Saved']:
                stats['shots_on_target'] += 1

        elif event_type == 'Pass':
            pass_data = event.get('pass', {})
            stats['passes'] += 1
            if pass_data.get('outcome') is None:  # None = completed
                stats['passes_completed'] += 1
            if pass_data.get('technique', {}).get('name') == 'Through Ball':
                stats['through_balls'] += 1
            if pass_data.get('length', 0) > 25 and pass_data.get('outcome') is None:
                stats['progressive_passes'] += 1
            if pass_data.get('goal_assist'):
                stats['assists'] += 1
            if pass_data.get('shot_assist'):
                stats['key_passes'] += 1

        elif event_type == 'Duel':
            duel = event.get('duel', {})
            if duel.get('type', {}).get('name') == 'Tackle':
                stats['tackles'] += 1
                if duel.get('outcome', {}).get('name') in ['Won', 'Success']:
                    stats['tackles_won'] += 1

        elif event_type == 'Interception':
            stats['interceptions'] += 1

        elif event_type == 'Clearance':
            stats['clearances'] += 1

        elif event_type == 'Block':
            stats['blocks'] += 1

        elif event_type == 'Carry':
            carry = event.get('carry', {})
            stats['carries'] += 1
            end_loc = carry.get('end_location', [0, 0])
            start_loc = event.get('location', [0, 0])
            if end_loc[0] > start_loc[0] + 5:  # moving forward
                stats['progressive_carries'] += 1

        elif event_type == 'Dribble':
            stats['dribbles'] += 1
            if event.get('dribble', {}).get('outcome', {}).get('name') == 'Complete':
                stats['dribbles_completed'] += 1

        elif event_type == 'Ball Receipt*':
            stats['ball_receipts'] += 1

        elif event_type == 'Pressure':
            stats['pressures'] += 1

        elif event_type == 'Foul Committed':
            stats['fouls_committed'] += 1

        elif event_type == 'Foul Won':
            stats['fouls_won'] += 1

    def calculate_minutes(
        self, player_stats: dict, matches: list, season_id: int
    ) -> pd.DataFrame:
        """Add minutes played from lineups data."""
        logger.info("Calculating minutes played...")
        df = pd.DataFrame.from_dict(player_stats, orient='index') \
            if isinstance(player_stats, dict) else player_stats

        player_minutes = {}
        player_matches = {}

        for match in matches:
            match_id = match['match_id']
            try:
                lineups_url = f"{BASE_URL}/lineups/{match_id}.json"
                lineups = self.fetch_json(lineups_url)

                for team_lineup in lineups:
                    for player in team_lineup['lineup']:
                        pid = player['player_id']
                        if pid not in player_minutes:
                            player_minutes[pid] = 0
                            player_matches[pid] = 0

                        for position in player.get('positions', []):
                            from_period = position.get('from_period', 1)
                            to_period = position.get('to_period', 2)
                            from_time = position.get('start_reason', '')
                            to_time = position.get('end_reason', '')

                            # Estimate minutes
                            if from_period == 1 and to_period == 2:
                                player_minutes[pid] += 90
                            elif from_period == 1:
                                player_minutes[pid] += 45
                            else:
                                player_minutes[pid] += 45

                            player_matches[pid] += 1

            except Exception as e:
                logger.error(f"Failed to get lineups for match {match_id}: {e}")
                continue

        df['minutes_played'] = df['player_id'].map(
            lambda x: player_minutes.get(x, 90)
        )
        df['matches_played'] = df['player_id'].map(
            lambda x: player_matches.get(x, 1)
        )
        return df

    def calculate_per90(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate per-90 minute stats."""
        logger.info("Calculating per-90 metrics...")
        per90_cols = [
            'goals', 'shots', 'shots_on_target', 'xg',
            'assists', 'key_passes', 'passes', 'passes_completed',
            'progressive_passes', 'through_balls', 'tackles',
            'tackles_won', 'interceptions', 'clearances', 'blocks',
            'dribbles', 'dribbles_completed', 'carries',
            'progressive_carries', 'pressures', 'fouls_committed', 'fouls_won'
        ]

        minutes = df['minutes_played'].clip(lower=1)
        for col in per90_cols:
            if col in df.columns:
                df[f'{col}_p90'] = (df[col] / minutes * 90).round(3)

        return df

    def clean_data(self, df: pd.DataFrame, min_minutes: int = 90) -> pd.DataFrame:
        """Clean and filter the dataset."""
        logger.info(f"Cleaning data... Shape before: {df.shape}")

        # Filter players with minimum minutes
        df = df[df['minutes_played'] >= min_minutes].copy()

        # Fill missing values
        df = df.fillna(0)

        # Fix position — keep only first position listed
        df['position'] = df['position'].apply(
            lambda x: x.split(',')[0].strip() if isinstance(x, str) else 'Unknown'
        )

        logger.info(f"Shape after cleaning: {df.shape}")
        return df

    def run(self, min_minutes: int = 90) -> pd.DataFrame:
        """Run the full pipeline."""
        logger.info("Starting WC 2022 data pipeline...")

        matches, season_id = self.get_wc_matches()
        df = self.get_player_stats(matches, season_id)
        df = self.calculate_minutes(df, matches, season_id)
        df = self.calculate_per90(df)
        df = self.clean_data(df, min_minutes)

        output_path = self.data_dir / 'cleaned_players.csv'
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(df)} players to {output_path}")

        return df


# <<< Entry
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='WC 2022 Player Data Pipeline'
    )
    parser.add_argument(
        '-m', '--min-minutes',
        type=int,
        default=90,
        help='Minimum minutes played filter (default: 90)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default='./data',
        help='Output directory (default: ./data)'
    )
    args = parser.parse_args()

    pipeline = PlayerDataPipeline(data_dir=Path(args.output))
    df = pipeline.run(min_minutes=args.min_minutes)
    print(f"\nPipeline complete! {len(df)} players processed.")
    print(f"Columns: {list(df.columns)}")
# >>> Entry