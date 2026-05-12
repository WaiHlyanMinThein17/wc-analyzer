import logging
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# <<< Logging Setup
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)
# >>> Logging Setup

# 15+ per-90 features for clustering
CLUSTERING_FEATURES = [
    'xg_p90',
    'shots_p90',
    'shots_on_target_p90',
    'progressive_passes_p90',
    'key_passes_p90',
    'assists_p90',
    'tackles_p90',
    'tackles_won_p90',
    'interceptions_p90',
    'clearances_p90',
    'pressures_p90',
    'dribbles_completed_p90',
    'progressive_carries_p90',
    'passes_completed_p90',
    'through_balls_p90',
    'blocks_p90',
    'fouls_won_p90',
]

# Archetype names for each cluster
ARCHETYPE_NAMES = {
    0: 'Goal Threat',
    1: 'Deep-Lying Playmaker',
    2: 'Press Machine',
    3: 'Defensive Anchor',
    4: 'Creative Dribbler',
    5: 'Box-to-Box',
}

class PlayerAnalysis:
    def __init__(self, data_path: Path = Path('./data/cleaned_players.csv')):
        self.data_path = data_path
        self.df = None
        self.scaler = StandardScaler()
        self.kmeans = None
        self.pca = None
        self.features_scaled = None

    def load_data(self) -> pd.DataFrame:
        """Load and validate the cleaned player data."""
        logger.info(f"Loading data from {self.data_path}")
        self.df = pd.read_csv(self.data_path)
        logger.info(f"Loaded {len(self.df)} players with {len(self.df.columns)} features")

        # Validate features exist
        missing = [f for f in CLUSTERING_FEATURES if f not in self.df.columns]
        if missing:
            raise ValueError(f"Missing features: {missing}")

        return self.df

    def preprocess(self) -> np.ndarray:
        """Scale features for clustering."""
        logger.info(f"Preprocessing {len(CLUSTERING_FEATURES)} features...")
        X = self.df[CLUSTERING_FEATURES].fillna(0).values
        self.features_scaled = self.scaler.fit_transform(X)
        logger.info("Features scaled with StandardScaler")
        return self.features_scaled

    def find_optimal_clusters(self, max_k: int = 10) -> int:
        """Use elbow method + silhouette score to find optimal k."""
        logger.info("Finding optimal number of clusters...")
        inertias = []
        silhouette_scores = []
        k_range = range(2, max_k + 1)

        for k in k_range:
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(self.features_scaled)
            inertias.append(km.inertia_)
            silhouette_scores.append(silhouette_score(self.features_scaled, labels))
            logger.info(f"k={k}: inertia={km.inertia_:.1f}, "
                       f"silhouette={silhouette_scores[-1]:.3f}")

        # Plot elbow curve
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        ax1.plot(k_range, inertias, 'bo-')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method')

        ax2.plot(k_range, silhouette_scores, 'ro-')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Score')

        plt.tight_layout()
        plt.savefig('data/elbow_curve.png', dpi=150, bbox_inches='tight')
        logger.info("Saved elbow curve to data/elbow_curve.png")

        best_k = k_range[silhouette_scores.index(max(silhouette_scores))]
        logger.info(f"Optimal k by silhouette score: {best_k}")
        return best_k

    def cluster(self, n_clusters: int = 6) -> pd.DataFrame:
        """Perform K-Means clustering."""
        logger.info(f"Clustering players into {n_clusters} archetypes...")
        self.kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10,
            max_iter=300
        )
        self.df['cluster'] = self.kmeans.fit_predict(self.features_scaled)
        self.df['archetype'] = self.df['cluster'].map(ARCHETYPE_NAMES)

        # Log cluster sizes
        for cluster_id, name in ARCHETYPE_NAMES.items():
            count = len(self.df[self.df['cluster'] == cluster_id])
            logger.info(f"Cluster {cluster_id} ({name}): {count} players")

        return self.df

    def apply_pca(self) -> pd.DataFrame:
        """Reduce to 2D with PCA for visualization."""
        logger.info("Applying PCA for 2D visualization...")
        self.pca = PCA(n_components=2, random_state=42)
        pca_coords = self.pca.fit_transform(self.features_scaled)

        self.df['pca_x'] = pca_coords[:, 0]
        self.df['pca_y'] = pca_coords[:, 1]

        variance = self.pca.explained_variance_ratio_
        logger.info(f"PCA variance explained: "
                   f"PC1={variance[0]:.1%}, PC2={variance[1]:.1%}, "
                   f"Total={sum(variance):.1%}")

        return self.df

    def get_cluster_profiles(self) -> pd.DataFrame:
        """Calculate mean stats per cluster for radar charts."""
        logger.info("Calculating cluster profiles...")
        profiles = self.df.groupby('cluster')[CLUSTERING_FEATURES].mean().round(3)
        profiles['archetype'] = profiles.index.map(ARCHETYPE_NAMES)
        return profiles

    def save_results(self, output_path: Path = Path('./data')) -> None:
        """Save clustered data and profiles."""
        self.df.to_csv(output_path / 'players_clustered.csv', index=False)
        profiles = self.get_cluster_profiles()
        profiles.to_csv(output_path / 'cluster_profiles.csv')
        logger.info(f"Saved clustered data and profiles to {output_path}")

    def run(self, n_clusters: int = 6) -> pd.DataFrame:
        """Run the full analysis pipeline."""
        logger.info("Starting player analysis pipeline...")
        self.load_data()
        self.preprocess()
        self.cluster(n_clusters)
        self.apply_pca()
        self.save_results()
        logger.info("Analysis complete!")
        return self.df


# <<< Entry
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='WC 2022 Player Clustering Analysis'
    )
    parser.add_argument(
        '-k', '--clusters',
        type=int,
        default=6,
        help='Number of clusters (default: 6)'
    )
    parser.add_argument(
        '--find-optimal',
        action='store_true',
        help='Find optimal number of clusters using elbow method'
    )
    args = parser.parse_args()

    analysis = PlayerAnalysis()

    if args.find_optimal:
        analysis.load_data()
        analysis.preprocess()
        optimal_k = analysis.find_optimal_clusters()
        print(f"\nOptimal clusters: {optimal_k}")
    else:
        df = analysis.run(n_clusters=args.clusters)
        print(f"\nAnalysis complete!")
        print(f"Players per archetype:")
        print(df.groupby('archetype')['player_name'].count())
# >>> Entry