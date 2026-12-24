"""Group wholesale customers by what they buy: python segments.py"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture

DATA_PATH = Path(__file__).resolve().parent / "data" / "customers.csv"
PRODUCTS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicatessen"]
CHANNELS = {1: "Hotel, restaurant or cafe", 2: "Retail"}  # Known answer, never shown to the model
SEED = 32


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def find_outliers(log_spending):
    """Rows outside 1.5 x IQR in more than one product. One odd product is not enough to drop a customer."""
    q1, q3 = log_spending.quantile(0.25), log_spending.quantile(0.75)
    step = 1.5 * (q3 - q1)
    outside = (log_spending < q1 - step) | (log_spending > q3 + step)
    return log_spending.index[outside.sum(axis=1) > 1]


@dataclass
class Segmenter:
    """Log scale, then PCA to two dimensions, then a Gaussian mixture."""
    n_segments: int = 2

    def fit(self, spending):
        log_spending = np.log(spending[PRODUCTS])
        self.outliers_ = find_outliers(log_spending)
        kept = log_spending.drop(self.outliers_)
        self.pca_ = PCA(n_components=2).fit(kept)
        self.points_ = pd.DataFrame(self.pca_.transform(kept), index=kept.index, columns=["PC1", "PC2"])
        self.mixture_ = GaussianMixture(self.n_segments, random_state=SEED).fit(self.points_.values)
        # Order segments by typical grocery spending, so their numbers always mean the same thing
        grocery = self._centers()["Grocery"].values
        self.order_ = np.argsort(grocery)
        self.labels_ = pd.Series(self._label(self.points_.values), index=kept.index)
        self.silhouette_ = silhouette_score(self.points_.values, self.labels_)
        return self

    def _centers(self):
        return pd.DataFrame(np.exp(self.pca_.inverse_transform(self.mixture_.means_)), columns=PRODUCTS)

    def _label(self, points):
        return np.argsort(self.order_)[self.mixture_.predict(points)]

    def predict(self, spending):
        return self._label(self.pca_.transform(np.log(spending[PRODUCTS])))

    def typical_spending(self):
        """The spending at the centre of each segment."""
        return self._centers().iloc[self.order_].reset_index(drop=True)


def compare_sizes(spending, sizes=range(2, 7)):
    return pd.Series({n: Segmenter(n).fit(spending).silhouette_ for n in sizes}, name="silhouette")


def channel_agreement(data, segmenter):
    """Share of customers whose segment matches their real sales channel (two segments only)."""
    channel = data.loc[segmenter.labels_.index, "Channel"]
    return (segmenter.labels_ + 1 == channel).mean()


if __name__ == "__main__":
    customers = load_data()
    print(compare_sizes(customers).round(4).to_string(), "\n")
    best = Segmenter(2).fit(customers)
    print(best.typical_spending().round().astype(int).to_string(), "\n")
    print(f"Outliers removed: {list(best.outliers_)}")
    print(f"Variance kept by two components: {best.pca_.explained_variance_ratio_.sum():.1%}")
    print(f"Match with the real sales channel: {channel_agreement(customers, best):.1%}")
