"""Вычисление признаков для одной записи без доступа к меткам."""
import numpy as np
import pandas as pd

SITES = ['lw', 'lh', 'la', 'ra']
AXES = [f'{site}_{axis}' for site in SITES for axis in 'xyz']


def motion(values):
    """Добавляем модули, отклонения от 1 g и сравнения датчиков."""
    frame = pd.DataFrame(np.asarray(values), columns=AXES)
    vectors = np.asarray(values).reshape(-1, 4, 3)
    norms = np.linalg.norm(vectors, axis=2)
    for i, site in enumerate(SITES):
        frame[site + '_norm'] = norms[:, i]
        frame[site + '_dev'] = np.abs(norms[:, i] - 1)
    left, right = norms[:, 2], norms[:, 3]
    frame['ankle_diff'] = left - right
    frame['ankle_product'] = left * right
    frame['ankle_balance'] = (left - right) / (left + right + 1e-8)
    frame['ankle_peak'] = np.maximum(left, right)
    frame['mean_norm'] = norms.mean(axis=1)
    frame['spread'] = np.ptp(norms, axis=1)
    frame['log_motion'] = np.log1p(np.abs(norms - 1).sum(axis=1))
    frame['peak_band'] = np.digitize(frame['ankle_peak'], [1.0, 1.5, 2.0])
    return frame

from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationFilter(TransformerMixin, BaseEstimator):
    """Идём слева направо и храним первый из двух похожих столбцов."""
    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = X.corr().abs()
        self.kept_ = []
        for name in X:
            if not (corr.loc[name, self.kept_] > self.threshold).any():
                self.kept_.append(name)
        return self

    def transform(self, X):
        return X[self.kept_].copy()
