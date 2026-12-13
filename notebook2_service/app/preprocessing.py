import json
from pathlib import Path
import numpy as np

FEATURE_ORDER = ["fund_return_2017", "fund_return_2018", "fund_return_2019"]


class FundPreprocessor:
    VERSION = "fund-preprocessing-v1"

    def __init__(self, settings):
        self.settings = settings
        self.feature_order = settings["features"]
        self.medians = np.asarray(settings["medians"], dtype=float)
        self.means = np.asarray(settings["means"], dtype=float)
        self.scales = np.asarray(settings["scales"], dtype=float)
        if self.feature_order != FEATURE_ORDER:
            raise ValueError("Incorrect feature order")
        for values in [self.medians, self.means, self.scales]:
            if values.shape != (3,) or not np.isfinite(values).all():
                raise ValueError("Invalid preprocessing settings")
        if (self.scales <= 0).any():
            raise ValueError("Scales must be positive")

    def transform(self, records):
        # None (JSON null) becomes NaN when converted to a float array.
        X = np.asarray([[row[f] for f in self.feature_order] for row in records], dtype=float)
        X = np.where(np.isnan(X), self.medians, X)
        X = ((X - self.means) / self.scales).astype(np.float32)
        if not np.isfinite(X).all():
            raise ValueError("Invalid input after preprocessing")
        return X

    def save(self, path):
        Path(path).write_text(json.dumps(self.settings, indent=4))

    @classmethod
    def load(cls, path):
        settings = json.loads(Path(path).read_text())
        if settings.get("version") != cls.VERSION:
            raise ValueError("Incorrect preprocessing version")
        return cls(settings)
