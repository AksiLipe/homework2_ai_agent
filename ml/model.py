from functools import lru_cache

from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression


@lru_cache(maxsize=1)
def get_model() -> LogisticRegression:
    """Train once and cache the model for API requests."""
    dataset = load_iris()
    x = dataset.data
    y = dataset.target

    model = LogisticRegression(max_iter=400)
    model.fit(x, y)
    return model


def get_target_names() -> list[str]:
    dataset = load_iris()
    return dataset.target_names.tolist()
