from sklearn.linear_model import LinearRegression
from ..training.data_and_metrics import standardized


def candidates(workers, continuous):
    return [({}, standardized(LinearRegression(), continuous))]
