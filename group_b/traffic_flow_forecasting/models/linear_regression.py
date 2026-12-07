from sklearn.linear_model import LinearRegression
from ..pipeline.common import standardized


def candidates(workers, continuous):
    return [({}, standardized(LinearRegression(), continuous))]
