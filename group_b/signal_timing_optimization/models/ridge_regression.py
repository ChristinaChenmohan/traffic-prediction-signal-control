from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build():
    return make_pipeline(StandardScaler(), Ridge(alpha=2.0))


def add_interactions(result):
    result["north_south_turn_vs_green"] = (
        result.north_left + result.south_left
    ) * result.north_south_left
    result["east_west_turn_vs_green"] = (result.east_left + result.west_left) * result.east_west_left
    result["north_south_queue_vs_green"] = (
        result.queue_north + result.queue_south
    ) * result.north_straight_right
    result["east_west_queue_vs_green"] = (
        result.queue_east + result.queue_west
    ) * result.east_west_straight_right
