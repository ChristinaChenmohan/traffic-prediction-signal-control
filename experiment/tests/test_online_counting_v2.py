"""Causality and compatibility properties of prefix-vote confirmation."""

import unittest
import numpy as np
import pandas as pd
from experiment.online_counting import extract_track_events, visible_events
from experiment.online_counting_v2 import extract_candidate_events, events_for_rule


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.config = {"tracking_status": "TRACKING", "vehicle_class": "vehicle", "maximum_confirmation_gap_ms": 500,
                       "assumed_processing_latency_ms": 200, "rules": [
                           {"name": "A3", "points": 3, "minimum_run_ms": 0, "minimum_prefix_vehicle_share": 0.0},
                           {"name": "B5", "points": 5, "minimum_run_ms": 300, "minimum_prefix_vehicle_share": .75},
                           {"name": "B10", "points": 10, "minimum_run_ms": 800, "minimum_prefix_vehicle_share": .8}]}
        self.polygons = {arm: np.array([[i*10,0],[i*10+2,0],[i*10+2,2],[i*10,2]])
                         for i,arm in enumerate(("north","east","south","west"))}

    def points(self, classes):
        return pd.DataFrame({"object_id": 1, "timestamp_ms": np.arange(len(classes))*100+1000,
                             "object_class": classes, "tracking_status": "TRACKING", "lon_deg": 1., "lat_deg": 1.})

    def test_prefix_vote_rejects_short_vehicle_burst_after_other_class(self):
        frame = self.points(["pedestrian"]*10+["vehicle"]*5+["pedestrian"]*20)
        result = extract_candidate_events(frame,self.polygons,self.config)
        self.assertGreater(int(result.confirmed_at_ms_A3.iloc[0]),0)
        self.assertEqual(int(result.confirmed_at_ms_B5.iloc[0]),-1)

    def test_future_vote_cannot_confirm_an_earlier_prefix(self):
        frame=self.points(["pedestrian"]*10+["vehicle"]*50)
        full=extract_candidate_events(frame,self.polygons,self.config)
        for origin in (2200,3000,5000,6100):
            prefix=extract_candidate_events(frame.loc[frame.timestamp_ms+200<=origin],self.polygons,self.config)
            for rule in self.config["rules"]:
                name=rule["name"]
                pd.testing.assert_frame_equal(visible_events(events_for_rule(full,name),origin),visible_events(events_for_rule(prefix,name),origin),check_dtype=False)
        self.assertGreater(int(full.confirmed_at_ms_B10.iloc[0]),int(full.confirmed_at_ms_A3.iloc[0]))

    def test_a3_is_identical_to_original_counter(self):
        frame=self.points(["misc"]*2+["vehicle"]*5+["pedestrian"]*20)
        wide=extract_candidate_events(frame,self.polygons,self.config)
        old=extract_track_events(frame,self.polygons,{**self.config,"confirmation_vehicle_points":3})
        pd.testing.assert_frame_equal(visible_events(events_for_rule(wide,"A3"),100000),visible_events(old,100000))


if __name__=="__main__":
    unittest.main()
