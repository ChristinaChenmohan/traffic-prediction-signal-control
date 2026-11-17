"""Prefix-only counting and occupied-observation coverage proxies."""

import numpy as np
import pandas as pd

from experiment.online_counting import count_asof, count_index
from .common import ARMS, BIN_MS, COUNTS, LAGS, require


class CoverageIndex:
    """Query coverage without scanning millions of cycles for every origin.

    Cycles are selected-track timestamps, not detector heartbeat logs. A right
    boundary may use an already received subsequent cycle; otherwise its age
    is measured against that boundary. No not-yet-received cycle is consulted.
    """

    def __init__(self, cycles, latency_ms=200, max_gap_ms=1000):
        values = np.asarray(cycles)
        require(values.ndim == 1 and np.isfinite(values).all() and (values == np.floor(values)).all(),
                "Cycles must be finite integer millisecond observations")
        require(latency_ms >= 0 and max_gap_ms > 0, "Invalid coverage latency/gap")
        self.cycles = np.unique(values.astype(np.int64))
        self.latency = latency_ms
        self.gap = max_gap_ms
        gaps = np.diff(self.cycles)
        self.bad_left = self.cycles[:-1][gaps > max_gap_ms]
        self.bad_right = self.cycles[1:][gaps > max_gap_ms]

    def query(self, start, end, origin):
        require(start < end <= origin, "History must end no later than its origin")
        c = self.cycles
        received = int(np.searchsorted(c, origin - self.latency, side="right"))
        left = int(np.searchsorted(c, start, side="left"))
        right = min(received, int(np.searchsorted(c, end, side="left")))
        if received == 0 or right <= left:
            return False, "no_received_observation", 0
        # Require a received observation at/before the start (no unknown head).
        before = min(received, int(np.searchsorted(c, start, side="right"))) - 1
        if before < 0:
            return False, "left_context_missing", right - left
        # Received gap pairs with positive overlap with this history bucket.
        a = int(np.searchsorted(self.bad_right, start, side="right"))
        b = min(int(np.searchsorted(self.bad_left, end, side="left")),
                int(np.searchsorted(self.bad_right, origin - self.latency, side="right")))
        if b > a:
            return False, "observed_gap_gt_1s", right - left
        # If no received observation brackets the end, only bounded age is known.
        if c[received - 1] < end and end - c[received - 1] > self.gap:
            return False, "right_observation_stale", right - left
        if c[left] - c[before] > self.gap:
            return False, "left_observation_stale", right - left
        return True, "occupied_cycle_proxy_ok", right - left


def build_history(events, cycles, origins, config=None):
    """Return raw 16-count snapshots and origin-time audit; no target inputs."""
    config = config or {"assumed_processing_latency_ms": 200, "coverage_max_gap_ms": 1000}
    require(config["assumed_processing_latency_ms"] == 200 and config["coverage_max_gap_ms"] == 1000,
            "Expected frozen 200ms archive latency and 1s coverage proxy")
    origins = pd.DatetimeIndex(origins)
    require(origins.tz is not None and origins.is_unique and origins.is_monotonic_increasing,
            "Origins must be unique, ordered and timezone-aware")
    require((origins.as_unit("ns").asi8 % 900000000000 == 0).all(), "Origins must follow the UTC 15-minute grid")
    required = ["object_id", "arm", "event_time_ms", "confirmed_at_ms", "available_at_ms"]
    require(all(c in events for c in required) and events.object_id.notna().all()
            and not events.object_id.duplicated().any(), "Events require known unique IDs and explicit timing fields")
    confirmed = events.loc[events.confirmed_at_ms.ge(0)]
    times = confirmed[["event_time_ms", "confirmed_at_ms", "available_at_ms"]].to_numpy(float)
    require(np.isfinite(times).all() and (times == np.floor(times)).all() and (confirmed.event_time_ms.ge(0) & confirmed.confirmed_at_ms.ge(confirmed.event_time_ms)
            & confirmed.available_at_ms.ge(confirmed.confirmed_at_ms) & confirmed.arm.isin(ARMS)).all(), "Unknown/invalid event availability")
    lookup = count_index(events)
    coverage = cycles if isinstance(cycles, CoverageIndex) else CoverageIndex(
        cycles, config["assumed_processing_latency_ms"], config["coverage_max_gap_ms"])
    require(coverage.latency == config["assumed_processing_latency_ms"] and coverage.gap == config["coverage_max_gap_ms"],
            "Coverage index does not use the frozen latency/gap")
    values, audits = [], []
    for origin in origins.as_unit("ms").asi8:
        row, valid, reasons, max_used, observed = [], True, [], -1, []
        for lag in LAGS:
            start = int(origin - lag * 60000)
            ok, reason, n = coverage.query(start, start + BIN_MS, int(origin))
            valid &= ok
            observed.append(n)
            if not ok:
                reasons.append(f"past_{lag}m:{reason}")
            for arm in ARMS:
                row.append(count_asof(lookup, start, arm, origin) if ok else np.nan)
                times = lookup.get((start, arm), np.array([], dtype=np.int64))
                visible = np.searchsorted(times, origin, side="right")
                if visible and ok:
                    max_used = max(max_used, int(times[visible - 1]))
        require(max_used <= origin, "Future event consumed")
        values.append(row)
        audits.append({"history_proxy_eligible_at_t": bool(valid), "history_reason": ";".join(reasons),
                       "max_available_at_ms_used": max_used,
                       **{f"past_{lag}m_received_cycles": n for lag, n in zip(LAGS, observed)}})
    return pd.DataFrame(values, index=origins, columns=COUNTS), pd.DataFrame(audits, index=origins)
