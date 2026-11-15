# SIT-PET -- Dataset Schema

This document describes the logical structure, entities, attributes, and relations of the **Salzburg Intersection Trajectory and PET Interactions Dataset (SIT-PET)**. All tables are provided as **comma-separated CSV files compressed with gzip (`.csv.gz`)**.

------------------------------------------------------------------------

## Global Conventions

### Time

-   All timestamps are stored as **integer milliseconds since the Unix epoch** (`1970-01-01 00:00:00 UTC`).
-   Time zone is **always UTC**.
-   No local-time or formatted timestamp strings are stored in the data files.

### Coordinates

-   Trajectory coordinates are provided in **WGS84** (longitude / latitude, degrees).
-   Conflict point coordinates are provided in **WGS84** (longitude / latitude, degrees).

### Missing Values

-   Missing values are encoded as **empty fields** in CSV.
-   No sentinel values (e.g. -999) are used.

### Ordering

-   Tables are written in a deterministic order to improve compression and usability.
-   Ordering is documented per table below.

------------------------------------------------------------------------

## Table Overview

**Note:** On Zenodo, files are distributed as ZIP archives. The table below shows the logical structure after extraction.

**Core data tables:**

- **Tracks** → `tracks/tracks_YYYY-MM-DD.csv.gz` (distributed as monthly ZIP files: `tracks_2025_01.zip` ... `tracks_2025_06.zip`)
- **PET events** → `pet_events/pet_events.csv.gz`
- **Objects** → `objects/objects.csv.gz`
- **Scenarios** → `scenarios/scenarios.csv`
- **Signal States** → `signals/signal_states.csv.gz`
- **Scenario-Signal Mapping** → `signals/scenario_signal_mapping.csv.gz`
- **Signal Locations** → `signals/signal_locations.csv.gz`

**Auxiliary files and figures:**

- **Movement relations** → `auxiliary/movement_relation_geofences.geojson` (GeoJSON format, geofences used for movement classification) visualised in `figures/sgn_grp_relation_zones.png`
- **Track filtering** →`auxiliary/track_selection_polygon.geojson`(GeoJSON format, geofence used for track selection) visualised in `figures/intersection_layout.png` 

------------------------------------------------------------------------

## 1. Tracks

**Logical table:** `tracks` 
**Granularity:** one row per object per timestamp 
**Partitioning:** one file per day
**Row order:** `object_id`, `timestamp_ms`

### Description

The tracks table contains time-ordered trajectory points of individual road users as detected by a multi-object tracking (MOT) system.

### Columns

**Column** → **Type; Description**

`object_id` → int; Identifier of the tracked object  
`timestamp_ms` → int; Timestamp in milliseconds since Unix epoch (UTC)  
`det_points_count` → int; Number of LiDAR points associated with the object (detection quality indicator)  
`lon_deg` → float; Object position - Longitude (WGS84, degrees)  
`lat_deg` → float; Object position - Latitude (WGS84, degrees)  
`heading_deg` → float; Object heading (degrees clockwise from North)  
`speed_ms` → float; Object speed (meters per second)  
`length_m` → float; Object length (meters)  
`width_m` → float; Object width (meters)  
`height_m` → float; Object height (meters)  
`tracking_status` → string; Object tracking status reported by the MOT system (see Notes below)  
`object_class` → string; Object class as reported by the MOT system (vehicle, two-wheeler, pedestrian, misc)

### Notes

-   Object class and object dimensions may vary within a trajectory due to the live-characteristic of the MOT system.
-   Daily partitioning is based on the first timestamp of a trajectory. Therefore, a file can contain tracking data from the (beginning of) the next day.
- `tracking_status`: VALIDATING = Checking validity in the early stage of tracking; INVALIDATING = Short term prediction when tracking is lost in VALIDATING status; TRACKING = Stable tracking (recommended value to use for tracking, ignore the rest); DRIFTING = Short term prediction when tracking is lost in TRACKING status

------------------------------------------------------------------------

## 2. Scenarios

**Logical table:** `scenarios`  
**Granularity:** one row per predefined PET scenario  
**Row order:** `scenario_id`

### Description

The scenarios table defines eight **predefined interaction scenarios** for which Post-Encroachment Time (PET) was computed.  
Each scenario represents a specific **combination of two road user movements** (encroaching and priority) at the intersection.

PET values are only provided for the scenarios listed in this table. No PET computation is performed outside these predefined scenarios.

The table serves as a **lookup and documentation table** that makes the semantic meaning of `scenario_id` values in the `pet_events` table explicit.


### Columns

**Column** → **Type; Description**

`scenario_id` → string; Unique identifier of the PET scenario  
`encroaching_movement_category` → string; Movement category of the encroaching road user  
`encroaching_conflict_leg` → string; Logical intersection leg associated with the encroaching movement  
`encroaching_turning_movement` → string; Turning movement of the encroaching road user (empty if not applicable)  
`priority_movement_category` → string; Movement category of the priority road user  
`priority_conflict_leg` → string; Logical intersection leg associated with the priority movement  
`priority_turning_movement` → string; Turning movement of the priority road user (empty if not applicable)  
`description` → string; Human-readable description of the scenario


### Notes

- The table contains a **fixed and small number of scenarios** (eight in the published dataset).
- Scenarios describe **interaction geometries**, not safety relevance.
- Logical intersection legs (e.g. `north`, `east`, `south`, `west`) are **symbolic identifiers** defined by the intersection layout and do not necessarily correspond to true cardinal directions (see intersection layout figure).

------------------------------------------------------------------------

## 3. Objects

**Logical table:** `objects`
**Granularity:** one row per object
**Row order:** `object_day`, `object_id`

### Description

This table provides stabilized, time-invariant object attributes derived from the trajectory data. Only objects involved in at least one defined conflict scenario are included.

Object identifiers are unique and not reused across days. Each object is therefore associated with a single observation day, which is explicitly provided in the object_day column to support efficient temporal subsetting and alignment with daily track files.

### Columns

**Column** → **Type; Description**

`object_id` → int; Object identifier (references `tracks.object_id`)  
`object_day` → string; Calendar day on which the object was first observed, expressed as an ISO 8601 date (YYYY-MM-DD, UTC)  
`object_class_static` → string; Stabilized object class  
`length_m_static` → float; Static object length (meters)  
`width_m_static` → float; Static object width (meters)  
`height_m_static` → float; Static object height (meters)  
`movement_category` → string; High-level category describing the type of movement performed by the road user at the intersection  
`conflict_leg` → string; Logical intersection leg associated with the movement, defined according to the intersection layout  
`turning_movement` → string; Turning movement performed by the road user at the intersection (empty if not applicable)  

Movement relations (`movement_category` + `conflict_leg` + `turning_movement`) were assigned using spatial geofencing in combination with object class information. The geofences used for movement classification are provided as an auxiliary GeoJSON file. A detailed description of the movement assignment logic is given in the accompanying data paper.

------------------------------------------------------------------------

## 4. PET events (Post-Encroachment Time)

**Logical table:** `pet_events` 
**Granularity:** one row per PET event
**Row order:** `event_id`

### Description

Each row represents an interaction event between two road users, defined as the sequential occupation of a conflict area. The Post-Encroachment Time (PET) is provided as a derived safety measure.

### Columns

**Column** → **Type; Description**

`event_id` → int; Unique event identifier  
`scenario_id` → string; Interaction scenario identifier  
`encroaching_object_id` → int; Object of the encroaching movement relation  
`priority_object_id` → int; Object of the priority movement relation  
`ts_enter_encroaching_ms` → int; Entry time of encroaching object (ms since epoch)  
`ts_leave_encroaching_ms` → int; Exit time of encroaching object (ms since epoch)  
`ts_enter_priority_ms` → int; Entry time of priority object (ms since epoch)  
`ts_leave_priority_ms` → int; Exit time of priority object (ms since epoch)  
`encroachment_duration_s` → float; Duration of encroachment (seconds)  
`pet_s` → float; Post-Encroachment Time (seconds)  
`conflict_lon_deg` → float; Conflict point longitude (WGS84, degrees)  
`conflict_lat_deg` → float; Conflict point latitude (WGS84, degrees)


### Notes

-   PET events are provided **unfiltered** and may include negative or very large values.
-   Calculation details and recommended PET filtering criteria are described in the accompanying data paper.

------------------------------------------------------------------------

## 5. Signal States

**Logical table:** `signal_states`
**Granularity:** one row per signal group and contiguous state interval
**Row order:** `signal_group_id`, `start_timestamp_ms`

### Description

This table contains time intervals of traffic signal states for individual signal groups at the intersection.

**Signal groups** represent individual traffic lights or coordinated sets of lights that share the same signal phase timing (e.g., all lights for a specific approach direction).

### Columns

**Column** → **Type; Description**

`signal_group_id` → string; Identifier of the signal group  
`start_timestamp_ms` → int; Start time of the signal state (ms since epoch)  
`end_timestamp_ms` → int; End time of the signal state (ms since epoch)  
`signal_state` → string; Human-readable signal state (green, yellow, red, red-yellow)

### Notes

-   Signal state data does not fully cover the entire trajectory observation period.
-   Residual inconsistencies may remain despite post-processing.
-   Signal-related tables are distributed together in `signals.zip` on Zenodo.

### Signal locations

**Logical table:** `signal_locations`
**Granularity:** one row per signal group
**Row order:** `signal_group_id`

Locations of signals are provided as Well-Known-Text (WGS84; column `wkt`) in an additional table that can be referenced via `signal_group_id`.

### Scenario to signal group mapping

**Logical table:** `scenario_signal_mapping`
**Granularity:** one row per scenario
**Row order:** `scenario_id`

For convenience, a direct mapping of signal groups to scenarios is provided in an addition table.

**Column** → **Type; Description**

`scenario_id` → string; Identifier of the scenario  
`encroaching_signal_group_id` → string; Identifier of the signal group that corresponds to encroaching objects  
`priority_signal_group_id` → string; Identifier of the signal group that corresponds to priority objects

For scenarios involving pedestrians, multiple signal groups correspond to priority objects. The phases of these signal groups are aligned and their data matches almost perfectly. For simplicity and a quick start, this table provides one of the signal groups as a representative.


------------------------------------------------------------------------


## Entity Relationships (Summary)

The dataset consists of multiple logical tables linked through object identifiers, scenario identifiers, signal group identifiers, and timestamps.

- Trajectory records in `tracks` are associated with individual road users via `object_id`.
- Static object attributes in `objects` reference the same road users via `object_id`.
  -`tracks.object_id` → `objects.object_id`
- PET-based interaction events in `pet_events` reference two road users:
  - `pet_events.encroaching_object_id` → `objects.object_id`
  - `pet_events.priority_object_id` → `objects.object_id`
- Each PET event is associated with exactly one predefined interaction scenario:
  - `pet_events.scenario_id` → `scenarios.scenario_id`
- Scenario definitions in `scenarios` describe combinations of object-level movement attributes that determine whether PET is computed for a given pair of road users.
- Objects are therefore **indirectly related to scenarios** through their movement attributes and their participation in PET events.
- A convenience mapping between scenarios and traffic signal groups is provided:
  - `scenario_signal_mapping.scenario_id` → `scenarios.scenario_id`
  - `scenario_signal_mapping.encroaching_signal_group_id` → `signal_states.signal_group_id`
  - `scenario_signal_mapping.priority_signal_group_id` → `signal_states.signal_group_id`
- The scenario-to-signal mapping enables straightforward temporal association of PET events with traffic signal states based on the scenario context.
- For scenarios involving pedestrians, multiple signal groups may correspond to priority movements; the mapping table provides a representative signal group with aligned phase timing.
- PET events can be temporally linked to signal states using timestamps.


All relationships are based on identifiers and time references; no tables are pre-joined in the published dataset.

------------------------------------------------------------------------

## Scope and Limitations

-   The published dataset represents a **representative subset** of a multi-year observation campaign.
-   The structure and semantics are identical to the full dataset, but temporal coverage is limited to six months (January-June 2025).
-   The complete multi-year dataset can be requested via the contact information provided in the README.
-   Example scripts demonstrating data loading, inspection, and visualization are provided in the `examples/` directory.
