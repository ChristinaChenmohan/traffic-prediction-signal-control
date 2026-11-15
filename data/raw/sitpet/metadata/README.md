# Salzburg Intersection Trajectory and PET Interactions Dataset (SIT-PET)

This dataset provides high-resolution trajectories of road users at a signalized intersection, derived interaction events based on the **Post-Encroachment Time (PET)** surrogate safety measure, and relevant contextual data including traffic signal states.

---

## Dataset Scope

The purpose of this dataset is to enable reproducible research, method development, and exploratory analyses in the fields of traffic safety, surrogate safety assessment, and behavior analysis at intersections.

Due to data volume constraints, only a representative subset (Jan-June 2025) of the full dataset (Aug 2023 - Aug 2025) is publicly released. The published dataset preserves the complete structure and semantics of the full dataset.

The full dataset can be requested via the contact information provided below.

A peer-reviewed data descriptor article, that describes data collection and characteristics in more detail, was published in Data. Please cite the article if you use this dataset.

Steinmaßl, M.; Rehrl, K.; Vornberger, T. SIT-PET: Long-Term Multimodal Traffic Trajectory Data with PET-Based Interaction Events at a Signalized Intersection. Data 2026, 11, 68. https://doi.org/10.3390/data11040068

---

## Getting Started

**Quick start for new users:**

1. **Download `examples.zip`** from Zenodo and unzip it
2. **Install dependencies:** `pip install pandas numpy plotly pyproj`
3. **Run the example scripts:**
   ```bash
   cd examples
   python 00_load_and_inspect.py
   python 01_visualise_a_random_interaction.py
   ```

The examples directory contains a self-contained mini-dataset (one sample day) that works immediately without downloading the full dataset. See `examples/README.md` for details.

**For analysis of the complete dataset:**

Download and unzip the ZIP files you need:
- `pet_events.zip` - All PET interaction events
- `objects.zip` - Complete object metadata  
- `tracks_2025_01.zip` through `tracks_2025_06.zip` - Monthly trajectory files (~7 GB each)
- `scenarios.zip` - Scenario definitions
- `signals.zip` - Traffic signal state data
---

## Dataset Contents

The dataset is organized into logical tables, stored as **comma-separated CSV files compressed with gzip (`.csv.gz`)**.

**Note:** On Zenodo, the dataset is provided as ZIP archives. This is to address file number limitations, data volume and directory structure. After extracting, you'll have the following directory structure:

**Data files available for download:**

- **`tracks_2025_01.zip` ... `tracks_2025_06.zip` → `tracks/`**  
  Time-ordered trajectories (6 monthly archives, each containing daily CSV files)

- **`pet_events.zip` → `pet_events/`**  
  Interaction events and PET values

- **`objects.zip` → `objects/`**  
  Stabilized, time-invariant object attributes for interaction-relevant objects

- **`scenarios.zip` → `scenarios/`**  
  Pre-defined interaction scenarios that PET values have been calculated for

- **`signals.zip` → `signals/`**  
  Traffic signal states as well as scenario-signal mappings and signal locations

- **`auxiliary.zip` → `auxiliary/`**  
  Geofence definitions (GeoJSON format) used for track selection and classification of movement relations.

- **`examples.zip` → `examples/`**  
  Ready-to-run example scripts with mini-dataset

- **`figures.zip` → `figures/`**  
  Schematic images of the intersection visualising its layout, sensor positions and geofences used for preparing this dataset (details described in the corresponding data descriptor article).

A detailed description of all tables, columns, and relationships is provided in **`schema.md`**.

---

## Temporal Coverage

* **Observation period:** January 2025 - June 2025 (6 months)
* **Trajectory data organization:** 
  - Distributed as monthly ZIP files: `tracks_2025_01.zip`, `tracks_2025_02.zip`, ..., `tracks_2025_06.zip`
  - Each ZIP contains daily CSV files: `tracks_YYYY-MM-DD.csv.gz`
* **Time format:** Milliseconds since Unix epoch (UTC)
* **Temporal resolution:** Trajectory records typically at 10 Hz (100ms intervals)

---

## Coordinate Systems

* Trajectory coordinates: **WGS84** (longitude, latitude in degrees)
* Conflict point coordinates:  **WGS84** (longitude, latitude in degrees)

---

## Data Format and Conventions

* Encoding: UTF-8
* Field separator: comma (`,`)
* Decimal separator: `.`
* Missing values: empty fields

---

## Intersection Layout

The logical intersection layout and the labeling of intersection legs are shown in `figures/intersection_layout.png`.  
Leg labels used throughout the dataset (e.g. `north`, `east`, `south`, `west`) refer to the logical approaches defined in this figure and do not necessarily correspond to true cardinal directions.

`figures/sgn_grp_relation_zones.png` shows the location of traffic signals and the geographic zones used for determining the movement relation of scenario-relevant objects.

---

## Usage Notes

* The dataset is intended for **method development and exploratory analysis**.
* PET values are provided **unfiltered** and may include negative or very large values (see schema.md for interpretation).
* **Example scripts:** See the `examples/` directory for ready-to-run Python scripts demonstrating data loading, inspection, and visualization.
* **Data schema:** See `schema.md` for complete column descriptions and data relationships.
* The dataset can be augmented with external contextual data such as weather observations using the provided timestamps and location information. For example, GeoSphere Austria's data hub (https://data.hub.geosphere.at/) offers weather data for research, public, or commercial use.

---

## Citation

If you use this dataset, please cite:

* the **dataset DOI** (this Zenodo record): 10.5281/zenodo.18234284
* the corresponding data descriptor article (forthcoming)

---

## Contact

For questions regarding the dataset:

* Institution: Salzburg Research Forschungsgesellschaft, Jakob Haringer Straße 5/3, 5020 Salzburg, Austria, www.salzburgresearch.at
* Contact: Markus Steinmaßl, markus.steinmassl@salzburgresearch.at, +43 662 2288 318
