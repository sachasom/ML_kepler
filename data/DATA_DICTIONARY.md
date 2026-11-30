# Data dictionary (cumulative.csv)

Definitions taken from the NASA Exoplanet Archive page "Data Columns in Kepler
Objects of Interest Table".

The file has 50 columns. Most measurements have two uncertainty columns:
`_err1` is the upper error (positive number) and `_err2` the lower error
(negative number).

The "Role" column says what kind of information the column holds. "Keep?" is
our decision, with `?` when we still have to decide after the EDA.

## 1. Identifiers

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `rowid` | Row number in the file, added by the export (not a NASA column). | - | identifier | no |
| `kepid` | ID of the star in the Kepler Input Catalog. Several KOIs can share the same star. | - | identifier | no, but useful to check if a star ends up in both train and test |
| `kepoi_name` | ID of the KOI, e.g. `K00752.01`. The integer part is the star, the decimal part is the signal. | - | identifier | no |
| `kepler_name` | Official planet name, e.g. `Kepler-227 b`. Only confirmed planets get one. | - | identifier, reveals the label | no |

## 2. Target and NASA verdicts

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_disposition` | Final status in the archive: CONFIRMED, CANDIDATE, FALSE POSITIVE or NOT DISPOSITIONED. | - | target | target |
| `koi_pdisposition` | Status based on Kepler data only: CANDIDATE or FALSE POSITIVE. | - | NASA verdict, leakage | no |
| `koi_score` | Value between 0 and 1: share of runs where the Robovetter (NASA's automatic vetting program) classified the KOI as a candidate. | - | NASA verdict, leakage | no |

## 3. False positive flags

Each flag is 0 or 1. A value of 1 means the KOI failed that test.

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_fpflag_nt` | Not transit-like: the light curve does not look like a planet transit (instrument artifact, variable star, very weak signal). | 0/1 | vetting test result | test with and without |
| `koi_fpflag_ss` | Stellar eclipse: signs of two stars eclipsing each other, like a secondary dip or a V-shaped dip. | 0/1 | vetting test result | test with and without |
| `koi_fpflag_co` | Centroid offset: the signal comes from a nearby star and not from the target star. | 0/1 | vetting test result | test with and without |
| `koi_fpflag_ec` | Ephemeris match: same period and timing as another object, so probably contamination from that object. | 0/1 | vetting test result | test with and without |

## 4. Transit and orbit

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_period` | Time between two transits, so the time the object takes to orbit its star. | days | measurement | ? |
| `koi_time0bk` | Date of the first observed transit, in days since 1 January 2009 (BJD - 2,454,833). | days | measurement | ? |
| `koi_impact` | Distance between the center of the star and the path of the object during the transit. 0 means it crosses the middle, around 1 or more means it only grazes the edge. | star radii | measurement | ? |
| `koi_duration` | Duration of one transit. | hours | measurement | ? |
| `koi_depth` | Drop in the star's brightness during the transit. | ppm (parts per million) | measurement | ? |
| `koi_model_snr` | Signal-to-noise ratio: how strong the dip is compared to the noise. | - | measurement | ? |

## 5. Planet

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_prad` | Estimated planet radius, computed as (planet/star radius ratio) * (star radius). | Earth radii | derived measurement | ? |
| `koi_teq` | Approximate temperature of the planet, based on how much light it gets from its star. | Kelvin | derived measurement | ? |
| `koi_insol` | Amount of light the planet receives, relative to what the Earth receives from the Sun. Closely linked to `koi_teq`. | Earth flux | derived measurement | ? |

## 6. Detection pipeline

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_tce_plnt_num` | Order in which the pipeline found this signal around its star (1 = first one found). | - | pipeline info | ? |
| `koi_tce_delivname` | Name of the data release the signal comes from, e.g. `q1_q17_dr25_tce`. | - | pipeline info, text | ? |

## 7. Host star

| Column | Meaning | Unit | Role | Keep? |
|---|---|---|---|---|
| `koi_steff` | Surface temperature of the star. | Kelvin | measurement | ? |
| `koi_slogg` | Surface gravity of the star, on a log scale. A high value means a small dense star, a low value means a giant star. | log10(cm/s^2) | measurement | ? |
| `koi_srad` | Radius of the star. | solar radii | measurement | ? |
| `koi_kepmag` | Brightness of the star in the Kepler band. A higher number means a fainter star. | magnitude | measurement | ? |
| `ra` | Right ascension, position of the star in the sky. | degrees | position | ? |
| `dec` | Declination, position of the star in the sky. | degrees | position | ? |

## 8. Uncertainty columns (22 columns)

`koi_period_err1/2`, `koi_time0bk_err1/2`, `koi_impact_err1/2`,
`koi_duration_err1/2`, `koi_depth_err1/2`, `koi_prad_err1/2`, `koi_teq_err1/2`,
`koi_insol_err1/2`, `koi_steff_err1/2`, `koi_slogg_err1/2`, `koi_srad_err1/2`.

Uncertainty on the main measurement, in the same unit. `err1` is the upper
error and `err2` the lower error. To decide after the EDA: are some of them
empty, is `err2` simply equal to `-err1`, do they add useful information?
