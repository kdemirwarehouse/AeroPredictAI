# NASA C-MAPSS data dictionary

Each whitespace-delimited observation has 26 numeric fields. One row represents one simulated operational cycle. `unit_id` is a one-based engine identifier local to its subset and split. `cycle` starts at one and increments per engine. `setting_1`, `setting_2`, and `setting_3` describe the operating regime. The archive does not assign physical names or units to the three settings.

| Field | Symbol | Measurement | Unit |
| --- | --- | --- | --- |
| sensor_1 | T2 | Total temperature at fan inlet | °R |
| sensor_2 | T24 | Total temperature at low-pressure compressor outlet | °R |
| sensor_3 | T30 | Total temperature at high-pressure compressor outlet | °R |
| sensor_4 | T50 | Total temperature at low-pressure turbine outlet | °R |
| sensor_5 | P2 | Pressure at fan inlet | psia |
| sensor_6 | P15 | Total pressure in bypass duct | psia |
| sensor_7 | P30 | Total pressure at high-pressure compressor outlet | psia |
| sensor_8 | Nf | Physical fan speed | rpm |
| sensor_9 | Nc | Physical core speed | rpm |
| sensor_10 | epr | Engine pressure ratio P50/P2 | Dimensionless |
| sensor_11 | Ps30 | Static pressure at high-pressure compressor outlet | psia |
| sensor_12 | phi | Fuel flow divided by Ps30 | lbm/s per psi |
| sensor_13 | NRf | Corrected fan speed | rpm |
| sensor_14 | NRc | Corrected core speed | rpm |
| sensor_15 | BPR | Bypass ratio | Dimensionless |
| sensor_16 | farB | Burner fuel-air ratio | Dimensionless |
| sensor_17 | htBleed | Bleed enthalpy | Unspecified |
| sensor_18 | Nf_dmd | Demanded fan speed | rpm |
| sensor_19 | PCNfR_dmd | Demanded corrected fan speed | rpm |
| sensor_20 | W31 | High-pressure turbine coolant bleed | lbm/s |
| sensor_21 | W32 | Low-pressure turbine coolant bleed | lbm/s |

Sensor names and units follow Table 1 of [Deep Learning with Dynamically Weighted Loss Function for Sensor-Based Prognostics and Health Management](https://pmc.ncbi.nlm.nih.gov/articles/PMC7038523/). The table reports fuel flow in pounds per second.

| Subset | Train engines | Test engines | Conditions | Failure modes |
| --- | ---: | ---: | ---: | --- |
| FD001 | 100 | 100 | 1 | High-pressure compressor (HPC) |
| FD002 | 260 | 259 | 6 | HPC |
| FD003 | 100 | 100 | 1 | HPC and fan |
| FD004 | 249 | 248 | 6 | HPC and fan |

FD004 counts come from the actual files. The archive README and NASA catalog reverse its split counts. The README also lists a final item called sensor 26, while the 26 actual fields contain five identifiers/settings and 21 sensors.

`rul_linear` is the distance to the final cycle of a complete training trajectory. `rul_piecewise` caps that distance at the configured number of cycles. `RUL_FD00x.txt` provides one terminal RUL per test engine, in one-based engine order. A test trajectory ends at an observation cutoff with a separately supplied RUL.

## Provenance

Original citation is A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Center of Excellence. NASA's landing page links the archive. On 2026-12-10 the linked S3 address returned HTTP 403. NASA Open Data returned 403 with the initial curl request, then the Python downloader successfully acquired the catalog ZIP at 18:19 UTC. The [Zenodo archive record](https://zenodo.org/records/15346912) supplied an independently verified fallback copy. The official and fallback inner ZIPs share SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`, matching the [published benchmark archive checksum](https://www.mdpi.com/2076-3417/16/23/11975). NASA's catalog lists no specific license. The Zenodo record declares CC BY 4.0, requiring attribution and a link to the license, with changes indicated when shared. The repository MIT license covers project code. Keep original bytes and attribution with local data. [NASA PCoE](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), [NASA catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
