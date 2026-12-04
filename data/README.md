# Input data

The source data are not distributed with the code release: the COSAS table and the Seoul improvement
records belong to the Korea Transportation Safety Authority and the Seoul Metropolitan Government.
Input tables must follow the structure below (`.xlsx` or `.csv`) and are read from `data/raw/`
(paths in `configs/paths.yaml`). Column names for the two KG tables can be remapped in
`configs/kg_schema.yaml`.

`python tests/make_synthetic_data.py` writes placeholder tables with this structure (to `data/raw/` by
default; existing files are not overwritten unless `--force` is given, and `--out` selects another folder).

## KG inputs

**`cosas_chain.xlsx`**: accident patterns mapped to countermeasures (COSAS)

| column | meaning |
|---|---|
| `사고_요인_코드` | accident factor (e.g., pedestrian, motorcycle) |
| `사고_유형_코드_사고상황` | accident situation (e.g., crossing, moving on road) |
| `법규_위반_코드` | law violation (e.g., centerline violation) |
| `대응책` | countermeasure |

**`case_dictionary.xlsx`**: site problems from the Seoul improvement records

| column | meaning |
|---|---|
| `Keyword` | site-specific problem |
| `Countermeasure` | countermeasure selected for the problem |
| `Road` | road type / location context |

## Rule-based inputs

**`cosas_rules.xlsx`**: one row per (accident type, countermeasure)

| column | meaning |
|---|---|
| `type_id` | accident-type identifier (rows with the same id form one question) |
| `road_type`, `accident_object`, `accident_situation`, `law_violation` | accident attributes |
| `accident_factor`, `victim_characteristics`, `environment`, `road_characteristics` | optional attributes |
| `countermeasure` | countermeasure |
| `category` | `geometry`, `facility` or `operation` |

**`seoul_records.xlsx`**: one row per (site problem, implemented countermeasure)

| column | meaning |
|---|---|
| `site_id` | site identifier |
| `problem` | identified accident cause / problem |
| `countermeasure` | implemented countermeasure |

## Outputs

`data/processed/` (KG nodes/edges, trajectories, QA datasets) and `data/splits/` are generated
by the scripts and excluded from version control.
