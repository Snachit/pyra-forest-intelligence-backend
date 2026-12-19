# Data

Place the dataset here as:

```
Data/wildfire_events.csv
```

It is **not committed** to the repository because its provenance and licence are unknown (see `../reports/dataset_provenance.md`).

To use a copy stored elsewhere, set the environment variable `PYRA_DATA_PATH` to its absolute path.

Verify that you have the exact file the project was built on:

```bash
shasum -a 256 Data/wildfire_events.csv
# expected: c2daba4a11ef61f6ce0ca8f729624cbf620b316ccfeee32b9dff3c3604b8222c
```

The file is **read-only** for this project: no script modifies it. All filtering (e.g. future-dated events) happens in code.
