# Pipe Dataset — pipe point clouds with drag coefficient and outlet velocity labels

A point-cloud regression dataset built from **pipe geometries**: each sample is a 3-D point cloud of one
pipe, paired with two flow targets — the **drag coefficient** and the **maximum outlet velocity**.

> **This repository contains a SAMPLE.** It ships 200 cases out of 3,000 so the format, the reader and the
> label join can be verified quickly. See [Scope of this repository](#scope-of-this-repository) for the
> full-size statistics.
>
> **If you need the full dataset, please contact [yu_gao@shu.edu.cn](mailto:yu_gao@shu.edu.cn).**
> 如需完整数据集，请联系 **yu_gao@shu.edu.cn**。

---

## Scope of this repository

| | This repository (sample) | Full collection |
|---|---|---|
| Cases | **200** (`pipe_0` – `pipe_199`) | 3,000 (`pipe_0` – `pipe_2999`) |
| Label rows (`Eval #`) | 1 – 200 | 1 – 3,000 |
| Point-cloud files | 200 `.bin` (13.6 MB) | 3,000 `.bin` (186 MB) |
| Total points | 1,133,122 | — |
| Points per case | 3,658 – 7,338 (mean 5,666) | — |

The sample is **contiguous** (`Eval #` 1–200), not a random draw: it is meant for format verification and
prototyping. Every `.bin` shipped here has its labels in this repository, and vice versa.

---

## Layout

```
pipe-dataset/
├── data/
│   └── points_bin/
│       ├── pipe_0.bin            # 200 files, pipe_0.bin … pipe_199.bin
│       └── …
├── labels/
│   ├── labels.xlsx               # original label table, all 3,000 rows (reference)
│   ├── labels_sample.csv         # 200 rows matching the shipped clouds
│   ├── labels_drag.npy           # (200,) float32 — drag_coefficent
│   └── labels_velmax.npy         # (200,) float32 — velmax
├── scripts/
│   ├── load_example.py
│   └── requirements.txt
├── README.md
└── LICENSE
```

---

## Point clouds — `data/points_bin/*.bin`

Raw binary, written with `numpy.ndarray.tofile()` — **no header**, so the shape must be inferred from the
file size:

| Property | Value |
|---|---|
| File name | `pipe_<i>.bin`, `i = 0 … 2999` in the full set |
| Encoding | little-endian `float32`, flat, interleaved `x, y, z` |
| Shape | `(N, 3)` — **`N` varies per file** |
| `N` in this sample | 3,658 – 7,338 (mean 5,666) |
| Coordinates | x −90.0 … 378.3, y −113.5 … 90.0, z −162.2 … 0.0 |

```python
import numpy as np

raw = open("data/points_bin/pipe_0.bin", "rb").read()
assert len(raw) % 12 == 0, "not a whole number of float32 xyz triples"
pts = np.frombuffer(raw, dtype="<f4").reshape(-1, 3)   # -> (N, 3) float32
```

There are no normals, colours, or point-order guarantees.

---

## Labels

`labels.xlsx` is the original label table (`Eval #`, `drag_coefficent`, `velmax`), kept complete with all
3,000 rows for reference. `labels_sample.csv` and the two `.npy` arrays are **restricted to the 200 cases
shipped here**, so they line up one-to-one with `data/points_bin/`.

| Column / file | Meaning |
|---|---|
| `Eval #` | 1-based sample index. **`Eval # = k` corresponds to `pipe_{k-1}.bin`.** |
| `drag_coefficent` | Drag coefficient — regression target 1. |
| `velmax` | Maximum outlet velocity — regression target 2. |
| `labels_drag.npy` | `(200,)` float32, `labels_drag[k-1]` = drag of `pipe_{k-1}.bin`. |
| `labels_velmax.npy` | `(200,)` float32, `labels_velmax[k-1]` = velmax of `pipe_{k-1}.bin`. |

Target ranges in this sample:

| Target | min | max | mean |
|---|---|---|---|
| `drag_coefficent` | 0.0107 | 0.2200 | 0.0242 |
| `velmax` | 6.48 | 21.70 | 8.07 |

Example (first two rows of `labels_sample.csv`):

```csv
Eval #,drag_coefficent,velmax
1,0.0213,7.95
2,0.0261,8.72
```

> Note: the original column name is spelled `drag_coefficent` (sic). It is preserved verbatim so that the
> published file stays byte-compatible with the source data.

---

## Joining clouds with labels

```python
import glob, os
import numpy as np

drag   = np.load("labels/labels_drag.npy")     # (200,)
velmax = np.load("labels/labels_velmax.npy")   # (200,)

for path in sorted(glob.glob("data/points_bin/*.bin"),
                   key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0])):
    k = int(os.path.basename(path).split("_")[1].split(".")[0])   # pipe_<k>.bin
    pts = np.frombuffer(open(path, "rb").read(), dtype="<f4").reshape(-1, 3)
    y = (float(drag[k]), float(velmax[k]))
    # pts: (N, 3) float32, y: (drag_coefficent, velmax)
```

---

## Quick start

```bash
pip install -r scripts/requirements.txt
python scripts/load_example.py
```

`load_example.py` checks that every `.bin` decodes to a finite `(N, 3) float32` array, that the number of
clouds matches the label arrays, and reports shape statistics.

---

## Provenance and intended use

The geometries and the two flow targets come from the authors' simulation campaign on pipe geometries.
They are released to support research on geometry-sensitive point-cloud learning, e.g. predicting flow
targets from raw pipe geometry.

**Please read before using:**

- Coordinates are stored exactly as produced by the simulation pipeline — no rescaling, recentring or
  normalisation. Do not assume they are unit-normalised or centred at the origin.
- `N` is not fixed. A dataloader must pad, or resample to a fixed point count (the authors' own pipeline
  uses 1024- and 512-point resamplings).
- The sample is a contiguous id range, **not** a random draw, so it is not a representative benchmark.

---

## License

Data and scripts are released under **CC BY 4.0** — see [LICENSE](LICENSE).

## Citation

Please cite the associated paper once it is public:

```bibtex
@misc{pipe_dataset,
  title  = {Pipe Dataset: pipe point clouds with drag coefficient and outlet velocity labels},
  author = {nbbrother},
  year   = {2026},
  url    = {https://github.com/nbbrother/pipe-dataset}
}
```

## Contact

For the **full dataset**, please contact **[yu_gao@shu.edu.cn](mailto:yu_gao@shu.edu.cn)**.
如需完整数据集，请联系 **yu_gao@shu.edu.cn**。

For questions about the sample, the format or the code in this repository, open an issue on this
repository, or reach **@nbbrother** on GitHub.