# Phase 2 – What did YOLO26n learn? (AI-aided pair)

Opening the black box of YOLO26n on Pascal VOC2007: how activations evolve through the layers, how the detection head decides, how classes separate in representation space – and what this says about the failure patterns found in Phase I.

## Files

| File | Purpose |
|---|---|
| `phase2_extract_features.py` | Hooks into YOLO26n and extracts one embedding per ground-truth object and layer (RoI-Align over the GT box), plus box/image activation ratios and a kNN summary. Output: `features/` next to the script. **Run first** – all other scripts except the explorer's views 1 and 2 build on it. |
| `phase2_yolo_explorer.py` | Interactive Streamlit app with three linked views (see below). |
| `phase2_min_ABC.ipynb` | Jupyter notebook with one figure per hypothesis block (small objects / overlap / class confusion), each with explanation, key-number table and result, see *Hypothesis figures*. |
| `AI_phase2_h2c_figures.py` | Detailed analysis of class confusions (H2-C): confusion pairs, overlap vs. confusion per layer, Grad-CAM for selected cases. |

## Folder structure

Data lives **one level above** the script folders; outputs go **next to** each script. Several script folders (versions) can share the same data. Scripts that need the features look for `features/` next to themselves first, then in all sibling folders, and use the largest one.

```
<data folder>/
├── phase1_results.csv          # Phase I results (from the prep script)
├── yolo26n.pt                  # optional – downloaded automatically if missing
├── VOC2007/
│   └── JPEGImages/             # VOC2007 test images (000001.jpg, …)
├── <explorer folder>/          # e.g. 01T3/
│   ├── phase2_extract_features.py
│   ├── phase2_yolo_explorer.py
│   ├── AI_phase2_h2c_figures.py
│   ├── features/               # created by phase2_extract_features.py
│   └── h2c/                    # created by AI_phase2_h2c_figures.py
└── <figures folder>/           # e.g. 04MIN/
    ├── phase2_min_ABC.ipynb
    └── min_figures/            # created by the notebook
```

`phase1_results.csv` is created by the Phase I prep script (`AI_VIS-Prep-for-PhaseI.py`; set `MAX_IMAGES = None` for the full test set). It needs the columns `image, cls, xmin, ymin, xmax, ymax, status, det_cls`; `size_bucket` is optional (enables the size filter; otherwise derived from the box area).

The VOC images, `features/` and the generated figures are **not** in the repository (too large / reproducible).

## Installation

Python 3.10+:

```
python -m pip install ultralytics streamlit plotly umap-learn jupyterlab
```

`ultralytics` also installs PyTorch and OpenCV (large download on first install); `umap-learn` brings scikit-learn and SciPy; `jupyterlab` is only needed for the notebook.

## Running

Paths are resolved relative to each script, so any working directory works. Example from the data folder:

```
# 1. Feature extraction – once, and again whenever phase1_results.csv changes
python 01T3/phase2_extract_features.py          # quick test first: --limit 20

# 2. Interactive explorer
streamlit run 01T3/phase2_yolo_explorer.py      # opens http://localhost:8501, stop with Ctrl+C

# 3. Hypothesis figures (minimal version): open the notebook and run all cells
jupyter lab 04MIN/phase2_min_ABC.ipynb

# 4. Optional: detailed H2-C analysis
python 01T3/AI_phase2_h2c_figures.py            # --no-cam: without Grad-CAM; --cases ID ID …: own cases
```

On the full VOC2007 test set (4 952 images) the extraction takes a while on CPU; the explorer computes the UMAP for view 3 once on first opening and caches it.

All defaults can be overridden: `--csv`, `--img-dir`, `--weights`, `--features` (explorer: `streamlit run phase2_yolo_explorer.py -- --csv …`; note the `--`).

**PyCharm:** use the built-in terminal, or create a run configuration with *Module name* = `streamlit` and parameters `run phase2_yolo_explorer.py`.

## The explorer – three views

Select an object in the sidebar (filter by status, class, size) or enter an object ID.

1. **Through the network** – animation of the activation strength (L2 norm over channels, normalised per layer) across all 23 layers, overlaid on the greyscale image with the GT box; slider for the heatmap opacity. Next to it: the *box/image activation ratio* per layer (< 1 = the object is weaker than the image average, it "fades out"). Below: six key layers side by side.
2. **Decision in the head** – class score maps of the Detect head for each scale (P3 / P4 / P5), for the GT class and the competing class; the class vote at the strongest cell in the box; Grad-CAM ("evidence for class X") on a selectable layer with the *share of evidence inside the box* (low = decision relies on context).
3. **Representation space** – UMAP of the RoI embeddings for six key layers (backbone P3/P4/P5, neck P3/P4/P5), aligned so the animation stays stable, with *kNN purity* per layer. The object selected in the sidebar is highlighted.

Hover any point in view 3 to see its object ID, then enter that ID in the sidebar to open it in views 1 and 2. ▶ plays the animations; any frame can be saved as PNG via the camera icon.

## Hypothesis figures (minimal version)

`phase2_min_ABC.ipynb` picks one aspect per hypothesis block and shows it in one figure, each with an explanation, a table of key numbers and the result. Figures appear inline and are also saved as interactive HTML in `min_figures/` (camera icon = PNG in double resolution for slides). No model run needed – the notebook works on `features/`. Open it with the notebook's folder as working directory (default in JupyterLab, VS Code and PyCharm); it finds `features/` in the sibling folders automatically (override with `FEATURES = "..."` in the setup cell).

| Notebook section → figure | Hypothesis | Aspect shown | Result (full VOC2007 test) |
|---|---|---|---|
| A → `A_small_objects.html` | H2-Aa – small objects are missed because fine features attenuate in deeper layers | Box/image activation of small objects per layer (detected vs. missed) and AUC per layer and size | *Not confirmed as formulated*: the difference appears at the neck outputs L16/L19 (AUC 0.70 / 0.73), not in the deep backbone (0.54) |
| B → `B_overlap.html` | H2-Ba – overlapping objects blend in the neck | Excess similarity of overlapping object pairs per layer (in baseline SD) and missed/wrong rate by overlap and size | *Behaviour supported, location not*: overlap increases misses of small/medium objects; blending is strongest in backbone P5, neck P3/P4 blend less |
| C → `C_confusion.html` | H2-Ca – similar classes overlap in the penultimate neck layer | Representational overlap vs. confusion rate per class pair, Spearman ρ per layer | *Supported (correlational)*: ρ up to 0.75 at neck P4 (L19) among confused pairs |

Common thread: in all three blocks the decisive place is the **neck at P3/P4**, the high-resolution inputs of the detection head.

## Notes

- Preprocessing matches Ultralytics `predict()` exactly (verified: identical boxes and confidences).
- In the Ultralytics version used, `predict()` outputs come from the head's one2many branch + NMS; the score maps use that branch.
- Layer indices refer to YOLO26n (Detect head = layer 23, fed by layers 16, 19, 22).
- All results are correlational; claims of the form "because" would need intervention tests (e.g. higher input resolution, masking).
- Full results, metric definitions and open questions: `Phase2_Findings.md`.
