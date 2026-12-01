# Phase 2 – YOLO26n Explorer (AI-aided pair)

Opening the black box of YOLO26n on Pascal VOC: how activations evolve through the layers, how the detection head decides, and how classes separate in representation space.

## Files

| File | Purpose |
|---|---|
| `phase2_extract_features.py` | Hooks into YOLO26n, extracts one embedding per ground-truth object and layer (RoI-Align over the GT box), plus box/image activation ratios and a kNN summary. Output: `features/` next to the script. |
| `phase2_yolo_explorer.py` | Interactive Streamlit app with three linked views (see below). |

## Folder structure

Data lives **one level above** the script folder; outputs go **next to** the script. This lets several script versions share the same data.

```
<data folder>/
├── phase1_results.csv          # Phase I results (from the prep script)
├── yolo26n.pt                  # optional – downloaded automatically if missing
├── VOC2007/
│   └── JPEGImages/             # VOC2007 test images (000001.jpg, …)
└── <script folder>/            # e.g. phase2/
    ├── phase2_extract_features.py
    ├── phase2_yolo_explorer.py
    └── features/               # created by phase2_extract_features.py
```

`phase1_results.csv` is created by `AI_VIS-Prep-for-PhaseI.py` (Phase I). It needs the columns `image, cls, xmin, ymin, xmax, ymax, status, det_cls` (`size_bucket` is optional and enables the size filter).

The VOC images and `features/` are **not** in the repository (too large).

## Installation

Python 3.10+:

```
python -m pip install ultralytics streamlit plotly umap-learn
```

`ultralytics` also installs PyTorch and OpenCV (large download on first install).

## Running

Run from the data folder (paths are resolved relative to the script, so any working directory works):

```
# 1. Once (and again whenever phase1_results.csv changes) – needed for view 3
python <script folder>/phase2_extract_features.py
#    quick test first: add --limit 20

# 2. Start the explorer
streamlit run <script folder>/phase2_yolo_explorer.py
```

The explorer opens at http://localhost:8501. Stop it with Ctrl+C. Views 1 and 2 work without step 1.

All defaults can be overridden: `--csv`, `--img-dir`, `--weights`, `--features` (explorer: `streamlit run phase2_yolo_explorer.py -- --csv …`; note the `--`).

**PyCharm:** use the built-in terminal, or create a run configuration with *Module name* = `streamlit` and parameters `run phase2_yolo_explorer.py`.

## The three views

Select an object in the sidebar (filter by status, class, size) or enter an object ID.

1. **Through the network** – animation of the activation strength (L2 norm over channels) across all 23 layers, overlaid on the image with the GT box. Next to it: the *box/image activation ratio* per layer (< 1 = the object is weaker than the image average, it "fades out").
2. **Decision in the head** – class score maps of the Detect head for each scale (P3 / P4 / P5), for the GT class and the competing class; the class vote at the strongest cell in the box; Grad-CAM ("evidence for class X") with the *share of evidence inside the box* (low = decision relies on context).
3. **Representation space** – UMAP of the RoI embeddings for six key layers (backbone P3/P4/P5, neck P3/P4/P5), aligned so the animation stays stable, with *kNN purity* per layer. The object selected in the sidebar is highlighted. The UMAP is computed once on first opening and then cached.

Hover any point in view 3 to see its object ID, then enter that ID in the sidebar to open it in views 1 and 2.

## Notes

- Preprocessing matches Ultralytics `predict()` exactly (verified: identical boxes and confidences).
- In the Ultralytics version used, `predict()` outputs come from the head's one2many branch + NMS; the score maps use that branch.
- Layer indices refer to YOLO26n (Detect head = layer 23, fed by layers 16, 19, 22).
- Findings and metric definitions: see `Phase2_Findings.md`.
