# Behavioral and Diagnostic Analysis of YOLO26n (VIS4AI & AI4VIS)

**Course:** AI and Visualization Lab (WS26) – Visual Data Science Lab, Johannes Kepler University Linz (JKU)  
**Repository:** [https\://github.com/AndresFigueroa24/AI\_visualization](https://github.com/AndresFigueroa24/AI_visualization)  
**Authors:** Andrés Figueroa, Simon Mader, Enkhdalai Munkhdorj and Karin Wagner  
**Inspected Architecture:** `YOLO26n` (Ultralytics, pretrained on COCO, mapped to the 20 VOC classes)  
**Target Benchmark:** Pascal VOC (`VOC2007` & `VOC2012`)

---

## 📌 1\. Project Overview & Scope

In each phase, one pair works with generative AI (AI-aided pair) and one pair works without it (non-AI pair).

**Phase I: How does the model behave?**

### Black-Box Diagnostic Methodology

In accordance with the assignment guidelines:

- **Zero Internal Access:** The target neural network is treated strictly as an opaque black box ($f(X)\rightarrow \hat{Y}$). No internal layer weights, feature activations, or saliency maps (e.g., Grad-CAM) are inspected in this phase (reserved strictly for Phase II).  
- **Behavioral Input-Output Mapping:** We investigate recurring patterns, error modes, and systematic biases by observing how changes in input $X$ directly translate to changes in predictions $\hat{Y}$, confidence scores $c$, and bounding box localization metrics ($IoU$).  
- **AI4VIS Integration:** Generative AI was leveraged as a collaborative assistant to brainstorm visual encodings, prototype diagnostic metrics, and accelerate development. Prompts are logged in `ai-interactions/`, the reflection is in `ai_reflection_midpoint.md`.

### Hypotheses – Phase I

- **H1-A:** Detection performance and confidence depend on object size and are non-uniform across classes.
- **H1-B:** Performance decreases with image complexity (number of objects, occlusion).
- **H1-C:** Errors are asymmetric across the 20 classes, with systematic confusions between visually similar classes.

Phase I revealed three recurring failure patterns: small objects are missed, overlapping objects are missed, and visually similar classes are confused.

**Phase II: What did the model learn?**

Looking inside the network (layer activations, detection head, embeddings, Grad-CAM) to explain these failure patterns. Dataset: VOC2007 test set. The reflection on AI use is in `ai_reflection_phase2.md`.

### Hypotheses – Phase II

- **H2-A:** Missed detections and low confidence on small PASCAL VOC objects occur because high-resolution spatial features attenuate in deeper layers, while the high-resolution detection head (P3) relies disproportionately on surrounding background context rather than object-intrinsic features.
- **H2-B:** In crowded or occluded scenes, feature representations of overlapping objects blend together in the neck's spatial feature maps, causing the model's spatial attention to focus primarily on the unoccluded foreground object while suppressing or shifting the activation peak of the occluded object.  
  *Note: H2-B was analysed but not presented, due to time constraints.*
- **H2-C:** Systematic misclassifications between visually similar PASCAL VOC classes (e.g., dog/cat, cow/horse/sheep, or chair/sofa) arise because their learned representations overlap in the penultimate neck layer, and the model relies on shared coarse silhouette/texture cues (like fur or four-legged posture) rather than class-discriminative parts (ears, snout, hooves).

---

## 📁 2\. Repository Layout

```
AI_visualization/
├── Phase_1/
│   ├── AI_Pair/                            # Phase 1, AI-aided pair – Andrés Figueroa & Simon Mader
│   │   ├── offline_test.py                 # Batch YOLO26n inference on VOC2007 + VOC2012, IoU matching & CSV exporter
│   │   ├── voc_behavioral_results.csv      # Precomputed per-object behavioral results (1,641 rows)
│   │   ├── visualization.py                # Streamlit interactive diagnostic dashboard
│   │   ├── data_analysis_tSNE.ipynb        # t-SNE behavioral manifold & cluster validation
│   │   ├── dynamics_towards_full_TP.ipynb  # Confidence/IoU threshold-sweep trajectories (PCA, 2D & 3D)
│   │   └── Phase1_conclusion-Final*.pptx   # Phase 1 conclusion slides
│   ├── NON-AI_Pair/                        # Phase 1, non-AI pair – Enkhdalai Munkhdorj & Karin Wagner
│   │   ├── AI_VIS-Prep-for-PhaseI.py       # Step 1 – YOLO26n inference on VOC2007 test (first 500 images) → CSV
│   │   ├── phase1_results.csv              # Precomputed per-object results (1,473 rows)
│   │   ├── umap_visualization.py           # Step 2 – image embeddings + UMAP projections → figures/
│   │   └── failure_analysis.py             # Step 3 – miss rates, confusion matrices & interactive scatter plots → figures/
│   └── Phase_1_Presentation/               # Presentation video
├── Phase_2/
│   ├── AI-Pair/                            # Phase 2, AI-aided pair – Enkhdalai Munkhdorj & Karin Wagner
│   │   ├── README.md                       # Run instructions for Phase 2, AI-aided pair
│   │   ├── phase2_extract_features.py      # Step 1 – RoI embeddings per object and layer
│   │   ├── phase2_yolo_explorer.py         # Step 2 – interactive Streamlit explorer (three linked views)
│   │   ├── phase2_min_ABC.ipynb            # One figure per hypothesis block (A, B, C)
│   │   └── phase2_h2c.ipynb                # Class-confusion analysis incl. Grad-CAM
│   ├── NON-AI_Pair/                        # Phase 2, non-AI pair – Andrés Figueroa & Simon Mader
│   │   ├── H1_H2_Simon.ipynb               # Small and overlapping objects
│   │   ├── H3_Andres.ipynb                 # Class confusion
│   │   └── yolo26n.pt                      # Model weights
│   └── Phase_2_Presentation/               # Slide deck, Phase 2
├── ai-interactions/                        # Logged AI prompts (Phase 1)
├── ai_reflection_midpoint.md               # Reflection on AI use, Phase 1
├── ai_reflection_phase2.md                 # Reflection on AI use, Phase 2
├── team-info.json                          # Mandatory course team registration
├── workload.json                           # Student contribution distribution
└── Trash/                                  # Archived drafts – not part of the submission
```

---

## ⚙️ 3\. Environment & Prerequisites for Phase 1

The codebase is tested on **Python 3.10+ / Python 3.13**.

### Local Files (not in the repository – add before running)

```
Phase_1/AI_Pair/
├── yolo26n.pt                              # Model checkpoint weights
└── VOC_dataset/                            # Alternatively: archive/VOC_dataset/
    └── VOCdevkit/
        ├── VOC2007/
        │   ├── Annotations/                # Pascal VOC XML ground-truth labels
        │   └── JPEGImages/                 # VOC2007 images (.jpg)
        └── VOC2012/
            ├── Annotations/                # Pascal VOC XML ground-truth labels
            └── JPEGImages/                 # VOC2012 images (.jpg)

Phase_1/NON-AI_Pair/
├── yolo26n.pt                              # Loaded from the working directory – run scripts from this folder
├── VOC2007/
│   ├── Annotations/                        # Pascal VOC XML ground-truth labels
│   ├── ImageSets/Main/test.txt             # VOC2007 test split image list
│   └── JPEGImages/                         # VOC2007 images (.jpg)
└── figures/                                # Generated figures
```

### Quick Install

```powershell
pip install streamlit ultralytics plotly pandas numpy pillow
```

### Model Checkpoint

Place `yolo26n.pt` in the pair's folder as shown above. If it is missing, Ultralytics downloads it automatically on the first run.

---

## ⚙️ 4\. Environment & Prerequisites for Phase 2

- **AI-aided pair:** see `Phase_2/AI-Pair/README.md` (installation, data folders and run instructions).
- **Non-AI pair:** open the notebooks in `Phase_2/NON-AI_Pair/` and run all cells.
