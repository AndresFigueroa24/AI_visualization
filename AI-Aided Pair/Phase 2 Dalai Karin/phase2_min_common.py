"""Gemeinsame Hilfen für die Minimal-Skripte phase2_min_A/B/C.py.

Ordnerstruktur: Die Skripte liegen eine Ebene unter den Eingabedaten, z. B.
  Hauptteil-Tendrik/phase1_results.csv
  Hauptteil-Tendrik/01T3/features/meta.csv      (Ausgabe von phase2_extract_features.py)
  Hauptteil-Tendrik/04MIN/phase2_min_A.py        <- diese Skripte
Features werden zuerst neben dem Skript gesucht (<Skript-Ordner>/features), sonst in allen
Geschwister-Ordnern (<Daten-Ordner>/*/features); genommen wird der größte Datensatz.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent
OUT_DIR = SCRIPT_DIR / "min_figures"

LAYERS = [(4, "bb_P3", "Backbone P3"), (6, "bb_P4", "Backbone P4"), (10, "bb_P5", "Backbone P5"),
          (16, "neck_P3", "Neck P3"), (19, "neck_P4", "Neck P4"), (22, "neck_P5", "Neck P5")]
LAYER_COLORS = {4: "#9ecae1", 6: "#4292c6", 10: "#08519c", 16: "#fdae6b", 19: "#f16913", 22: "#a63603"}
# PNG-Export über das Kamera-Symbol in doppelter Auflösung (für Folien)
PLOT_CONFIG = {"toImageButtonOptions": {"format": "png", "scale": 2}, "displaylogo": False}


def find_features(arg=None):
    if arg:
        return Path(arg)
    own = SCRIPT_DIR / "features"
    if (own / "meta.csv").exists():
        return own
    cands = list(DATA_ROOT.glob("*/features/meta.csv"))
    if not cands:
        sys.exit(f"Keine features/meta.csv unter {DATA_ROOT} gefunden – zuerst phase2_extract_features.py laufen lassen.")
    best = max(cands, key=lambda p: sum(1 for _ in open(p, encoding="utf-8")))
    return best.parent


def load_meta(feat_dir):
    meta = pd.read_csv(feat_dir / "meta.csv", dtype={"image": str})
    meta["image"] = meta["image"].str.strip().str.zfill(6)
    print(f"Features: {feat_dir}  ({len(meta)} Objekte)")
    return meta


def add_size_bucket(meta):
    """size_bucket aus Phase I verwenden; falls nicht vorhanden, aus der Boxfläche (32² / 96² px) ableiten."""
    if "size_bucket" not in meta:
        area = (meta["xmax"] - meta["xmin"]) * (meta["ymax"] - meta["ymin"])
        meta["size_bucket"] = pd.cut(area, [-np.inf, 32 ** 2, 96 ** 2, np.inf], labels=["small", "medium", "large"],
                                     right=False).astype(str)
    return meta


def load_emb(feat_dir, layer, normalize=True):
    X = np.load(feat_dir / f"emb_L{layer}.npy").astype(np.float32)
    if normalize:
        X /= np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    return X


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.write_html(path, include_plotlyjs=True, config=PLOT_CONFIG)
    print("->", path)
