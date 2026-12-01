"""
Phase II – Feature-Extraktion aus YOLO26n (Opening the black box).

Für jedes Ground-Truth-Objekt aus phase1_results.csv:
  1. Bild wird wie bei Ultralytics gelettert (640x640, Padding 114).
  2. Forward-Hooks greifen die Feature-Maps ausgewählter Layer ab.
  3. RoI-Align über der GT-Box -> ein Embedding-Vektor pro Objekt und Layer.
  4. Zusätzlich pro Layer:
       - act_ratio:  mittlere Aktivierungsnorm IN der Box / im gesamten (ungepaddeten) Bild
                     (>1: Box "leuchtet" im Feature-Raum, <1: Objekt geht unter)  -> H1
       - box_cells:  Boxbreite/-höhe in Feature-Zellen (z. B. <1 Zelle auf P5)  -> H1
  5. Sanity/H2: kNN-Klassengenauigkeit pro Layer + für Fehlklassifikationen der
     Anteil der Nachbarn aus der *vorhergesagten* Klasse.

Default-Layer (geprüft mit model.info / Forward auf 640x640):
   4  C3k2  backbone P3  (128ch, stride 8)
   6  C3k2  backbone P4  (128ch, stride 16)
  10  C2PSA backbone P5  (256ch, stride 32)
  16  C3k2  neck P3 -> Detect   (64ch, stride 8)
  19  C3k2  neck P4 -> Detect  (128ch, stride 16)
  22  C3k2  neck P5 -> Detect  (256ch, stride 32)

Aufruf (Standardpfade: Daten im Ordner über dem Skript, Ausgabe neben dem Skript):
  python phase2_extract_features.py
Ausgabe (--out, default <Skript-Ordner>/features/):
  meta.csv                 eine Zeile pro Objekt (obj_id = Zeilenindex der Embeddings)
  emb_L{idx}.npy           Embeddings (N x C) pro Layer, float32
  layers.json              Layer-Infos (Typ, Kanäle, Stride)
  knn_summary.csv          kNN-Ergebnisse pro Layer
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import roi_align
from ultralytics import YOLO

DEFAULT_LAYERS = {4: "bb_P3", 6: "bb_P4", 10: "bb_P5", 16: "neck_P3", 19: "neck_P4", 22: "neck_P5"}
BOX = ["xmin", "ymin", "xmax", "ymax"]

# Pfade: Daten (CSV, Bilder, Gewichte) liegen eine Ebene über dem Skript-Ordner,
# z. B. Hauptteil-Tendrik/phase1_results.csv und Hauptteil-Tendrik/01T1/phase2_extract_features.py.
# Ausgaben landen im Skript-Ordner, damit jede Skriptversion ihre eigenen Features hat.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent
DEFAULT_WEIGHTS = DATA_ROOT / "yolo26n.pt" if (DATA_ROOT / "yolo26n.pt").exists() else "yolo26n.pt"


def letterbox(img_bgr, size):
    """Wie Ultralytics LetterBox(auto=False, center=True). Liefert Tensor + (r, left, top)."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img_bgr
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    return x, r, left, top, (left, top, left + nw, top + nh)


def cell_mask(H, W, scale, box):
    """Bool-Maske der Feature-Zellen, die die Box (in Letterbox-Pixeln) überlappen; min. 1 Zelle."""
    x1, y1, x2, y2 = (v * scale for v in box)
    c1, r1 = int(np.clip(np.floor(x1), 0, W - 1)), int(np.clip(np.floor(y1), 0, H - 1))
    c2, r2 = int(np.clip(np.ceil(x2), c1 + 1, W)), int(np.clip(np.ceil(y2), r1 + 1, H))
    m = torch.zeros(H, W, dtype=torch.bool)
    m[r1:r2, c1:c2] = True
    return m


def knn_summary(meta, emb, k=10):
    """Leave-one-out kNN (cosine) auf GT-Klasse; für wrong_class: Anteil Nachbarn mit det_cls."""
    k = min(k, len(emb) - 1)
    X = torch.nn.functional.normalize(torch.from_numpy(emb), dim=1)
    S = X @ X.T
    S.fill_diagonal_(-2)
    nn_idx = S.topk(k, dim=1).indices.numpy()
    cls = meta["cls"].to_numpy()
    nn_cls = cls[nn_idx]
    majority = np.array([pd.Series(r).mode().iloc[0] for r in nn_cls])
    out = {"knn_acc_all": float((majority == cls).mean())}
    for st in ["correct", "missed", "wrong_class"]:
        m = (meta["status"] == st).to_numpy()
        if m.any():
            out[f"knn_acc_{st}"] = float((majority[m] == cls[m]).mean())
    wc = (meta["status"] == "wrong_class").to_numpy() & meta["det_cls"].notna().to_numpy()
    if wc.any():
        det = meta["det_cls"].to_numpy()[wc]
        out["wrong_class_share_nn_true_cls"] = float((nn_cls[wc] == cls[wc, None]).mean())
        out["wrong_class_share_nn_pred_cls"] = float((nn_cls[wc] == det[:, None]).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA_ROOT / "phase1_results.csv"))
    ap.add_argument("--img-dir", default=str(DATA_ROOT / "VOC2007" / "JPEGImages"))
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--out", default=str(SCRIPT_DIR / "features"))
    ap.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--pool", type=int, default=2, help="RoI-Align Ausgabegröße (pool x pool, danach gemittelt)")
    ap.add_argument("--limit", type=int, default=None, help="nur die ersten N Bilder (zum Testen)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_dir = Path(args.img_dir)

    df = pd.read_csv(args.csv, dtype={"image": str})
    df["image"] = df["image"].str.strip().str.zfill(6)
    images = df["image"].drop_duplicates().tolist()
    if args.limit:
        images = images[: args.limit]
        df = df[df["image"].isin(images)]

    model = YOLO(args.weights).model.float().eval().to(args.device)
    layers = model.model
    feats = {}
    hooks = [layers[i].register_forward_hook(lambda m, inp, o, i=i: feats.__setitem__(i, o)) for i in args.layers]

    # Layer-Infos per Dummy-Forward
    with torch.inference_mode():
        model(torch.zeros(1, 3, args.imgsz, args.imgsz, device=args.device))
    info = {
        i: {"name": DEFAULT_LAYERS.get(i, f"L{i}"), "type": type(layers[i]).__name__,
            "channels": feats[i].shape[1], "stride": args.imgsz // feats[i].shape[-1]}
        for i in args.layers
    }
    print("Layer:", json.dumps(info, indent=1))

    emb = {i: [] for i in args.layers}
    rows = []
    for n, (image, g) in enumerate(df.groupby("image", sort=False)):
        path = img_dir / f"{image}.jpg"
        img = cv2.imread(str(path))
        if img is None:
            print("fehlt:", path)
            continue
        x, r, left, top, valid = letterbox(img, args.imgsz)
        with torch.inference_mode():
            model(x.to(args.device))

        # GT-Boxen in Letterbox-Koordinaten
        b = g[BOX].to_numpy(dtype=np.float32) * r + np.array([left, top, left, top], dtype=np.float32)
        boxes = torch.from_numpy(b).to(args.device)
        rois = torch.cat([torch.zeros(len(b), 1, device=args.device), boxes], dim=1)

        extra = {}
        for i in args.layers:
            f = feats[i]
            H, W = f.shape[-2:]
            scale = W / args.imgsz
            pooled = roi_align(f, rois, output_size=args.pool, spatial_scale=scale,
                               sampling_ratio=-1, aligned=True).mean(dim=(2, 3))
            emb[i].append(pooled.cpu().numpy())

            A = f[0].norm(dim=0).cpu()                       # Aktivierungsnorm pro Zelle
            vmask = cell_mask(H, W, scale, valid)            # ohne Padding
            base = A[vmask].mean().item()
            name = info[i]["name"]
            extra[f"act_ratio_{name}"] = [A[cell_mask(H, W, scale, bb)].mean().item() / base for bb in b]
            extra[f"box_cells_w_{name}"] = (b[:, 2] - b[:, 0]) * scale
            extra[f"box_cells_h_{name}"] = (b[:, 3] - b[:, 1]) * scale

        g = g.copy()
        for k, v in extra.items():
            g[k] = v
        rows.append(g)
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(images)} Bilder")

    for h in hooks:
        h.remove()

    meta = pd.concat(rows, ignore_index=True)
    meta.insert(0, "obj_id", np.arange(len(meta)))
    meta.to_csv(out / "meta.csv", index=False)
    for i in args.layers:
        np.save(out / f"emb_L{i}.npy", np.concatenate(emb[i]).astype(np.float32))
    (out / "layers.json").write_text(json.dumps(info, indent=1))

    summary = []
    for i in args.layers:
        e = np.load(out / f"emb_L{i}.npy")
        summary.append({"layer": i, **info[i], **knn_summary(meta, e)})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "knn_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"\n{len(meta)} Objekte -> {out.resolve()}")


if __name__ == "__main__":
    main()
