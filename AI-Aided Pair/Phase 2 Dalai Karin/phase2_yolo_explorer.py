"""
Phase II – YOLO26n Explorer: Wie trifft YOLO seine Entscheidungen?

Drei verknüpfte Ansichten für ein ausgewähltes GT-Objekt aus Phase I:
  1. Durch das Netz   – Animation der Aktivierungen über alle 23 Layer (Backbone -> Neck),
                         als Overlay auf dem Bild; daneben die Kurve "Box-Aktivierung / Bild-Aktivierung".
  2. Entscheidung     – Klassen-Score-Karten des Detect-Heads je Skala (P3/P4/P5) für GT-Klasse und
                         Konkurrenzklasse, Klassen-Votum an der stärksten Ankerzelle, Grad-CAM
                         ("Evidenz für Klasse X") mit Anteil der Evidenz in der Box.
  3. Repräsentationsraum – animierte, ausgerichtete UMAP der RoI-Embeddings Layer für Layer
                         (braucht die Ausgabe von phase2_extract_features.py), mit kNN-Reinheit pro Layer.

Kennzahlen stehen jeweils direkt in der Grafik (Titel/Kurven), nicht in separaten Tabellen.

Start (Standardpfade: Daten im Ordner über dem Skript, Features neben dem Skript):
  streamlit run 01T1/phase2_yolo_explorer.py

Hinweis: In der verwendeten Ultralytics-Version stammen die Vorhersagen von predict() aus dem
one2many-Zweig des Heads (+ NMS); die Score-Karten hier verwenden deshalb genau diesen Zweig.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image
from plotly.subplots import make_subplots
from ultralytics import YOLO

st.set_page_config(page_title="YOLO26n – Wie entscheidet das Modell?", layout="wide")

IMGSZ = 640
N_LAYERS = 23  # 0..22, Layer 23 = Detect-Head
SCALES = [  # Name, Stride, Gittergröße, Neck-Layer, der in den Head geht
    ("P3", 8, 80, 16),
    ("P4", 16, 40, 19),
    ("P5", 32, 20, 22),
]
OFFSETS = [0, 80 * 80, 80 * 80 + 40 * 40]
KEY_LAYERS = {4: "Backbone P3", 6: "Backbone P4", 10: "Backbone P5",
              16: "Neck P3 → Head", 19: "Neck P4 → Head", 22: "Neck P5 → Head"}
VOC_TO_COCO = {"aeroplane": "airplane", "diningtable": "dining table", "motorbike": "motorcycle",
               "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}
COCO_TO_VOC = {v: k for k, v in VOC_TO_COCO.items()}
STATUS_COLORS = {"correct": "#2ca02c", "wrong_class": "#ff7f0e", "missed": "#d62728"}
STATUS_LABELS = {"correct": "Korrekt", "wrong_class": "Falsche Klasse", "missed": "Übersehen"}
STATUS_SYMBOLS = {"correct": "circle", "wrong_class": "x", "missed": "diamond"}
BOX_COLOR = "#00e5ff"
BOX = ["xmin", "ymin", "xmax", "ymax"]

# Pfade: Daten (CSV, Bilder, Gewichte) liegen eine Ebene über dem Skript-Ordner,
# z. B. Hauptteil-Tendrik/phase1_results.csv und Hauptteil-Tendrik/01T1/phase2_yolo_explorer.py.
# Features werden im Skript-Ordner gesucht (Ausgabe von phase2_extract_features.py derselben Version).
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent
DEFAULT_WEIGHTS = DATA_ROOT / "yolo26n.pt" if (DATA_ROOT / "yolo26n.pt").exists() else "yolo26n.pt"

# Transparente Farbskalen: niedrige Werte durchsichtig, damit das Bild sichtbar bleibt
ACT_SCALE = "Inferno"  # deckend; Transparenz über die Deckkraft (Slider in Ansicht 1)
SCORE_SCALE = [[0, "rgba(0,0,0,0)"], [0.1, "rgba(40,90,200,0.3)"], [0.5, "rgba(30,180,120,0.7)"],
               [1, "rgba(250,230,40,0.95)"]]
CAM_SCALE = [[0, "rgba(0,0,0,0)"], [0.3, "rgba(200,30,60,0.3)"], [0.7, "rgba(255,120,0,0.7)"],
             [1, "rgba(255,255,120,0.95)"]]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DATA_ROOT / "phase1_results.csv"))
    ap.add_argument("--img-dir", default=str(DATA_ROOT / "VOC2007" / "JPEGImages"))
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--features", default=str(SCRIPT_DIR / "features"))
    return ap.parse_known_args()[0]


# ----------------------------------------------------------------------------- Modell & Vorverarbeitung
def letterbox(img_bgr, size=IMGSZ):
    """Wie Ultralytics LetterBox (geprüft: identische Boxen/Konfidenzen wie predict())."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    img = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img_bgr
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    x = torch.from_numpy(img[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255).unsqueeze(0)
    return x, dict(r=r, left=left, top=top, valid=(left, top, left + nw, top + nh))


@st.cache_resource
def load_model(weights):
    model = YOLO(weights).model.float().eval()
    info, feats = [], {}
    hooks = [l.register_forward_hook(lambda m, i, o, k=k: feats.__setitem__(k, o))
             for k, l in enumerate(model.model[:N_LAYERS])]
    with torch.no_grad():
        model(torch.zeros(1, 3, IMGSZ, IMGSZ))
    for h in hooks:
        h.remove()
    for k in range(N_LAYERS):
        f = feats[k]
        info.append(dict(type=type(model.model[k]).__name__, C=f.shape[1], H=f.shape[2],
                         stride=IMGSZ // f.shape[3], stage="Backbone" if k <= 10 else "Neck"))
    name2idx = {n: i for i, n in model.names.items()}
    return model, info, name2idx, dict(model.names)


def coco_idx(voc_cls, name2idx):
    return name2idx.get(VOC_TO_COCO.get(voc_cls, voc_cls))


def voc_name(coco_name):
    return COCO_TO_VOC.get(coco_name, coco_name)


@st.cache_data(max_entries=64, show_spinner="YOLO26n läuft …")
def analyse_image(image_path, weights):
    model, *_ = load_model(weights)
    img = cv2.imread(image_path)
    x, lb = letterbox(img)
    feats = {}
    hooks = [l.register_forward_hook(lambda m, i, o, k=k: feats.__setitem__(k, o))
             for k, l in enumerate(model.model[:N_LAYERS])]
    try:
        with torch.no_grad():
            _, preds = model(x)
    finally:
        for h in hooks:
            h.remove()
    acts = [feats[k][0].norm(dim=0).numpy() for k in range(N_LAYERS)]  # L2-Norm über Kanäle
    scores = preds["one2many"]["scores"][0].sigmoid().numpy()            # (80, 8400)
    return dict(acts=acts, scores=scores, lb=lb, rgb=img[:, :, ::-1].copy())


@st.cache_data(max_entries=128, show_spinner="Grad-CAM …")
def gradcam(image_path, weights, layer, cls_idx, anchor):
    """Grad-CAM: Gradient des Klassen-Logits an einer Ankerzelle bzgl. der Feature-Map eines Layers."""
    model, *_ = load_model(weights)
    x, _ = letterbox(cv2.imread(image_path))
    store = {}

    def hook(m, i, o):
        o.retain_grad()
        store["a"] = o

    h = model.model[layer].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            x = x.requires_grad_(True)
            _, preds = model(x)
            preds["one2many"]["scores"][0, cls_idx, anchor].backward()
    finally:
        h.remove()
    a, g = store["a"][0].detach(), store["a"].grad[0]
    cam = torch.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0)).numpy()
    return cam / (cam.max() + 1e-9)


# ----------------------------------------------------------------------------- Geometrie-Hilfen
def to_lb(box, lb):
    return np.array(box, dtype=float) * lb["r"] + np.array([lb["left"], lb["top"]] * 2)


def cell_mask(S, box_lb):
    """Zellen eines SxS-Gitters, die die Box (Letterbox-Pixel) überlappen; mindestens eine."""
    s = S / IMGSZ
    x1, y1, x2, y2 = (v * s for v in box_lb)
    c1, r1 = int(np.clip(np.floor(x1), 0, S - 1)), int(np.clip(np.floor(y1), 0, S - 1))
    c2, r2 = int(np.clip(np.ceil(x2), c1 + 1, S)), int(np.clip(np.ceil(y2), r1 + 1, S))
    m = np.zeros((S, S), bool)
    m[r1:r2, c1:c2] = True
    return m


def inbox_ratio(A, box_lb, lb):
    S = A.shape[0]
    return float(A[cell_mask(S, box_lb)].mean() / (A[cell_mask(S, lb["valid"])].mean() + 1e-9))


def norm01(A, lb):
    v = A[cell_mask(A.shape[0], lb["valid"])]
    lo, hi = np.percentile(v, [1, 99.5])
    return np.clip((A - lo) / (hi - lo + 1e-9), 0, 1)


def inbox_anchors(box_lb):
    """Globale Anker-Indizes (0..8399) deren Zellmittelpunkt in der Box liegt; sonst Zelle des Box-Zentrums."""
    out = []
    for (_, stride, S, _), off in zip(SCALES, OFFSETS):
        c = (np.arange(S) + 0.5) * stride
        cols = np.where((c >= box_lb[0]) & (c <= box_lb[2]))[0]
        rows = np.where((c >= box_lb[1]) & (c <= box_lb[3]))[0]
        if len(cols) == 0 or len(rows) == 0:
            cx, cy = (box_lb[0] + box_lb[2]) / 2, (box_lb[1] + box_lb[3]) / 2
            cols = [int(np.clip(cx // stride, 0, S - 1))]
            rows = [int(np.clip(cy // stride, 0, S - 1))]
        out.append(np.array([off + r * S + c for r in rows for c in cols]))
    return out


def anchor_scale(a):
    return max(i for i, off in enumerate(OFFSETS) if a >= off)


def anchor_xy(a, lb):
    si = anchor_scale(a)
    _, stride, S, _ = SCALES[si]
    r_, c_ = divmod(a - OFFSETS[si], S)
    return ((c_ + 0.5) * stride - lb["left"]) / lb["r"], ((r_ + 0.5) * stride - lb["top"]) / lb["r"]


# ----------------------------------------------------------------------------- Plot-Bausteine
def axis_refs(fig, row, col):
    sp = fig.get_subplot(row, col)
    return sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")


def image_panel(fig, row, col, rgb, box, gray=False):
    """Bild als Hintergrund + GT-Box in einem Subplot (optional in Graustufen, damit Heatmaps hervortreten)."""
    h, w = rgb.shape[:2]
    if gray:
        rgb = np.repeat(rgb.mean(axis=2, keepdims=True), 3, axis=2).astype(np.uint8)
    xr, yr = axis_refs(fig, row, col)
    fig.add_layout_image(dict(source=Image.fromarray(rgb), xref=xr, yref=yr, x=0, y=0, sizex=w, sizey=h,
                              xanchor="left", yanchor="top", sizing="stretch", layer="below"))
    fig.add_shape(type="rect", x0=box[0], y0=box[1], x1=box[2], y1=box[3], xref=xr, yref=yr,
                  line=dict(color=BOX_COLOR, width=2))
    fig.update_xaxes(range=[0, w], visible=False, constrain="domain", row=row, col=col)
    fig.update_yaxes(range=[h, 0], visible=False, scaleanchor=xr, constrain="domain", row=row, col=col)


def heat(z, lb, colorscale, zmax=1.0, showscale=False, name="", cbar=None, opacity=1.0):
    """Feature-/Score-Karte als Heatmap in Originalbild-Koordinaten (Zellen bleiben sichtbar)."""
    S = z.shape[0]
    stride = IMGSZ / S
    z = z.astype(float).copy()
    z[~cell_mask(S, lb["valid"])] = np.nan  # Letterbox-Padding ausblenden
    return go.Heatmap(z=z, x0=(0.5 * stride - lb["left"]) / lb["r"], dx=stride / lb["r"],
                      y0=(0.5 * stride - lb["top"]) / lb["r"], dy=stride / lb["r"],
                      zmin=0, zmax=zmax, colorscale=colorscale, showscale=showscale, colorbar=cbar,
                      zsmooth=False, name=name, opacity=opacity,
                      hovertemplate=f"{name} %{{z:.2f}}<extra></extra>")


def play_controls(labels, prefix, duration=450):
    sliders = [dict(active=0, currentvalue=dict(prefix=prefix), pad=dict(t=40),
                    steps=[dict(label=l, method="animate",
                                args=[[l], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                transition=dict(duration=0))]) for l in labels])]
    menus = [dict(type="buttons", showactive=False, x=0, y=-0.02, xanchor="right", yanchor="top",
                  pad=dict(t=40, r=10),
                  buttons=[dict(label="▶", method="animate",
                                # mode/transition wie beim Slider: Heatmaps lassen sich nicht überblenden,
                                # mit Plotlys Standard-Überblendung verschwinden sie beim Abspielen
                                args=[None, dict(mode="immediate", fromcurrent=True,
                                                 frame=dict(duration=duration, redraw=True),
                                                 transition=dict(duration=0))]),
                           dict(label="⏸", method="animate",
                                args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                                   transition=dict(duration=0))])])]
    return sliders, menus


# ----------------------------------------------------------------------------- Ansicht 1: Durch das Netz
def fig_layer_flow(res, obj, info, alpha=0.6, gray=True):
    box = obj[BOX].to_numpy(float)
    box_lb = to_lb(box, res["lb"])
    ratios = [inbox_ratio(A, box_lb, res["lb"]) for A in res["acts"]]

    def title(k):
        i = info[k]
        cells = (box_lb[2] - box_lb[0]) / i["stride"], (box_lb[3] - box_lb[1]) / i["stride"]
        return (f"<b>Layer {k} · {i['stage']} · {i['type']}</b> · {i['H']}×{i['H']} Zellen (Stride {i['stride']}), "
                f"{i['C']} Kanäle · Objekt ≈ {cells[0]:.1f}×{cells[1]:.1f} Zellen · "
                f"<b>Box/Bild-Aktivierung = {ratios[k]:.2f}</b>")

    fig = make_subplots(1, 2, column_widths=[0.6, 0.4], horizontal_spacing=0.14,
                        subplot_titles=("Aktivierungsstärke (L2-Norm über alle Kanäle)",
                                        "Wie stark 'leuchtet' das Objekt? (Box / Bild)"))
    fig.add_trace(heat(norm01(res["acts"][0], res["lb"]), res["lb"], ACT_SCALE, name="Aktivierung",
                       opacity=alpha, showscale=True,
                       cbar=dict(title=dict(text="relative<br>Aktivierung", side="top"), len=0.6, x=-0.01, xanchor="right", thickness=12)), 1, 1)
    image_panel(fig, 1, 1, res["rgb"], box, gray=gray)

    colors = ["#5b7db1" if i["stage"] == "Backbone" else "#d9822b" for i in info]
    hover = [f"L{k} {i['type']} {i['H']}×{i['H']}" for k, i in enumerate(info)]
    fig.add_trace(go.Scatter(x=list(range(N_LAYERS)), y=ratios, mode="lines+markers", name="Box/Bild",
                             line=dict(color="#888"), marker=dict(color=colors, size=8), text=hover,
                             hovertemplate="%{text}<br>Box/Bild %{y:.2f}<extra></extra>", showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=[0], y=[ratios[0]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=BOX_COLOR, width=3))), 1, 2)
    fig.add_hline(y=1, line_dash="dash", line_color="#999", row=1, col=2,
                  annotation_text="= Bilddurchschnitt", annotation_position="bottom right")
    for x0, x1, lab, c in [(-0.5, 10.5, "Backbone", "rgba(91,125,177,0.10)"),
                           (10.5, 22.5, "Neck (FPN/PAN)", "rgba(217,130,43,0.10)")]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c, line_width=0, row=1, col=2,
                      annotation_text=lab, annotation_position="top left")
    for _, _, _, nl in SCALES:
        fig.add_vline(x=nl, line_dash="dot", line_color="#d9822b", row=1, col=2)
    fig.update_xaxes(title="Layer (→ Head nach 16 / 19 / 22)", dtick=2, range=[-0.7, 22.7], row=1, col=2)
    fig.update_yaxes(title="mittlere Aktivierung in Box / im Bild", row=1, col=2)

    labels = [f"L{k}" for k in range(N_LAYERS)]
    fig.frames = [go.Frame(name=labels[k], traces=[0, 2],
                           data=[heat(norm01(res["acts"][k], res["lb"]), res["lb"], ACT_SCALE, name="Aktivierung",
                                      opacity=alpha, showscale=True,
                                      cbar=dict(title=dict(text="relative<br>Aktivierung", side="top"), len=0.6, x=-0.01, xanchor="right", thickness=12)),
                                 go.Scatter(x=[k], y=[ratios[k]])],
                           layout=go.Layout(title_text=title(k))) for k in range(N_LAYERS)]
    sliders, menus = play_controls(labels, "Layer ")
    fig.update_layout(title_text=title(0), height=620, sliders=sliders, updatemenus=menus,
                      margin=dict(t=90, b=40, l=110), title_font_size=14)
    return fig, ratios


def fig_key_layers(res, obj, ratios, alpha=0.6, gray=True):
    box = obj[BOX].to_numpy(float)
    ks = list(KEY_LAYERS)
    fig = make_subplots(2, 3, vertical_spacing=0.08, horizontal_spacing=0.02,
                        subplot_titles=[f"{KEY_LAYERS[k]} (L{k}) · Box/Bild {ratios[k]:.2f}" for k in ks])
    for n, k in enumerate(ks):
        r, c = n // 3 + 1, n % 3 + 1
        fig.add_trace(heat(norm01(res["acts"][k], res["lb"]), res["lb"], ACT_SCALE, name=f"L{k}", opacity=alpha), r, c)
        image_panel(fig, r, c, res["rgb"], box, gray=gray)
    fig.update_layout(height=560, margin=dict(t=40, b=10))
    return fig


# ----------------------------------------------------------------------------- Ansicht 2: Entscheidung
def decision_data(res, obj, name2idx, names):
    box_lb = to_lb(obj[BOX].to_numpy(float), res["lb"])
    per_scale = inbox_anchors(box_lb)
    allin = np.concatenate(per_scale)
    sc = res["scores"]
    a_best = int(allin[sc[:, allin].max(0).argmax()])
    gt = coco_idx(obj["cls"], name2idx)
    comp = None
    for col in ("det_cls", "candidate_cls"):
        v = obj.get(col)
        if isinstance(v, str) and v != obj["cls"]:
            comp = coco_idx(v, name2idx)
            break
    if comp is None:
        order = np.argsort(-sc[:, a_best])
        comp = int(order[0] if order[0] != gt else order[1])
    best_for = {c: int(allin[sc[c, allin].argmax()]) for c in (gt, comp)}
    return dict(per_scale=per_scale, a_best=a_best, gt=gt, comp=comp, best_for=best_for)


def fig_head_maps(res, obj, d, names):
    box = obj[BOX].to_numpy(float)
    sc = res["scores"]
    titles = []
    for c in (d["gt"], d["comp"]):
        for si, (nm, stride, S, _) in enumerate(SCALES):
            m = sc[c, d["per_scale"][si]].max()
            titles.append(f"<b>{voc_name(names[c])}</b> · {nm} (Stride {stride}) · max in Box <b>{m:.2f}</b>")
    fig = make_subplots(2, 3, vertical_spacing=0.08, horizontal_spacing=0.02, subplot_titles=titles)
    for ri, c in enumerate((d["gt"], d["comp"])):
        for si, (nm, stride, S, _) in enumerate(SCALES):
            z = sc[c, OFFSETS[si]:OFFSETS[si] + S * S].reshape(S, S)
            fig.add_trace(heat(z, res["lb"], SCORE_SCALE, showscale=(ri == 0 and si == 2), name="Score",
                               cbar=dict(title="Klassen-<br>Score", len=0.45, y=0.78)), ri + 1, si + 1)
            image_panel(fig, ri + 1, si + 1, res["rgb"], box)
            a = d["best_for"][c]
            if anchor_scale(a) == si:
                x, y = anchor_xy(a, res["lb"])
                fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers+text", text=[f"{sc[c, a]:.2f}"],
                                         textposition="top center", textfont=dict(color="white", size=13),
                                         marker=dict(symbol="x-thin", size=16, line=dict(width=3, color="white")),
                                         showlegend=False, hoverinfo="skip"), ri + 1, si + 1)
    fig.update_layout(height=620, margin=dict(t=40, b=10))
    return fig


def fig_vote(res, d, names, conf_t=0.25):
    a = d["a_best"]
    s = res["scores"][:, a]
    top = list(np.argsort(-s)[:6])
    if d["comp"] not in top:  # Konkurrenzklasse immer zeigen
        top[-1] = d["comp"]
    top = np.array(sorted(top, key=lambda c: -s[c]))
    nm, stride, S, _ = SCALES[anchor_scale(a)]
    cols = ["#2ca02c" if c == d["gt"] else "#ff7f0e" if c == d["comp"] else "#9aa5b1" for c in top]
    fig = go.Figure(go.Bar(x=s[top][::-1], y=[voc_name(names[c]) for c in top][::-1], orientation="h",
                           marker_color=cols[::-1], text=[f"{v:.2f}" for v in s[top][::-1]],
                           textposition="outside"))
    fig.add_vline(x=conf_t, line_dash="dash", line_color="#666",
                  annotation_text=f"Konf.-Schwelle {conf_t}", annotation_position="top")
    fig.update_layout(title=f"Klassen-Votum an der stärksten Zelle in der Box ({nm}, Stride {stride})<br>"
                            "<sup>grün = GT-Klasse · orange = Konkurrenz · grau = andere</sup>",
                      xaxis=dict(range=[0, 1.1], title="Score (sigmoid)"), height=380, margin=dict(t=70))
    return fig


def fig_gradcam(res, obj, d, names, cams, layer, info):
    box = obj[BOX].to_numpy(float)
    box_lb = to_lb(box, res["lb"])
    titles = []
    for c in (d["gt"], d["comp"]):
        cam = cams[c]
        m = cell_mask(cam.shape[0], box_lb)
        v = cell_mask(cam.shape[0], res["lb"]["valid"])
        share = cam[m].sum() / (cam[v].sum() + 1e-9)
        titles.append(f"Evidenz für <b>{voc_name(names[c])}</b> (Score {res['scores'][c, d['best_for'][c]]:.2f})"
                      f" · <b>{share:.0%}</b> der Evidenz in der Box")
    fig = make_subplots(1, 2, horizontal_spacing=0.02, subplot_titles=titles)
    for n, c in enumerate((d["gt"], d["comp"])):
        fig.add_trace(heat(cams[c], res["lb"], CAM_SCALE, name="Grad-CAM"), 1, n + 1)
        image_panel(fig, 1, n + 1, res["rgb"], box)
        x, y = anchor_xy(d["best_for"][c], res["lb"])
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="x-thin", size=14, line=dict(width=3, color="white"))), 1, n + 1)
    fig.update_layout(height=430, margin=dict(t=50, b=10),
                      title=f"Grad-CAM auf Layer {layer} ({info[layer]['type']}, {info[layer]['H']}×{info[layer]['H']})")
    return fig


# ----------------------------------------------------------------------------- Ansicht 3: Repräsentationsraum
@st.cache_data(persist="disk", show_spinner="UMAP pro Layer (einmalig, wird gecacht) …")
def aligned_umaps(features_dir, layers):
    import umap
    from scipy.linalg import orthogonal_procrustes
    from sklearn.preprocessing import normalize
    coords, prev = [], None
    for k in layers:
        X = normalize(np.load(Path(features_dir) / f"emb_L{k}.npy"))
        u = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42,
                      init=prev if prev is not None else "spectral").fit_transform(X)
        if prev is not None:  # Rotation/Skalierung an vorherigen Layer angleichen -> ruhige Animation
            A, B = prev - prev.mean(0), u - u.mean(0)
            R, _ = orthogonal_procrustes(B, A)
            B = B @ R
            u = B * (np.linalg.norm(A) / np.linalg.norm(B)) + prev.mean(0)
        coords.append(u.astype(np.float32))
        prev = u
    return np.stack(coords)


@st.cache_data(show_spinner=False)
def knn_stats(features_dir, layers, sub, cls, status, det, k=10):
    from sklearn.neighbors import NearestNeighbors
    sub = np.array(sub)
    cls, status, det = np.array(cls), np.array(status), np.array(det, dtype=object)
    out = []
    for L in layers:
        X = np.load(Path(features_dir) / f"emb_L{L}.npy")[sub]
        kk = min(k, len(sub) - 1)
        idx = NearestNeighbors(n_neighbors=kk + 1, metric="cosine").fit(X).kneighbors(X)[1][:, 1:]
        nn = cls[idx]
        purity = float((nn == cls[:, None]).mean())
        wc = status == "wrong_class"
        share = float((nn[wc] == det[wc][:, None]).mean()) if wc.any() else np.nan
        out.append((purity, share))
    return out


def fig_embedding(meta, coords, layers, sub, stats, sel_id, color_by):
    m = meta.iloc[sub]
    C = coords[:, sub]
    if color_by == "Klasse":
        pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
               "#bcbd22", "#17becf"] * 2
        cats = sorted(m["cls"].unique())
        cmap = {c: pal[i] for i, c in enumerate(cats)}
        colors = m["cls"].map(cmap)
    else:
        cats = list(STATUS_COLORS)
        cmap = STATUS_COLORS
        colors = m["status"].map(cmap)
    symbols = m["status"].map(STATUS_SYMBOLS).fillna("circle")
    sizes = np.where(m["status"] == "correct", 6, 10)
    custom = np.column_stack([m["obj_id"], m["image"], m["cls"], m["status"], m["det_cls"].fillna("–")])
    ids = m["obj_id"].astype(str).tolist()

    def title(i):
        p, s = stats[i]
        txt = f"<b>{KEY_LAYERS.get(layers[i], f'L{layers[i]}')} (L{layers[i]})</b> · kNN-Klassenreinheit <b>{p:.0%}</b>"
        if not np.isnan(s):
            txt += f" · Fehlklassifizierte: <b>{s:.0%}</b> ihrer Nachbarn gehören zur vorhergesagten Klasse"
        return txt

    def sel_xy(i):
        r = np.where(m["obj_id"].to_numpy() == sel_id)[0]
        return ([C[i, r[0], 0]], [C[i, r[0], 1]]) if len(r) else ([], [])

    fig = make_subplots(1, 2, column_widths=[0.68, 0.32], horizontal_spacing=0.07,
                        subplot_titles=("RoI-Embeddings (UMAP, Layer für Layer ausgerichtet)",
                                        "Wo trennen sich die Klassen?"))
    fig.add_trace(go.Scatter(x=C[0, :, 0], y=C[0, :, 1], ids=ids, mode="markers", showlegend=False,
                             marker=dict(color=colors, symbol=symbols, size=sizes, opacity=0.75,
                                         line=dict(width=0)), customdata=custom,
                             hovertemplate="Objekt %{customdata[0]} · Bild %{customdata[1]}<br>GT: %{customdata[2]}"
                                           " · Status: %{customdata[3]} · Vorhersage: %{customdata[4]}<extra></extra>"),
                  1, 1)
    xs = list(range(len(layers)))
    lab = [f"L{L}" for L in layers]
    fig.add_trace(go.Scatter(x=xs, y=[s[0] for s in stats], mode="lines+markers", name="kNN-Reinheit",
                             line=dict(color="#5b7db1")), 1, 2)
    fig.add_trace(go.Scatter(x=xs, y=[s[1] for s in stats], mode="lines+markers",
                             name="Fehlklass.: Nachbarn aus vorhergesagter Klasse", line=dict(color="#ff7f0e")), 1, 2)
    fig.add_trace(go.Scatter(x=[0], y=[stats[0][0]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#111", width=3))), 1, 2)
    sx, sy = sel_xy(0)
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name=f"gewähltes Objekt {sel_id}", hoverinfo="skip",
                             marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color=BOX_COLOR, width=3))), 1, 1)
    for c in cats:  # Legende
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=STATUS_LABELS.get(c, c),
                                 marker=dict(color=cmap[c], size=9)), 1, 1)
    for s_, sym in STATUS_SYMBOLS.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"Form: {STATUS_LABELS[s_]}",
                                 marker=dict(symbol=sym, color="#555", size=9)), 1, 1)

    pad = 0.05 * (C.max((0, 1)) - C.min((0, 1)))
    fig.update_xaxes(range=[C[..., 0].min() - pad[0], C[..., 0].max() + pad[0]], visible=False, row=1, col=1)
    fig.update_yaxes(range=[C[..., 1].min() - pad[1], C[..., 1].max() + pad[1]], visible=False, row=1, col=1)
    fig.update_xaxes(tickvals=xs, ticktext=lab, row=1, col=2)
    fig.update_yaxes(range=[0, 1.05], tickformat=".0%", row=1, col=2)
    fig.frames = [go.Frame(name=lab[i], traces=[0, 3, 4], layout=go.Layout(title_text=title(i)),
                           data=[go.Scatter(x=C[i, :, 0], y=C[i, :, 1], ids=ids),
                                 go.Scatter(x=[i], y=[stats[i][0]]),
                                 go.Scatter(x=sel_xy(i)[0], y=sel_xy(i)[1])]) for i in xs]
    sliders, menus = play_controls(lab, "Layer ", duration=900)
    fig.update_layout(title_text=title(0), height=760, sliders=sliders, updatemenus=menus, title_font_size=14,
                      legend=dict(orientation="h", y=-0.38), margin=dict(t=80, b=150))
    return fig


# ----------------------------------------------------------------------------- App
args = parse_args()
feat_dir = Path(args.features)
if (feat_dir / "meta.csv").exists():
    df = pd.read_csv(feat_dir / "meta.csv", dtype={"image": str})
else:
    df = pd.read_csv(args.csv, dtype={"image": str})
    df.insert(0, "obj_id", np.arange(len(df)))
df["image"] = df["image"].str.strip().str.zfill(6)
for col in ("det_cls", "candidate_cls"):
    if col not in df:
        df[col] = np.nan
model, info, name2idx, names = load_model(args.weights)

st.title("YOLO26n – Wie trifft das Modell seine Entscheidungen?")

with st.sidebar:
    st.header("Objekt wählen")
    stat = st.multiselect("Status", list(STATUS_LABELS), default=["wrong_class", "missed"],
                          format_func=STATUS_LABELS.get)
    classes = st.multiselect("GT-Klasse", sorted(df["cls"].unique()))
    if "size_bucket" in df:
        sizes = st.multiselect("Größe", ["small", "medium", "large"])
    else:
        sizes = []
    f = df[df["status"].isin(stat or list(STATUS_LABELS))]
    if classes:
        f = f[f["cls"].isin(classes)]
    if sizes:
        f = f[f["size_bucket"].isin(sizes)]
    st.caption(f"{len(f)} Objekte")
    direct = st.number_input("… oder Objekt-ID direkt (z. B. aus Ansicht 3)", min_value=-1,
                             max_value=int(df["obj_id"].max()), value=-1)
    if direct >= 0:
        obj = df[df["obj_id"] == direct].iloc[0]
    elif len(f):
        oid = st.selectbox("Objekt", f["obj_id"].tolist(), format_func=lambda i: (
            lambda r: f"#{i} · {r['image']} · {r['cls']} → {r['det_cls'] if isinstance(r['det_cls'], str) else '–'}"
                      f" ({STATUS_LABELS.get(r['status'], r['status'])})")(df.loc[df['obj_id'] == i].iloc[0]))
        obj = df[df["obj_id"] == oid].iloc[0]
    else:
        st.stop()

img_path = str(Path(args.img_dir) / f"{obj['image']}.jpg")
if not Path(img_path).exists():
    st.error(f"Bild nicht gefunden: {img_path}")
    st.stop()
res = analyse_image(img_path, args.weights)
pred = obj["det_cls"] if isinstance(obj["det_cls"], str) else "–"
st.markdown(f"**Objekt #{obj['obj_id']}** · Bild `{obj['image']}` · GT **{obj['cls']}** · Vorhersage **{pred}** · "
            f"Status **{STATUS_LABELS.get(obj['status'], obj['status'])}**"
            + (f" · Größe {obj['size_bucket']}" if "size_bucket" in obj else ""))

tab1, tab2, tab3 = st.tabs(["1 · Durch das Netz", "2 · Entscheidung im Head", "3 · Repräsentationsraum"])

with tab1:
    c1, c2 = st.columns([0.7, 0.3])
    alpha = c1.slider("Deckkraft der Heatmap", 0.0, 1.0, 0.6, 0.05,
                      help="0 = nur Bild, 1 = nur Heatmap")
    gray = c2.toggle("Bild in Graustufen", value=True)
    fig, ratios = fig_layer_flow(res, obj, info, alpha, gray)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Helle Zellen = starke Aktivierung (pro Layer auf 0–1 normiert). Frühe Layer reagieren auf Kanten, "
               "spätere auf ganze Objekte. Die Zellgröße zeigt die Auflösung des Layers: Ein kleines "
               "Objekt ist auf P5 (Stride 32) oft kleiner als eine Zelle. Rechts: Liegt die Kurve unter 1, "
               "'leuchtet' das Objekt schwächer als der Bilddurchschnitt – es geht im Feature-Raum unter.")
    st.plotly_chart(fig_key_layers(res, obj, ratios, alpha, gray), use_container_width=True)

with tab2:
    d = decision_data(res, obj, name2idx, names)
    st.plotly_chart(fig_head_maps(res, obj, d, names), use_container_width=True)
    st.caption("Obere Reihe: GT-Klasse, untere Reihe: Konkurrenzklasse (Vorhersage bzw. stärkste andere Klasse). "
               "Jede Spalte ist eine Skala des Heads. So sieht man, *welche Skala* das Objekt übernimmt und wo die "
               "Konkurrenzklasse gewinnt. ✕ = stärkste Zelle dieser Klasse in der Box.")
    c1, c2 = st.columns([0.35, 0.65])
    with c1:
        st.plotly_chart(fig_vote(res, d, names), use_container_width=True)
    with c2:
        default = SCALES[anchor_scale(d["a_best"])][3]
        layer = st.select_slider("Grad-CAM-Layer", options=list(range(N_LAYERS)), value=default,
                                 format_func=lambda k: f"L{k} {info[k]['type']} ({info[k]['stage']})")
        cams = {c: gradcam(img_path, args.weights, layer, c, d["best_for"][c]) for c in (d["gt"], d["comp"])}
        st.plotly_chart(fig_gradcam(res, obj, d, names, cams, layer, info), use_container_width=True)
    st.caption("Grad-CAM: Welche Bildregionen erhöhen den Score der jeweiligen Klasse an ihrer stärksten Zelle? "
               "Ein niedriger Anteil in der Box heißt: Die Entscheidung stützt sich auf Kontext/Hintergrund.")

with tab3:
    layers = [k for k in KEY_LAYERS if (feat_dir / f"emb_L{k}.npy").exists()]
    if not layers or "obj_id" not in df or not (feat_dir / "meta.csv").exists():
        st.info("Für diese Ansicht zuerst `phase2_extract_features.py` laufen lassen (Ordner --features).")
    else:
        c1, c2, c3 = st.columns(3)
        emb_cls = c1.multiselect("Klassen im Raum", sorted(df["cls"].unique()), default=[
            c for c in ("chair", "sofa") if c in set(df["cls"])])
        emb_stat = c2.multiselect("Status im Raum", list(STATUS_LABELS), default=list(STATUS_LABELS),
                                  format_func=STATUS_LABELS.get)
        color_by = c3.radio("Farbe", ["Klasse", "Status"], horizontal=True)
        mask = df["status"].isin(emb_stat) & (df["cls"].isin(emb_cls) if emb_cls else True)
        sub = tuple(np.where(mask)[0].tolist())
        if len(sub) < 3:
            st.warning("Zu wenige Objekte für diese Auswahl.")
        else:
            coords = aligned_umaps(str(feat_dir), tuple(layers))
            m = df.iloc[list(sub)]
            stats = knn_stats(str(feat_dir), tuple(layers), sub, tuple(m["cls"]), tuple(m["status"]),
                              tuple(m["det_cls"].where(m["det_cls"].notna(), None)))
            st.plotly_chart(fig_embedding(df, coords, layers, list(sub), stats, int(obj["obj_id"]), color_by),
                            use_container_width=True)
            st.caption("Jeder Punkt ist ein GT-Objekt; ▶ spielt die Layer ab. Die UMAP wird auf allen Objekten "
                       "berechnet, die Reinheit (Anteil der 10 nächsten Nachbarn mit gleicher Klasse) nur auf der "
                       "Auswahl. Der türkise Ring markiert das links gewählte Objekt.")
