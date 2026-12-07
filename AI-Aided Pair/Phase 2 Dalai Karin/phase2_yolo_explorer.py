"""
Phase II – YOLO26n Explorer: how does YOLO make its decisions?

Three linked views for a selected ground-truth object from Phase I:
  1. Through the network – animation of the activations across all 23 layers (backbone -> neck),
                           overlaid on the image; next to it the curve "box activation / image activation".
  2. Decision in the head – class score maps of the Detect head per scale (P3/P4/P5) for the GT class and
                           the competing class, class vote at the strongest anchor cell, Grad-CAM
                           ("evidence for class X") with the share of evidence inside the box.
  3. Representation space – animated, aligned UMAP of the RoI embeddings layer by layer
                           (needs the output of phase2_extract_features.py), with kNN purity per layer.
                           Below: channel profile of the object vs. the means of its GT class and a
                           comparison class, and its similarity to both class means per layer.

Key numbers are shown directly in the figures (titles / curves), not in separate tables.

Start (default paths: data in the folder above the script, features next to the script):
  streamlit run 01T1/phase2_yolo_explorer.py

Note: in the Ultralytics version used, the predictions of predict() come from the head's one2many
branch (+ NMS); the score maps here therefore use exactly this branch.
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

st.set_page_config(page_title="YOLO26n – How does the model decide?", layout="wide")

IMGSZ = 640
N_LAYERS = 23  # 0..22, layer 23 = Detect head
SCALES = [  # name, stride, grid size, neck layer that feeds the head
    ("P3", 8, 80, 16),
    ("P4", 16, 40, 19),
    ("P5", 32, 20, 22),
]
BACKBONE_SCALES = [("P3", 4), ("P4", 6), ("P5", 10)]  # backbone output per scale (lateral inputs of the neck)
OFFSETS = [0, 80 * 80, 80 * 80 + 40 * 40]
KEY_LAYERS = {4: "Backbone P3", 6: "Backbone P4", 10: "Backbone P5",
              16: "Neck P3 → Head", 19: "Neck P4 → Head", 22: "Neck P5 → Head"}
VOC_TO_COCO = {"aeroplane": "airplane", "diningtable": "dining table", "motorbike": "motorcycle",
               "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}
COCO_TO_VOC = {v: k for k, v in VOC_TO_COCO.items()}
STATUS_COLORS = {"correct": "#2ca02c", "wrong_class": "#ff7f0e", "missed": "#d62728"}
STATUS_LABELS = {"correct": "Correct", "wrong_class": "Wrong class", "missed": "Missed"}
STATUS_SYMBOLS = {"correct": "circle", "wrong_class": "x", "missed": "diamond"}
BACKBONE_COLOR, NECK_COLOR = "#5b7db1", "#d9822b"
BOX_COLOR = "#00e5ff"
BOX = ["xmin", "ymin", "xmax", "ymax"]

# Paths: data (CSV, images, weights) lie one level above the script folder,
# e.g. Hauptteil-Tendrik/phase1_results.csv and Hauptteil-Tendrik/01T1/phase2_yolo_explorer.py.
# Features are searched in the script folder (output of phase2_extract_features.py of the same version).
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent
DEFAULT_WEIGHTS = DATA_ROOT / "yolo26n.pt" if (DATA_ROOT / "yolo26n.pt").exists() else "yolo26n.pt"

# Colour scales: activations opaque (transparency via the opacity slider in view 1);
# score and Grad-CAM maps transparent for low values so that the image stays visible
ACT_SCALE = "Inferno"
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


# ----------------------------------------------------------------------------- Model & preprocessing
def letterbox(img_bgr, size=IMGSZ):
    """Like Ultralytics LetterBox (verified: identical boxes/confidences as predict())."""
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


@st.cache_data(max_entries=64, show_spinner="Running YOLO26n …")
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
    acts = [feats[k][0].norm(dim=0).numpy() for k in range(N_LAYERS)]  # L2 norm over channels
    scores = preds["one2many"]["scores"][0].sigmoid().numpy()            # (80, 8400)
    return dict(acts=acts, scores=scores, lb=lb, rgb=img[:, :, ::-1].copy())


@st.cache_data(max_entries=128, show_spinner="Grad-CAM …")
def gradcam(image_path, weights, layer, cls_idx, anchor):
    """Grad-CAM: gradient of the class logit at one anchor cell w.r.t. the feature map of a layer."""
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


# ----------------------------------------------------------------------------- Geometry helpers
def to_lb(box, lb):
    return np.array(box, dtype=float) * lb["r"] + np.array([lb["left"], lb["top"]] * 2)


def cell_mask(S, box_lb):
    """Cells of an SxS grid that overlap the box (letterbox pixels); at least one."""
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
    """Global anchor indices (0..8399) whose cell centre lies in the box; otherwise the cell of the box centre."""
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


# ----------------------------------------------------------------------------- Plot building blocks
def axis_refs(fig, row, col):
    sp = fig.get_subplot(row, col)
    return sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")


def image_panel(fig, row, col, rgb, box, gray=False):
    """Image as background + GT box in a subplot (optionally greyscale so that heatmaps stand out)."""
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
    """Feature/score map as heatmap in original image coordinates (cells stay visible)."""
    S = z.shape[0]
    stride = IMGSZ / S
    z = z.astype(float).copy()
    z[~cell_mask(S, lb["valid"])] = np.nan  # hide letterbox padding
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
                                # mode/transition as for the slider: heatmaps cannot be cross-faded,
                                # with Plotly's default transition they disappear during playback
                                args=[None, dict(mode="immediate", fromcurrent=True,
                                                 frame=dict(duration=duration, redraw=True),
                                                 transition=dict(duration=0))]),
                           dict(label="⏸", method="animate",
                                args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False),
                                                   transition=dict(duration=0))])])]
    return sliders, menus


# ----------------------------------------------------------------------------- View 1: through the network
def fig_layer_flow(res, obj, info, alpha=0.6, gray=True):
    box = obj[BOX].to_numpy(float)
    box_lb = to_lb(box, res["lb"])
    ratios = [inbox_ratio(A, box_lb, res["lb"]) for A in res["acts"]]

    def title(k):
        i = info[k]
        cells = (box_lb[2] - box_lb[0]) / i["stride"], (box_lb[3] - box_lb[1]) / i["stride"]
        return (f"<b>Layer {k} · {i['stage']} · {i['type']}</b> · {i['H']}×{i['H']} cells (stride {i['stride']}), "
                f"{i['C']} channels · object ≈ {cells[0]:.1f}×{cells[1]:.1f} cells · "
                f"<b>box/image activation = {ratios[k]:.2f}</b>")

    cbar = dict(title=dict(text="relative<br>activation", side="top"), len=0.6, x=-0.01, xanchor="right", thickness=12)
    fig = make_subplots(1, 2, column_widths=[0.6, 0.4], horizontal_spacing=0.14,
                        subplot_titles=("Activation strength (L2 norm over all channels)",
                                        "How strongly does the object 'light up'? (box / image)"))
    fig.add_trace(heat(norm01(res["acts"][0], res["lb"]), res["lb"], ACT_SCALE, name="Activation",
                       opacity=alpha, showscale=True, cbar=cbar), 1, 1)
    image_panel(fig, 1, 1, res["rgb"], box, gray=gray)

    colors = [BACKBONE_COLOR if i["stage"] == "Backbone" else NECK_COLOR for i in info]
    hover = [f"L{k} {i['type']} {i['H']}×{i['H']}" for k, i in enumerate(info)]
    fig.add_trace(go.Scatter(x=list(range(N_LAYERS)), y=ratios, mode="lines+markers", name="box/image",
                             line=dict(color="#888"), marker=dict(color=colors, size=8), text=hover,
                             hovertemplate="%{text}<br>box/image %{y:.2f}<extra></extra>", showlegend=False), 1, 2)
    fig.add_trace(go.Scatter(x=[0], y=[ratios[0]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=BOX_COLOR, width=3))), 1, 2)
    fig.add_hline(y=1, line_dash="dash", line_color="#999", row=1, col=2,
                  annotation_text="= image average", annotation_position="bottom right")
    for x0, x1, lab, c in [(-0.5, 10.5, "Backbone", "rgba(91,125,177,0.10)"),
                           (10.5, 22.5, "Neck (FPN/PAN)", "rgba(217,130,43,0.10)")]:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=c, line_width=0, row=1, col=2,
                      annotation_text=lab, annotation_position="top left")
    # Relevant layers as dashed lines: backbone outputs P3/P4/P5 (L4, L6, L10) and the neck
    # layers that feed the head at P3/P4/P5 (L16, L19, L22) – the six layers analysed in the hypotheses
    xr2, yr2 = axis_refs(fig, 1, 2)
    for lines, color, prefix in ((BACKBONE_SCALES, BACKBONE_COLOR, ""),
                                 ([(nm, nl) for nm, _, _, nl in SCALES], NECK_COLOR, "→ ")):
        for nm, x in lines:
            fig.add_vline(x=x, line_dash="dash", line_width=1.5, line_color=color, row=1, col=2)
            fig.add_annotation(x=x, y=0.92, xref=xr2, yref=f"{yr2} domain", text=f"<b>{prefix}{nm}</b>",
                               showarrow=False, font=dict(size=11, color=color), bgcolor="rgba(255,255,255,0.8)")
    fig.update_xaxes(title="Layer (dashed: P3/P4/P5 in backbone and neck → head)", dtick=2, range=[-0.7, 22.7],
                     row=1, col=2)
    fig.update_yaxes(title="mean activation in box / in image", row=1, col=2)

    labels = [f"L{k}" for k in range(N_LAYERS)]
    fig.frames = [go.Frame(name=labels[k], traces=[0, 2],
                           data=[heat(norm01(res["acts"][k], res["lb"]), res["lb"], ACT_SCALE, name="Activation",
                                      opacity=alpha, showscale=True, cbar=cbar),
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
                        subplot_titles=[f"{KEY_LAYERS[k]} (L{k}) · box/image {ratios[k]:.2f}" for k in ks])
    for n, k in enumerate(ks):
        r, c = n // 3 + 1, n % 3 + 1
        fig.add_trace(heat(norm01(res["acts"][k], res["lb"]), res["lb"], ACT_SCALE, name=f"L{k}", opacity=alpha), r, c)
        image_panel(fig, r, c, res["rgb"], box, gray=gray)
    fig.update_layout(height=560, margin=dict(t=40, b=10))
    return fig


# ----------------------------------------------------------------------------- View 2: decision in the head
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
            titles.append(f"<b>{voc_name(names[c])}</b> · {nm} (stride {stride}) · max in box <b>{m:.2f}</b>")
    fig = make_subplots(2, 3, vertical_spacing=0.08, horizontal_spacing=0.02, subplot_titles=titles)
    for ri, c in enumerate((d["gt"], d["comp"])):
        for si, (nm, stride, S, _) in enumerate(SCALES):
            z = sc[c, OFFSETS[si]:OFFSETS[si] + S * S].reshape(S, S)
            fig.add_trace(heat(z, res["lb"], SCORE_SCALE, showscale=(ri == 0 and si == 2), name="Score",
                               cbar=dict(title="class<br>score", len=0.45, y=0.78)), ri + 1, si + 1)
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
    if d["comp"] not in top:  # always show the competing class
        top[-1] = d["comp"]
    top = np.array(sorted(top, key=lambda c: -s[c]))
    nm, stride, S, _ = SCALES[anchor_scale(a)]
    cols = ["#2ca02c" if c == d["gt"] else "#ff7f0e" if c == d["comp"] else "#9aa5b1" for c in top]
    fig = go.Figure(go.Bar(x=s[top][::-1], y=[voc_name(names[c]) for c in top][::-1], orientation="h",
                           marker_color=cols[::-1], text=[f"{v:.2f}" for v in s[top][::-1]],
                           textposition="outside"))
    fig.add_vline(x=conf_t, line_dash="dash", line_color="#666",
                  annotation_text=f"conf. threshold {conf_t}", annotation_position="top")
    fig.update_layout(title=f"Class vote at the strongest cell in the box ({nm}, stride {stride})<br>"
                            "<sup>green = GT class · orange = competitor · grey = others</sup>",
                      xaxis=dict(range=[0, 1.1], title="score (sigmoid)"), height=380, margin=dict(t=70))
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
        titles.append(f"Evidence for <b>{voc_name(names[c])}</b> (score {res['scores'][c, d['best_for'][c]]:.2f})"
                      f" · <b>{share:.0%}</b> of the evidence in the box")
    fig = make_subplots(1, 2, horizontal_spacing=0.02, subplot_titles=titles)
    for n, c in enumerate((d["gt"], d["comp"])):
        fig.add_trace(heat(cams[c], res["lb"], CAM_SCALE, name="Grad-CAM"), 1, n + 1)
        image_panel(fig, 1, n + 1, res["rgb"], box)
        x, y = anchor_xy(d["best_for"][c], res["lb"])
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(symbol="x-thin", size=14, line=dict(width=3, color="white"))), 1, n + 1)
    fig.update_layout(height=430, margin=dict(t=50, b=10),
                      title=f"Grad-CAM on layer {layer} ({info[layer]['type']}, {info[layer]['H']}×{info[layer]['H']})")
    return fig


# ----------------------------------------------------------------------------- View 3: representation space
@st.cache_data(persist="disk", show_spinner="UMAP per layer (once, then cached) …")
def aligned_umaps(features_dir, layers):
    import umap
    from scipy.linalg import orthogonal_procrustes
    from sklearn.preprocessing import normalize
    coords, prev = [], None
    for k in layers:
        X = normalize(np.load(Path(features_dir) / f"emb_L{k}.npy"))
        u = umap.UMAP(n_neighbors=20, min_dist=0.15, metric="cosine", random_state=42,
                      init=prev if prev is not None else "spectral").fit_transform(X)
        if prev is not None:  # align rotation/scale to the previous layer -> calm animation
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
    if color_by == "Class":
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
        txt = f"<b>{KEY_LAYERS.get(layers[i], f'L{layers[i]}')} (L{layers[i]})</b> · kNN class purity <b>{p:.0%}</b>"
        if not np.isnan(s):
            txt += f" · misclassified objects: <b>{s:.0%}</b> of their neighbours belong to the predicted class"
        return txt

    def sel_xy(i):
        r = np.where(m["obj_id"].to_numpy() == sel_id)[0]
        return ([C[i, r[0], 0]], [C[i, r[0], 1]]) if len(r) else ([], [])

    fig = make_subplots(1, 2, column_widths=[0.68, 0.32], horizontal_spacing=0.07,
                        subplot_titles=("RoI embeddings (UMAP, aligned layer by layer)",
                                        "Where do the classes separate?"))
    fig.add_trace(go.Scatter(x=C[0, :, 0], y=C[0, :, 1], ids=ids, mode="markers", showlegend=False,
                             marker=dict(color=colors, symbol=symbols, size=sizes, opacity=0.75,
                                         line=dict(width=0)), customdata=custom,
                             hovertemplate="Object %{customdata[0]} · image %{customdata[1]}<br>GT: %{customdata[2]}"
                                           " · status: %{customdata[3]} · prediction: %{customdata[4]}<extra></extra>"),
                  1, 1)
    xs = list(range(len(layers)))
    lab = [f"L{L}" for L in layers]
    fig.add_trace(go.Scatter(x=xs, y=[s[0] for s in stats], mode="lines+markers", name="kNN purity",
                             line=dict(color="#5b7db1")), 1, 2)
    fig.add_trace(go.Scatter(x=xs, y=[s[1] for s in stats], mode="lines+markers",
                             name="misclassified: neighbours from predicted class", line=dict(color="#ff7f0e")), 1, 2)
    fig.add_trace(go.Scatter(x=[0], y=[stats[0][0]], mode="markers", showlegend=False, hoverinfo="skip",
                             marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color="#111", width=3))), 1, 2)
    sx, sy = sel_xy(0)
    fig.add_trace(go.Scatter(x=sx, y=sy, mode="markers", name=f"selected object {sel_id}", hoverinfo="skip",
                             marker=dict(size=22, color="rgba(0,0,0,0)", line=dict(color=BOX_COLOR, width=3))), 1, 1)
    for c in cats:  # legend
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=STATUS_LABELS.get(c, c),
                                 marker=dict(color=cmap[c], size=9)), 1, 1)
    for s_, sym in STATUS_SYMBOLS.items():
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"shape: {STATUS_LABELS[s_]}",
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


@st.cache_data(show_spinner="Channel profiles …")
def channel_profiles(features_dir, layer, cls, status, min_n=5):
    """Channels z-scored over all objects; class means over correctly detected objects only."""
    X = np.load(Path(features_dir) / f"emb_L{layer}.npy").astype(np.float32)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    cls, ok = np.array(cls), np.array(status) == "correct"
    means, counts = {}, {}
    for c in np.unique(cls):
        sel = (cls == c) & ok
        if sel.sum() >= min_n:
            means[c], counts[c] = Z[sel].mean(0), int(sel.sum())
    return Z, means, counts


def class_mean_without(z, c, means, counts, obj_cls, obj_status):
    """Class mean, leaving the selected object out if it is part of it."""
    if c == obj_cls and obj_status == "correct" and counts[c] > 1:
        return (means[c] * counts[c] - z) / (counts[c] - 1)
    return means[c]


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def fig_channels(z, m_gt, m_cmp, gt, cmp_, layer, layers, sims, sel_id):
    order = np.argsort(m_cmp - m_gt)  # left: typical for GT class, right: typical for comparison class
    rows = [f"object {sel_id}", f"mean {gt} (GT)", f"mean {cmp_}"]
    Zp = np.vstack([z, m_gt, m_cmp])[:, order]
    fig = make_subplots(1, 2, column_widths=[0.66, 0.34], horizontal_spacing=0.13,
                        subplot_titles=(f"Channel profile at {KEY_LAYERS.get(layer, f'L{layer}')} (L{layer})",
                                        "Similarity to the class means per layer"))
    fig.add_trace(go.Heatmap(z=Zp, y=rows, x=list(range(len(order))), customdata=np.tile(order, (3, 1)),
                             colorscale="RdBu_r", zmid=0, zmin=-2, zmax=2,
                             colorbar=dict(title="z", x=0.585, xanchor="left", len=0.9, thickness=12),
                             hovertemplate="%{y}<br>channel %{customdata}: z = %{z:.2f}<extra></extra>"), 1, 1)
    split = int(np.searchsorted((m_cmp - m_gt)[order], 0))
    fig.add_vline(x=split - 0.5, line=dict(color="#333", dash="dash", width=1), row=1, col=1)
    for x, txt, anchor in ((0, f"← more {gt}", "left"), (len(order) - 1, f"more {cmp_} →", "right")):
        fig.add_annotation(x=x, y=-0.03, xref="x", yref="y domain", yanchor="top", xanchor=anchor,
                           text=txt, showarrow=False, font=dict(size=12))
    xs = [f"L{L}" for L in layers]
    fig.add_trace(go.Scatter(x=xs, y=[s[0] for s in sims], mode="lines+markers", name=f"to {gt} (GT)",
                             line=dict(color="#2F5D95")), 1, 2)
    fig.add_trace(go.Scatter(x=xs, y=[s[1] for s in sims], mode="lines+markers", name=f"to {cmp_}",
                             line=dict(color="#d9822b")), 1, 2)
    fig.add_vline(x=layers.index(layer), line=dict(color="#999", dash="dot", width=1), row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_xaxes(title_text="channels, sorted by class difference", title_standoff=28, showticklabels=False,
                     ticks="", row=1, col=1)
    fig.update_yaxes(title_text="cosine (z-scored channels)", row=1, col=2)
    fig.update_layout(height=380, margin=dict(t=70, b=60, l=130), legend=dict(orientation="h", y=-0.2, x=0.68))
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

st.title("YOLO26n – How does the model make its decisions?")

with st.sidebar:
    st.header("Select object")
    stat = st.multiselect("Status", list(STATUS_LABELS), default=["wrong_class", "missed"],
                          format_func=STATUS_LABELS.get)
    classes = st.multiselect("GT class", sorted(df["cls"].unique()))
    if "size_bucket" in df:
        sizes = st.multiselect("Size", ["small", "medium", "large"])
    else:
        sizes = []
    f = df[df["status"].isin(stat or list(STATUS_LABELS))]
    if classes:
        f = f[f["cls"].isin(classes)]
    if sizes:
        f = f[f["size_bucket"].isin(sizes)]
    st.caption(f"{len(f)} objects")
    direct = st.number_input("… or enter an object ID directly (e.g. from view 3)", min_value=-1,
                             max_value=int(df["obj_id"].max()), value=-1)
    if direct >= 0:
        obj = df[df["obj_id"] == direct].iloc[0]
    elif len(f):
        oid = st.selectbox("Object", f["obj_id"].tolist(), format_func=lambda i: (
            lambda r: f"#{i} · {r['image']} · {r['cls']} → {r['det_cls'] if isinstance(r['det_cls'], str) else '–'}"
                      f" ({STATUS_LABELS.get(r['status'], r['status'])})")(df.loc[df['obj_id'] == i].iloc[0]))
        obj = df[df["obj_id"] == oid].iloc[0]
    else:
        st.stop()

img_path = str(Path(args.img_dir) / f"{obj['image']}.jpg")
if not Path(img_path).exists():
    st.error(f"Image not found: {img_path}")
    st.stop()
res = analyse_image(img_path, args.weights)
pred = obj["det_cls"] if isinstance(obj["det_cls"], str) else "–"
st.markdown(f"**Object #{obj['obj_id']}** · image `{obj['image']}` · GT **{obj['cls']}** · prediction **{pred}** · "
            f"status **{STATUS_LABELS.get(obj['status'], obj['status'])}**"
            + (f" · size {obj['size_bucket']}" if "size_bucket" in obj else ""))

tab1, tab2, tab3 = st.tabs(["1 · Through the network", "2 · Decision in the head", "3 · Representation space"])

with tab1:
    c1, c2 = st.columns([0.7, 0.3])
    alpha = c1.slider("Heatmap opacity", 0.0, 1.0, 0.6, 0.05,
                      help="0 = image only, 1 = heatmap only")
    gray = c2.toggle("Greyscale image", value=True)
    fig, ratios = fig_layer_flow(res, obj, info, alpha, gray)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Bright cells = strong activation (normalised to 0–1 per layer). Early layers respond to edges, "
               "later ones to whole objects. The cell size shows the resolution of the layer: a small object is "
               "often smaller than one cell on P5 (stride 32). Right: dashed lines mark the backbone outputs "
               "P3/P4/P5 (blue) and the neck layers that feed the head (orange). If the curve is below 1, the object "
               "'lights up' less than the image average – it fades out in feature space.")
    st.plotly_chart(fig_key_layers(res, obj, ratios, alpha, gray), use_container_width=True)

with tab2:
    d = decision_data(res, obj, name2idx, names)
    st.plotly_chart(fig_head_maps(res, obj, d, names), use_container_width=True)
    st.caption("Top row: GT class, bottom row: competing class (prediction or strongest other class). "
               "Each column is one scale of the head. This shows *which scale* takes over the object and where the "
               "competing class wins. ✕ = strongest cell of this class in the box.")
    c1, c2 = st.columns([0.35, 0.65])
    with c1:
        st.plotly_chart(fig_vote(res, d, names), use_container_width=True)
    with c2:
        default = SCALES[anchor_scale(d["a_best"])][3]
        layer = st.select_slider("Grad-CAM layer", options=list(range(N_LAYERS)), value=default,
                                 format_func=lambda k: f"L{k} {info[k]['type']} ({info[k]['stage']})")
        cams = {c: gradcam(img_path, args.weights, layer, c, d["best_for"][c]) for c in (d["gt"], d["comp"])}
        st.plotly_chart(fig_gradcam(res, obj, d, names, cams, layer, info), use_container_width=True)
    st.caption("Grad-CAM: which image regions increase the score of each class at its strongest cell? "
               "A low share inside the box means the decision relies on context/background. Not meaningful if the "
               "score is ≈ 0 (no gradient, only noise) or if the box fills almost the whole image.")

with tab3:
    layers = [k for k in KEY_LAYERS if (feat_dir / f"emb_L{k}.npy").exists()]
    if not layers or "obj_id" not in df or not (feat_dir / "meta.csv").exists():
        st.info("For this view, run `phase2_extract_features.py` first (folder --features).")
    else:
        c1, c2, c3 = st.columns(3)
        emb_cls = c1.multiselect("Classes in the space", sorted(df["cls"].unique()), default=[
            c for c in ("chair", "sofa") if c in set(df["cls"])])
        emb_stat = c2.multiselect("Status in the space", list(STATUS_LABELS), default=list(STATUS_LABELS),
                                  format_func=STATUS_LABELS.get)
        color_by = c3.radio("Colour", ["Class", "Status"], horizontal=True)
        mask = df["status"].isin(emb_stat) & (df["cls"].isin(emb_cls) if emb_cls else True)
        sub = tuple(np.where(mask)[0].tolist())
        if len(sub) < 3:
            st.warning("Too few objects for this selection.")
        else:
            coords = aligned_umaps(str(feat_dir), tuple(layers))
            m = df.iloc[list(sub)]
            stats = knn_stats(str(feat_dir), tuple(layers), sub, tuple(m["cls"]), tuple(m["status"]),
                              tuple(m["det_cls"].where(m["det_cls"].notna(), None)))
            st.plotly_chart(fig_embedding(df, coords, layers, list(sub), stats, int(obj["obj_id"]), color_by),
                            use_container_width=True)
            st.caption("Each point is one GT object; ▶ plays the layers. The UMAP is computed on all objects, "
                       "the purity (share of the 10 nearest neighbours with the same class) only on the selection. "
                       "The cyan ring marks the object selected on the left.")

        # ---- Channel view: does the selected object look like its own class or like the competing one?
        st.subheader("Which channels respond? Object vs. class means")
        pos = int(np.where(df["obj_id"].to_numpy() == int(obj["obj_id"]))[0][0])
        cls_t, stat_t = tuple(df["cls"]), tuple(df["status"])
        gt = obj["cls"]
        profiles = {L: channel_profiles(str(feat_dir), L, cls_t, stat_t) for L in layers}
        valid = sorted(c for c in profiles[layers[0]][1] if c != gt)
        if gt not in profiles[layers[0]][1] or not valid:
            st.info("Too few correctly detected objects of this class for a class mean.")
        else:
            ref_L = 19 if 19 in layers else layers[-1]
            Zr, mr, nr = profiles[ref_L]
            zr = Zr[pos]
            if isinstance(obj["det_cls"], str) and obj["det_cls"] in valid:
                default_cmp = obj["det_cls"]  # misclassified: compare with the predicted class
            else:  # otherwise: the closest other class at neck P4
                default_cmp = max(valid, key=lambda c: cos(zr, mr[c]))
            c1, c2 = st.columns(2)
            cmp_ = c1.selectbox("Compare with class", valid, index=valid.index(default_cmp),
                                help="Default: the predicted class for misclassified objects, "
                                     "otherwise the most similar other class at neck P4.")
            layer_c = c2.select_slider("Layer", options=layers, value=ref_L,
                                       format_func=lambda L: f"L{L} {KEY_LAYERS.get(L, '')}")
            sims = []
            for L in layers:
                Z_, m_, n_ = profiles[L]
                z_ = Z_[pos]
                sims.append((cos(z_, class_mean_without(z_, gt, m_, n_, gt, obj["status"])),
                             cos(z_, class_mean_without(z_, cmp_, m_, n_, gt, obj["status"]))))
            Z_, m_, n_ = profiles[layer_c]
            z_ = Z_[pos]
            m_gt = class_mean_without(z_, gt, m_, n_, gt, obj["status"])
            st.plotly_chart(fig_channels(z_, m_gt, m_[cmp_], gt, cmp_, layer_c, layers, sims,
                                         int(obj["obj_id"])), use_container_width=True)
            s_gt, s_cmp = sims[layers.index(layer_c)]
            closer = gt if s_gt >= s_cmp else cmp_
            st.markdown(f"At L{layer_c} the object is closer to **{closer}** "
                        f"(cosine to {gt}: {s_gt:.2f}, to {cmp_}: {s_cmp:.2f}).")
            st.caption("Each column is one channel of the RoI embedding, z-scored over all objects "
                       "(red = above average, blue = below). Class means use correctly detected objects only "
                       f"({n_[gt]} × {gt}, {n_[cmp_]} × {cmp_}); the selected object is left out of its own class "
                       "mean. Channels are sorted so that those typical for the GT class are on the left and those "
                       "typical for the comparison class on the right; channels in between are shared. If the "
                       "object's row matches the bottom row more than the middle one, it 'looks like' the other "
                       "class in this layer.")
