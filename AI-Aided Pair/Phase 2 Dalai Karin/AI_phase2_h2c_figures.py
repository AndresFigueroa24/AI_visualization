"""
Phase II – Diagramme zu Hypothese H2-C:
  "Verwechslungen zwischen ähnlichen VOC-Klassen entstehen, weil ihre Repräsentationen im
   Neck überlappen und das Modell gemeinsame grobe Merkmale (Fell, Silhouette) statt
   klassentypischer Teile (Ohren, Schnauze, Hufe) nutzt."

Drei Diagramme (je eine HTML-Datei, plus CSV-Tabellen) in <Skript-Ordner>/h2c/:
  1_pairs.html    Systematisch?  – Fehlklassifikationen nach Paar (GT → Vorhersage),
                                   eingefärbt nach Ähnlichkeitsgruppe.
  2_overlap.html  Überlappung?   – pro Klassenpaar: Überlappung im Repräsentationsraum (kNN, x)
                                   vs. Verwechslungsrate in Phase I (y), ein Panel pro Layer,
                                   Spearman-ρ im Titel.
  3_gradcam.html  Welche Merkmale? – Grad-CAM für wahre und vorhergesagte Klasse nebeneinander,
                                   auf die Box gezoomt; Korrelation der beiden Karten und
                                   Evidenzanteil in der Box.

Voraussetzung: features/ aus AI_phase2_extract_features.py (meta.csv + emb_L*.npy).

Aufruf (Standardpfade wie bei den anderen Phase-II-Skripten):
  python AI_phase2_h2c_figures.py
  python AI_phase2_h2c_figures.py --cases 123 456 789     # eigene Fälle für Grad-CAM
  python AI_phase2_h2c_figures.py --no-cam                 # nur Diagramme 1 und 2 (ohne Modell)

Definitionen:
  Überlappung(A→B) = mittlerer Anteil der k=10 nächsten Nachbarn (Kosinus, alle Objekte) eines
                     A-Objekts, die GT-Klasse B haben. Abfrage-Objekte standardmäßig nur
                     *korrekt erkannte* (--query correct), damit die Fehlklassifizierten selbst
                     den Zusammenhang nicht künstlich erzeugen.
  Lift             = Überlappung / Zufallserwartung (Anteil von B an allen Objekten);
                     Paarwert = Mittel aus A→B und B→A. 1 = wie Zufall.
  Verwechslungsrate = (#A als B + #B als A) / (#A + #B), aus Phase I.
  Grad-CAM         = standardmäßig auf L16 (Neck P3, Stride 8): feinstes Gitter und – anders als
                     L19/L22 – Vorgänger aller drei Head-Skalen, d. h. der Gradient existiert für
                     jede Ankerzelle.
"""
import argparse
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_ROOT = SCRIPT_DIR.parent
DEFAULT_WEIGHTS = DATA_ROOT / "yolo26n.pt" if (DATA_ROOT / "yolo26n.pt").exists() else "yolo26n.pt"

LAYER_NAMES = {4: "Backbone P3", 6: "Backbone P4", 10: "Backbone P5",
               16: "Neck P3 → Head", 19: "Neck P4 → Head", 22: "Neck P5 → Head"}
# Ähnlichkeitsgruppen laut Hypothese (+ Fahrzeuge als Vergleich) – bei Bedarf anpassen
GROUPS = {
    "Tiere (Vierbeiner)": {"cat", "dog", "cow", "horse", "sheep"},
    "Möbel": {"chair", "sofa", "diningtable"},
    "Fahrzeuge": {"bus", "car", "train", "motorbike", "bicycle"},
}
GROUP_COLORS = {"Tiere (Vierbeiner)": "#d9822b", "Möbel": "#5b7db1", "Fahrzeuge": "#2ca02c", "andere": "#9aa5b1"}
BOX = ["xmin", "ymin", "xmax", "ymax"]

IMGSZ = 640
SCALES = [(8, 80), (16, 40), (32, 20)]  # Stride, Gittergröße
OFFSETS = [0, 80 * 80, 80 * 80 + 40 * 40]
VOC_TO_COCO = {"aeroplane": "airplane", "diningtable": "dining table", "motorbike": "motorcycle",
               "pottedplant": "potted plant", "sofa": "couch", "tvmonitor": "tv"}
CAM_SCALE = [[0, "rgba(0,0,0,0)"], [0.3, "rgba(200,30,60,0.3)"], [0.7, "rgba(255,120,0,0.7)"],
             [1, "rgba(255,255,120,0.95)"]]


def group_of(a, b):
    for g, s in GROUPS.items():
        if a in s and b in s:
            return g
    return "andere"


def save(fig, path):
    fig.write_html(path, include_plotlyjs="directory")
    print("->", path)


# ----------------------------------------------------------------------------- 1. Paare
def fig_pairs(wc):
    cnt = wc.groupby(["cls", "det_cls"]).size().reset_index(name="n")
    cnt["group"] = [group_of(a, b) for a, b in zip(cnt["cls"], cnt["det_cls"])]
    cnt["label"] = cnt["cls"] + " → " + cnt["det_cls"]
    cnt = cnt.sort_values(["n", "label"], ascending=[True, False])
    n_sim = cnt.loc[cnt["group"] != "andere", "n"].sum()

    fig = go.Figure()
    for g, c in GROUP_COLORS.items():
        sub = cnt[cnt["group"] == g]
        if len(sub):
            fig.add_bar(x=sub["n"], y=sub["label"], orientation="h", name=g, marker_color=c,
                        text=sub["n"], textposition="outside")
    fig.update_layout(
        title=f"Fehlklassifikationen nach Paar (GT → Vorhersage) · {n_sim} von {len(wc)} "
              f"({n_sim / max(len(wc), 1):.0%}) innerhalb einer Ähnlichkeitsgruppe",
        xaxis_title="Anzahl Objekte", yaxis=dict(categoryorder="array", categoryarray=cnt["label"].tolist()),
        height=max(380, 24 * len(cnt) + 140), legend=dict(orientation="h", y=-0.12), margin=dict(l=160))
    return fig, cnt


# ----------------------------------------------------------------------------- 2. Überlappung
def knn_indices(X, k, chunk=2048):
    X = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
    N = len(X)
    idx = np.empty((N, k), dtype=np.int64)
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        S = X[s:e] @ X.T
        S[np.arange(e - s), np.arange(s, e)] = -np.inf  # sich selbst ausschließen
        idx[s:e] = np.argpartition(-S, k, axis=1)[:, :k]
    return idx


def pair_table(meta, wc, feat_dir, layers, k, query, min_n):
    classes = sorted(meta["cls"].unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = meta["cls"].map(ci).to_numpy()
    N, C = len(meta), len(classes)
    n_cls = np.bincount(y, minlength=C)
    chance = n_cls / N
    qmask = (meta["status"] == "correct").to_numpy() if query == "correct" else np.ones(N, bool)

    conf = np.zeros((C, C))
    for a, b in zip(wc["cls"], wc["det_cls"]):
        if b in ci:
            conf[ci[a], ci[b]] += 1

    M = {}
    for L in layers:
        idx = knn_indices(np.load(feat_dir / f"emb_L{L}.npy"), k)
        share = np.zeros((N, C))
        for j in range(k):
            np.add.at(share, (np.arange(N), y[idx[:, j]]), 1 / k)
        M[L] = np.array([share[qmask & (y == c)].mean(0) if (qmask & (y == c)).any() else np.zeros(C)
                         for c in range(C)])

    rows = []
    for a, b in itertools.combinations(range(C), 2):
        if n_cls[a] < min_n or n_cls[b] < min_n:
            continue
        r = dict(pair=f"{classes[a]} / {classes[b]}", cls_a=classes[a], cls_b=classes[b],
                 n_a=n_cls[a], n_b=n_cls[b], group=group_of(classes[a], classes[b]),
                 n_conf=int(conf[a, b] + conf[b, a]), conf_rate=(conf[a, b] + conf[b, a]) / (n_cls[a] + n_cls[b]),
                 chance_a=chance[a], chance_b=chance[b])
        for L in layers:
            r[f"share_ab_L{L}"] = M[L][a, b]  # Anteil B-Nachbarn bei A-Objekten
            r[f"share_ba_L{L}"] = M[L][b, a]
            r[f"lift_L{L}"] = (M[L][a, b] / chance[b] + M[L][b, a] / chance[a]) / 2
        rows.append(r)
    return pd.DataFrame(rows)


def fig_overlap(pairs, layers, query):
    ncol = 3
    nrow = int(np.ceil(len(layers) / ncol))
    rhos = {}
    for L in layers:
        rho, p = spearmanr(pairs[f"lift_L{L}"], pairs["conf_rate"])
        rhos[L] = (rho, p)
    fig = make_subplots(nrow, ncol, shared_yaxes=True, horizontal_spacing=0.04, vertical_spacing=0.14,
                        subplot_titles=[f"{LAYER_NAMES.get(L, f'L{L}')} (L{L}) · ρ = {rhos[L][0]:.2f}"
                                        f" (p = {rhos[L][1]:.3f})" for L in layers])
    for i, L in enumerate(layers):
        r, c = i // ncol + 1, i % ncol + 1
        for g, col in GROUP_COLORS.items():
            sub = pairs[pairs["group"] == g]
            if not len(sub):
                continue
            lift = sub[f"lift_L{L}"].to_numpy()
            fig.add_trace(go.Scatter(
                x=np.maximum(lift, 0.1), y=100 * sub["conf_rate"], mode="markers+text", name=g,
                legendgroup=g, showlegend=(i == 0),
                text=np.where(sub["n_conf"] > 0, sub["pair"], ""), textposition="top center",
                textfont=dict(size=9),
                marker=dict(color=col, size=6 + 2 * np.sqrt(sub["n_conf"]), opacity=0.8 if g != "andere" else 0.45),
                customdata=np.column_stack([sub["pair"], sub["n_conf"], sub["n_a"] + sub["n_b"], lift]),
                hovertemplate="%{customdata[0]}<br>Lift %{customdata[3]:.2f}× · Verwechslungen "
                              "%{customdata[1]} / %{customdata[2]}<extra></extra>"), r, c)
        fig.add_vline(x=1, line_dash="dash", line_color="#999", row=r, col=c)
        fig.update_xaxes(type="log", title="Überlappung (× Zufall)" if r == nrow else None, row=r, col=c)
    fig.update_yaxes(title="Verwechslungsrate Phase I (%)", col=1)
    q = "korrekt erkannte Objekte" if query == "correct" else "alle Objekte"
    fig.update_layout(
        title="Erklärt die Überlappung im Repräsentationsraum die Verwechslungen?<br><sup>Ein Punkt pro "
              f"Klassenpaar · x: Anteil der 10 nächsten Nachbarn aus der jeweils anderen Klasse, relativ zum "
              f"Zufall (Abfrage: {q}; < 0.1 auf 0.1 gesetzt) · Strichlinie = Zufall · Punktgröße = Anzahl "
              f"Verwechslungen</sup>",
        height=430 * nrow + 120, legend=dict(orientation="h", y=-0.12))
    return fig, rhos


# ----------------------------------------------------------------------------- 3. Grad-CAM
def letterbox(img_bgr, size=IMGSZ):
    import torch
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


def to_lb(box, lb):
    return np.array(box, dtype=float) * lb["r"] + np.array([lb["left"], lb["top"]] * 2)


def cell_mask(S, box_lb):
    s = S / IMGSZ
    x1, y1, x2, y2 = (v * s for v in box_lb)
    c1, r1 = int(np.clip(np.floor(x1), 0, S - 1)), int(np.clip(np.floor(y1), 0, S - 1))
    c2, r2 = int(np.clip(np.ceil(x2), c1 + 1, S)), int(np.clip(np.ceil(y2), r1 + 1, S))
    m = np.zeros((S, S), bool)
    m[r1:r2, c1:c2] = True
    return m


def inbox_anchors(box_lb):
    out = []
    for (stride, S), off in zip(SCALES, OFFSETS):
        c = (np.arange(S) + 0.5) * stride
        cols = np.where((c >= box_lb[0]) & (c <= box_lb[2]))[0]
        rows = np.where((c >= box_lb[1]) & (c <= box_lb[3]))[0]
        if len(cols) == 0 or len(rows) == 0:
            cx, cy = (box_lb[0] + box_lb[2]) / 2, (box_lb[1] + box_lb[3]) / 2
            cols, rows = [int(np.clip(cx // stride, 0, S - 1))], [int(np.clip(cy // stride, 0, S - 1))]
        out += [off + r * S + c for r in rows for c in cols]
    return np.array(out)


def anchor_xy(a, lb):
    si = max(i for i, off in enumerate(OFFSETS) if a >= off)
    stride, S = SCALES[si]
    r_, c_ = divmod(a - OFFSETS[si], S)
    return ((c_ + 0.5) * stride - lb["left"]) / lb["r"], ((r_ + 0.5) * stride - lb["top"]) / lb["r"]


def gradcam(model, x, layer, cls_idx, anchor):
    import torch
    store = {}

    def hook(m, i, o):
        o.retain_grad()
        store["a"] = o

    h = model.model[layer].register_forward_hook(hook)
    try:
        with torch.enable_grad():
            _, preds = model(x.clone().requires_grad_(True))
            preds["one2many"]["scores"][0, cls_idx, anchor].backward()
    finally:
        h.remove()
    a, g = store["a"][0].detach(), store["a"].grad[0]
    return torch.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0)).numpy()


def heat(z, lb, name):
    S = z.shape[0]
    stride = IMGSZ / S
    z = z.astype(float).copy()
    z[~cell_mask(S, lb["valid"])] = np.nan
    return go.Heatmap(z=z, x0=(0.5 * stride - lb["left"]) / lb["r"], dx=stride / lb["r"],
                      y0=(0.5 * stride - lb["top"]) / lb["r"], dy=stride / lb["r"], zmin=0, zmax=1,
                      colorscale=CAM_SCALE, showscale=False, zsmooth=False, name=name,
                      hovertemplate=f"{name} %{{z:.2f}}<extra></extra>")


def image_panel(fig, row, col, rgb, box, crop):
    sp = fig.get_subplot(row, col)
    xr, yr = sp.xaxis.plotly_name.replace("axis", ""), sp.yaxis.plotly_name.replace("axis", "")
    h, w = rgb.shape[:2]
    fig.add_layout_image(dict(source=Image.fromarray(rgb), xref=xr, yref=yr, x=0, y=0, sizex=w, sizey=h,
                              xanchor="left", yanchor="top", sizing="stretch", layer="below"))
    fig.add_shape(type="rect", x0=box[0], y0=box[1], x1=box[2], y1=box[3], xref=xr, yref=yr,
                  line=dict(color="#00e5ff", width=2))
    fig.update_xaxes(range=[crop[0], crop[2]], visible=False, constrain="domain", row=row, col=col)
    fig.update_yaxes(range=[crop[3], crop[1]], visible=False, scaleanchor=xr, constrain="domain", row=row, col=col)


def run_gradcam(cases, args):
    from ultralytics import YOLO
    import torch
    model = YOLO(args.weights).model.float().eval()
    name2idx = {n: i for i, n in model.names.items()}
    coco = lambda c: name2idx[VOC_TO_COCO.get(c, c)]

    results, panels = [], []
    for _, r in cases.iterrows():
        img = cv2.imread(str(Path(args.img_dir) / f"{r['image']}.jpg"))
        if img is None:
            print("Bild fehlt:", r["image"])
            continue
        x, lb = letterbox(img)
        with torch.no_grad():
            _, preds = model(x)
        sc = preds["one2many"]["scores"][0].sigmoid().numpy()
        box = r[BOX].to_numpy(float)
        blb = to_lb(box, lb)
        anc = inbox_anchors(blb)
        out = dict(obj_id=r["obj_id"], image=r["image"], gt=r["cls"], pred=r["det_cls"], layer=args.cam_layer)
        cams = {}
        for role, cname in (("gt", r["cls"]), ("pred", r["det_cls"])):
            c = coco(cname)
            a = int(anc[sc[c, anc].argmax()])
            cam = gradcam(model, x, args.cam_layer, c, a)
            S = cam.shape[0]
            v, m = cell_mask(S, lb["valid"]), cell_mask(S, blb)
            out[f"score_{role}"] = float(sc[c, a])
            out[f"in_box_{role}"] = float(cam[m].sum() / (cam[v].sum() + 1e-9))
            cams[role] = (cam, a)
        (cg, _), (cp, _) = cams["gt"], cams["pred"]
        v = cell_mask(cg.shape[0], lb["valid"])
        out["cam_corr"] = float(np.corrcoef(cg[v], cp[v])[0, 1]) if cg[v].std() > 0 and cp[v].std() > 0 else np.nan
        results.append(out)
        panels.append((r, img[:, :, ::-1].copy(), lb, box, cams, out))

    n = len(panels)
    titles = []
    for r, *_, o in panels:
        titles += [f"<b>#{o['obj_id']}: {o['gt']} → {o['pred']}</b> · CAM-Korrelation r = {o['cam_corr']:.2f}",
                   f"Evidenz für <b>{o['gt']}</b> (wahr, Score {o['score_gt']:.2f}) · {o['in_box_gt']:.0%} in Box",
                   f"Evidenz für <b>{o['pred']}</b> (vorhergesagt, Score {o['score_pred']:.2f}) · "
                   f"{o['in_box_pred']:.0%} in Box"]
    fig = make_subplots(n, 3, horizontal_spacing=0.02, vertical_spacing=0.06 / max(n / 4, 1),
                        subplot_titles=titles)
    for i, (r, rgb, lb, box, cams, o) in enumerate(panels):
        h, w = rgb.shape[:2]
        mx, my = 0.25 * (box[2] - box[0]), 0.25 * (box[3] - box[1])
        crop = (max(0, box[0] - mx), max(0, box[1] - my), min(w, box[2] + mx), min(h, box[3] + my))
        for col in (1, 2, 3):
            if col > 1:
                cam, a = cams["gt" if col == 2 else "pred"]
                fig.add_trace(heat(cam / (cam.max() + 1e-9), lb, "Grad-CAM"), i + 1, col)
                ax, ay = anchor_xy(a, lb)
                fig.add_trace(go.Scatter(x=[ax], y=[ay], mode="markers", showlegend=False, hoverinfo="skip",
                                         marker=dict(symbol="x-thin", size=14, line=dict(width=3, color="white"))),
                              i + 1, col)
            image_panel(fig, i + 1, col, rgb, box, crop)
    fig.update_annotations(font_size=12)
    fig.update_layout(
        title=f"Worauf stützen sich wahre und vorhergesagte Klasse? Grad-CAM auf L{args.cam_layer}"
              "<br><sup>Auf die GT-Box (türkis) gezoomt · ✕ = stärkste Zelle der Klasse in der Box · "
              "hohe CAM-Korrelation = beide Klassen werden aus denselben Bildregionen begründet</sup>",
        height=340 * n + 120, margin=dict(t=110, b=20))
    return fig, pd.DataFrame(results)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=str(SCRIPT_DIR / "features"))
    ap.add_argument("--img-dir", default=str(DATA_ROOT / "VOC2007" / "JPEGImages"))
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--out", default=str(SCRIPT_DIR / "h2c"))
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYER_NAMES))
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--query", choices=["correct", "all"], default="correct")
    ap.add_argument("--min-n", type=int, default=5, help="Mindestanzahl GT-Objekte je Klasse für ein Paar")
    ap.add_argument("--focus-layer", type=int, default=19, help="Layer für die Zahlen in der Konsolenausgabe")
    ap.add_argument("--cam-layer", type=int, default=16)
    ap.add_argument("--n-cases", type=int, default=4)
    ap.add_argument("--cases", type=int, nargs="*", help="obj_ids für Grad-CAM (sonst: größte Fälle in Gruppen)")
    ap.add_argument("--no-cam", action="store_true")
    args = ap.parse_args()

    feat_dir, out = Path(args.features), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(feat_dir / "meta.csv", dtype={"image": str})
    meta["image"] = meta["image"].str.strip().str.zfill(6)
    wc = meta[(meta["status"] == "wrong_class") & meta["det_cls"].notna()]
    layers = [L for L in args.layers if (feat_dir / f"emb_L{L}.npy").exists()]

    # 1
    fig, cnt = fig_pairs(wc)
    save(fig, out / "1_pairs.html")
    cnt.to_csv(out / "pairs_counts.csv", index=False)

    # 2
    pairs = pair_table(meta, wc, feat_dir, layers, args.k, args.query, args.min_n)
    fig, rhos = fig_overlap(pairs, layers, args.query)
    save(fig, out / "2_overlap.html")
    pairs.to_csv(out / "pairs_overlap.csv", index=False)

    print("\nSpearman ρ (Lift vs. Verwechslungsrate, über", len(pairs), "Paare):")
    for L in layers:
        print(f"  L{L:<3} {LAYER_NAMES.get(L, ''):<16} ρ = {rhos[L][0]:.2f}  p = {rhos[L][1]:.3f}")
    F = args.focus_layer if args.focus_layer in layers else layers[-1]
    top = pairs[pairs["n_conf"] > 0].sort_values("n_conf", ascending=False)
    print(f"\nVerwechselte Paare, L{F} (Anteil Nachbarn aus der anderen Klasse vs. Zufall):")
    for _, r in top.iterrows():
        print(f"  {r['pair']:<22} {r['n_conf']:>2} Fehler · {r['cls_a']}→{r['cls_b']}: "
              f"{r[f'share_ab_L{F}']:.0%} (Zufall {r['chance_b']:.0%}) · {r['cls_b']}→{r['cls_a']}: "
              f"{r[f'share_ba_L{F}']:.0%} (Zufall {r['chance_a']:.0%}) · Lift {r[f'lift_L{F}']:.1f}×")

    # 3
    if not args.no_cam:
        if args.cases:
            cases = meta[meta["obj_id"].isin(args.cases)]
        else:
            cases = wc[[group_of(a, b) != "andere" for a, b in zip(wc["cls"], wc["det_cls"])]]
        cases = cases.assign(area=(cases["xmax"] - cases["xmin"]) * (cases["ymax"] - cases["ymin"]))
        cases = cases.sort_values("area", ascending=False).head(len(cases) if args.cases else args.n_cases)
        if len(cases):
            fig, res = run_gradcam(cases, args)
            save(fig, out / "3_gradcam.html")
            res.to_csv(out / "gradcam_cases.csv", index=False)
            print("\nGrad-CAM-Fälle:")
            print(res.round(2).to_string(index=False))
        else:
            print("Keine passenden Fälle für Grad-CAM.")


if __name__ == "__main__":
    main()
