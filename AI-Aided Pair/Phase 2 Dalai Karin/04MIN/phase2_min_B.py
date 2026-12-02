"""
Minimalversion H2-B – überlappende Objekte (Teilhypothese H2-Ba: "Repräsentationen überlappender
Objekte verschmelzen in den Neck-Feature-Maps").

Aspekt: Werden sich die Embeddings zweier überlappender Objekte ähnlicher, je stärker sie überlappen –
        und passiert das vor allem im Neck?
  Links:  Zusätzliche Ähnlichkeit (Kosinus) überlappender Objektpaare VERSCHIEDENER Klassen im selben Bild,
          gegenüber zufälligen Paaren derselben zwei Klassen aus verschiedenen Bildern. Eine Linie pro Layer.
          0 = so ähnlich wie zwei beliebige Objekte dieser Klassen.
          In Einheiten der Streuung der Zufallsbaseline des jeweiligen Layers (z), damit die Layer
          vergleichbar sind (Kosinus-Werte streuen je nach Layer unterschiedlich stark).
  Rechts: Verhalten – Anteil übersehener (oben) / falsch klassifizierter (unten) Objekte nach Überlappung,
          getrennt nach Objektgröße (kleine Objekte stehen oft dicht an anderen); Klassen mit n < 20 ausgeblendet.

Hinweis: Überlappende Boxen teilen Pixel, ein Teil der Ähnlichkeit ist deshalb mechanisch und in allen
Layern vorhanden. Aussagekräftig ist, ob die Neck-Linien STÄRKER ansteigen als die Backbone-Linien
(größeres rezeptives Feld + Top-down-Pfad = Vermischung).

Aufruf:  python phase2_min_B.py   [--features PFAD]
Ausgabe: min_figures/B_overlap.html
"""
import argparse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from phase2_min_common import LAYER_COLORS, LAYERS, add_size_bucket, find_features, load_emb, load_meta, save

SIZE_COLORS = {"small": "#d62728", "medium": "#ff7f0e", "large": "#7f7f7f"}

BOX = ["xmin", "ymin", "xmax", "ymax"]
BINS = [-0.001, 0.0, 0.1, 0.3, 0.5, 1.0]
BIN_LABELS = ["keine<br>(gleiches Bild)", "0–0,1", "0,1–0,3", "0,3–0,5", "> 0,5"]
RNG = np.random.default_rng(42)


def pair_table(meta):
    """Alle Objektpaare innerhalb eines Bildes mit IoU; zusätzlich max. IoU je Objekt."""
    rows, max_iou = [], np.zeros(len(meta))
    for _, g in meta.groupby("image"):
        if len(g) < 2:
            continue
        idx = g.index.to_numpy()
        b = g[BOX].to_numpy(float)
        x1 = np.maximum(b[:, None, 0], b[None, :, 0])
        y1 = np.maximum(b[:, None, 1], b[None, :, 1])
        x2 = np.minimum(b[:, None, 2], b[None, :, 2])
        y2 = np.minimum(b[:, None, 3], b[None, :, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        iou = inter / (area[:, None] + area[None, :] - inter + 1e-9)
        np.fill_diagonal(iou, 0)
        max_iou[idx] = iou.max(1)
        i, j = np.triu_indices(len(g), 1)
        rows.append(pd.DataFrame({"i": idx[i], "j": idx[j], "iou": iou[i, j]}))
    return pd.concat(rows, ignore_index=True), max_iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features")
    ap.add_argument("--baseline-samples", type=int, default=300)
    args = ap.parse_args()
    fd = find_features(args.features)
    meta = add_size_bucket(load_meta(fd)).reset_index(drop=True)
    cls, img = meta["cls"].to_numpy(), meta["image"].to_numpy()

    pairs, max_iou = pair_table(meta)
    pairs = pairs[cls[pairs["i"]] != cls[pairs["j"]]].reset_index(drop=True)  # nur verschiedene Klassen
    pairs["bin"] = pd.cut(pairs["iou"], BINS, labels=BIN_LABELS)
    print(f"{len(pairs)} Paare verschiedener Klassen im selben Bild:",
          pairs["bin"].value_counts().reindex(BIN_LABELS).to_dict())

    # Zufallsbaseline je Klassenpaar: Objekte derselben zwei Klassen aus verschiedenen Bildern
    by_cls = {c: np.where(cls == c)[0] for c in np.unique(cls)}
    keys = sorted({tuple(sorted((a, b))) for a, b in zip(cls[pairs["i"]], cls[pairs["j"]])})
    base_pairs = {}
    for a, b in keys:
        ia, ib = RNG.choice(by_cls[a], args.baseline_samples), RNG.choice(by_cls[b], args.baseline_samples)
        keep = img[ia] != img[ib]
        base_pairs[(a, b)] = (ia[keep], ib[keep])
    pkey = [tuple(sorted((a, b))) for a, b in zip(cls[pairs["i"]], cls[pairs["j"]])]

    fig = make_subplots(2, 2, column_widths=[0.6, 0.4], horizontal_spacing=0.1, vertical_spacing=0.14,
                        specs=[[{"rowspan": 2}, {}], [None, {}]],
                        subplot_titles=("Zusätzliche Ähnlichkeit überlappender Paare (verschiedene Klassen)",
                                        "Anteil übersehen (Klassen mit n < 20 ausgeblendet)", "Anteil falsche Klasse"))
    print("\nZusätzliche Ähnlichkeit je IoU-Klasse (roh Kosinus | z = in Baseline-Standardabweichungen):")
    slopes = {}
    for k, name, lab in LAYERS:
        X = load_emb(fd, k)
        sim = np.einsum("ij,ij->i", X[pairs["i"]], X[pairs["j"]])
        base, resid = {}, []
        for key, (ia, ib) in base_pairs.items():
            bs = np.einsum("ij,ij->i", X[ia], X[ib])
            base[key] = float(bs.mean())
            resid.append(bs - bs.mean())
        sd = float(np.concatenate(resid).std())  # typische Streuung zufälliger Paare in diesem Layer
        raw = sim - np.array([base[key] for key in pkey])
        excess = raw / sd
        g = pd.DataFrame({"bin": pairs["bin"], "x": excess}).groupby("bin", observed=False)["x"]
        m, se, n = g.mean(), g.std() / np.sqrt(g.count()), g.count()
        m_raw = pd.DataFrame({"bin": pairs["bin"], "x": raw}).groupby("bin", observed=False)["x"].mean()
        slopes[name] = m.iloc[-1] - m.iloc[0]
        print(f"  L{k:<3} {lab:<12} sd={sd:.3f}  roh " + " ".join(f"{v:+.3f}" for v in m_raw.values)
              + "  | z " + " ".join(f"{v:+.2f}" for v in m.values))
        fig.add_trace(go.Scatter(x=BIN_LABELS, y=m.values, error_y=dict(type="data", array=1.96 * se.values,
                                                                          thickness=1, width=3),
                                 mode="lines+markers", name=f"{lab} (L{k})",
                                 line=dict(color=LAYER_COLORS[k], width=3 if k >= 16 else 2,
                                           dash="solid" if k >= 16 else "dot"),
                                 customdata=n.values,
                                 hovertemplate=f"{lab}<br>IoU %{{x}}<br>%{{y:+.2f}} SD (n = %{{customdata}})<extra></extra>"),
                      1, 1)
    fig.add_hline(y=0, line_dash="dash", line_color="#888", row=1, col=1,
                  annotation_text="0 = zufälliges Paar dieser Klassen", annotation_position="top left")

    # Verhalten, getrennt nach Objektgröße
    beh_labels = ["keine"] + [b.replace("<br>", " ") for b in BIN_LABELS[1:]]
    meta["ov_bin"] = pd.cut(max_iou, BINS, labels=beh_labels)
    beh = meta.groupby(["size_bucket", "ov_bin"], observed=False)["status"].agg(
        n="size", missed=lambda s: (s == "missed").mean(), wrong=lambda s: (s == "wrong_class").mean())
    for size in ["small", "medium", "large"]:
        if size not in beh.index.get_level_values(0):
            continue
        b = beh.loc[size].copy()
        b.loc[b["n"] < 20, ["missed", "wrong"]] = np.nan  # zu wenige Objekte für eine Rate
        for row, col in ((1, "missed"), (2, "wrong")):
            fig.add_trace(go.Scatter(x=beh_labels, y=100 * b[col], mode="lines+markers", name=size,
                                     legendgroup=size, showlegend=(row == 1),
                                     line=dict(color=SIZE_COLORS[size], width=2.5), customdata=b["n"],
                                     hovertemplate=f"{size}<br>%{{x}}<br>%{{y:.1f}} % (n = %{{customdata}})"
                                                   "<extra></extra>"), row, 2)
    print("\nVerhalten nach max. IoU mit einem anderen GT-Objekt, nach Größe:\n", beh.round(3).to_string())

    fig.update_xaxes(title="IoU des Paares", row=1, col=1)
    fig.update_xaxes(title="größte IoU mit einem anderen GT-Objekt", tickfont_size=10, row=2, col=2)
    fig.update_xaxes(tickfont_size=10, row=1, col=2)
    fig.update_yaxes(title="Δ Ähnlichkeit in Baseline-SD (± 95 %-KI)", row=1, col=1)
    fig.update_yaxes(title="%", rangemode="tozero", row=1, col=2)
    fig.update_yaxes(title="%", rangemode="tozero", row=2, col=2)
    bb, nk = np.mean([slopes[n] for _, n, _ in LAYERS[:3]]), np.mean([slopes[n] for _, n, _ in LAYERS[3:]])
    fig.update_layout(
        title=dict(text="H2-B · Verschmelzen überlappende Objekte im Neck?<br><sup>Anstieg von „keine Überlappung“ "
                        f"bis IoU &gt; 0,5 in Baseline-SD: Backbone im Mittel {bb:+.2f}, Neck {nk:+.2f} · "
                        "durchgezogen = Neck, gepunktet = Backbone · Teil des Anstiegs ist mechanisch (geteilte Pixel)"
                        "</sup>"),
        height=640, legend=dict(orientation="h", y=-0.2), margin=dict(t=110))
    save(fig, "B_overlap.html")


if __name__ == "__main__":
    main()
