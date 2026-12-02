"""
Minimalversion H2-C – Verwechslung ähnlicher Klassen (Teilhypothese H2-Ca: "Repräsentationen ähnlicher
Klassen überlappen im vorletzten Neck-Layer").

Aspekt: Sagt die Überlappung im Repräsentationsraum vorher, welche Klassenpaare verwechselt werden?
  Links:  ein Punkt pro Klassenpaar – Überlappung (Anteil der 10 nächsten Nachbarn aus der anderen Klasse,
          relativ zum Zufall) gegen die Verwechslungsrate aus Phase I, für den Fokus-Layer (Standard L19).
  Rechts: Spearman-ρ dieses Zusammenhangs pro Layer – für alle Paare und nur für tatsächlich verwechselte.

Aufruf:  python phase2_min_C.py   [--features PFAD] [--focus-layer 19]
Ausgabe: min_figures/C_confusion.html
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import spearmanr

from phase2_min_common import LAYER_COLORS, LAYERS, find_features, load_emb, load_meta, save

GROUPS = {"Vierbeiner": {"cat", "dog", "cow", "horse", "sheep"},
          "Möbel": {"chair", "sofa", "diningtable"},
          "Fahrzeuge": {"bus", "car", "train", "motorbike", "bicycle"}}
GROUP_COLORS = {"Vierbeiner": "#d9822b", "Möbel": "#5b7db1", "Fahrzeuge": "#2ca02c", "andere": "#9aa5b1"}


def group_of(a, b):
    return next((g for g, s in GROUPS.items() if a in s and b in s), "andere")


def knn(X, k, chunk=2048):
    idx = np.empty((len(X), k), dtype=np.int64)
    for s in range(0, len(X), chunk):
        e = min(s + chunk, len(X))
        S = X[s:e] @ X.T
        S[np.arange(e - s), np.arange(s, e)] = -np.inf
        idx[s:e] = np.argpartition(-S, k, axis=1)[:, :k]
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features")
    ap.add_argument("--focus-layer", type=int, default=19)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--min-n", type=int, default=5)
    args = ap.parse_args()
    fd = find_features(args.features)
    meta = load_meta(fd).reset_index(drop=True)

    classes = sorted(meta["cls"].unique())
    ci = {c: i for i, c in enumerate(classes)}
    y = meta["cls"].map(ci).to_numpy()
    N, C = len(meta), len(classes)
    n_cls = np.bincount(y, minlength=C)
    chance = n_cls / N
    query = (meta["status"] == "correct").to_numpy()  # nur korrekte als Abfrage: Fehler erzeugen den Effekt nicht selbst
    wc = meta[(meta["status"] == "wrong_class") & meta["det_cls"].notna()]
    conf = np.zeros((C, C))
    for a, b in zip(wc["cls"], wc["det_cls"]):
        if b in ci:
            conf[ci[a], ci[b]] += 1

    k = min(args.k, N - 1)
    lift = {}
    for L, _, _ in LAYERS:
        nn = knn(load_emb(fd, L), k)
        share = np.zeros((N, C))
        for j in range(k):
            np.add.at(share, (np.arange(N), y[nn[:, j]]), 1 / k)
        M = np.array([share[query & (y == c)].mean(0) if (query & (y == c)).any() else np.zeros(C) for c in range(C)])
        lift[L] = M

    rows = []
    for a, b in itertools.combinations(range(C), 2):
        if n_cls[a] < args.min_n or n_cls[b] < args.min_n:
            continue
        r = dict(pair=f"{classes[a]} / {classes[b]}", group=group_of(classes[a], classes[b]),
                 n_conf=int(conf[a, b] + conf[b, a]), rate=(conf[a, b] + conf[b, a]) / (n_cls[a] + n_cls[b]))
        for L in lift:
            r[f"lift_L{L}"] = (lift[L][a, b] / chance[b] + lift[L][b, a] / chance[a]) / 2
        rows.append(r)
    P = pd.DataFrame(rows)
    conf_only = P[P["n_conf"] > 0]
    rho_all = {L: spearmanr(P[f"lift_L{L}"], P["rate"])[0] for L in lift}
    rho_conf = {L: spearmanr(conf_only[f"lift_L{L}"], conf_only["rate"])[0] if len(conf_only) > 3 else np.nan
                for L in lift}
    print(f"{len(P)} Klassenpaare, davon {len(conf_only)} mit ≥ 1 Verwechslung")
    for L, _, lab in LAYERS:
        print(f"  L{L:<3} {lab:<12} ρ alle = {rho_all[L]:.2f}   ρ verwechselte = {rho_conf[L]:.2f}")

    F = args.focus_layer
    flab = dict((L, lab) for L, _, lab in LAYERS)[F]
    fig = make_subplots(1, 2, column_widths=[0.62, 0.38], horizontal_spacing=0.1,
                        subplot_titles=(f"Überlappung vs. Verwechslung · {flab} (L{F})",
                                        "Wie gut sagt die Überlappung die Verwechslung vorher?"))
    top = set(conf_only.sort_values("n_conf", ascending=False)["pair"].head(8))  # nur die häufigsten beschriften
    for g, c in GROUP_COLORS.items():
        s = P[P["group"] == g]
        if not len(s):
            continue
        fig.add_trace(go.Scatter(
            x=np.maximum(s[f"lift_L{F}"], 0.05), y=100 * s["rate"], mode="markers+text", name=g,
            text=[p if p in top else "" for p in s["pair"]], textposition="top center", textfont_size=10,
            marker=dict(color=c, size=7 + 2.2 * np.sqrt(s["n_conf"]), opacity=0.85 if g != "andere" else 0.4,
                        line=dict(width=0.5, color="white")),
            customdata=np.column_stack([s["pair"], s["n_conf"]]),
            hovertemplate="%{customdata[0]}<br>Überlappung %{x:.2f}× Zufall<br>Verwechslungen %{customdata[1]}"
                          " (%{y:.2f} %)<extra></extra>"), 1, 1)
    fig.add_vline(x=1, line_dash="dash", line_color="#888", row=1, col=1, annotation_text="Zufall",
                  annotation_position="bottom right")
    xs = [f"{lab.replace('Backbone', 'BB')}<br>L{L}" for L, _, lab in LAYERS]
    fig.add_trace(go.Scatter(x=xs, y=[rho_all[L] for L, _, _ in LAYERS], mode="lines+markers+text",
                             name="ρ alle Paare", line=dict(color="#555", width=3),
                             text=[f"{rho_all[L]:.2f}" for L, _, _ in LAYERS], textposition="bottom center"), 1, 2)
    fig.add_trace(go.Scatter(x=xs, y=[rho_conf[L] for L, _, _ in LAYERS], mode="lines+markers+text",
                             name="ρ nur verwechselte Paare", line=dict(color="#d9822b", width=3),
                             marker=dict(color=[LAYER_COLORS[L] for L, _, _ in LAYERS], size=10),
                             text=[f"{rho_conf[L]:.2f}" for L, _, _ in LAYERS], textposition="top center"), 1, 2)
    fig.add_vrect(x0=2.5, x1=5.5, fillcolor="rgba(217,130,43,0.08)", line_width=0, row=1, col=2,
                  annotation_text="Neck → Head", annotation_position="top left")
    fig.update_xaxes(type="log", title="Überlappung im Repräsentationsraum (× Zufall, log)", row=1, col=1)
    fig.update_yaxes(title="Verwechslungsrate Phase I (%)", row=1, col=1)
    fig.update_yaxes(title="Spearman ρ", range=[0, 1], row=1, col=2)
    fig.update_xaxes(tickangle=0, tickfont_size=10, row=1, col=2)
    n_sim = sum(group_of(a, b) != "andere" for a, b in zip(wc["cls"], wc["det_cls"]))
    fig.update_layout(
        title=dict(text="H2-C · Verwechselt YOLO die Klassen, die es intern ähnlich repräsentiert?<br><sup>"
                        f"{n_sim} von {len(wc)} Fehlklassifikationen innerhalb einer Ähnlichkeitsgruppe · "
                        f"ρ (L{F}) alle Paare = {rho_all[F]:.2f}, verwechselte Paare = {rho_conf[F]:.2f} · "
                        "Punktgröße = Anzahl Verwechslungen · korrelativ</sup>"),
        height=600, legend=dict(orientation="h", y=-0.2), margin=dict(t=110))
    save(fig, "C_confusion.html")


if __name__ == "__main__":
    main()
