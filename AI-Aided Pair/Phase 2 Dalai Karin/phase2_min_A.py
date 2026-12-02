"""
Minimalversion H2-A – kleine Objekte.

Aspekt: WO im Netz unterscheiden sich übersehene von erkannten kleinen Objekten?
  Links:  Box/Bild-Aktivierung kleiner Objekte pro Layer (Median + Interquartilsband),
          erkannt vs. übersehen. < 1 = Objekt schwächer als der Bilddurchschnitt.
  Rechts: Trennschärfe pro Layer (AUC = Wahrscheinlichkeit, dass ein übersehenes Objekt eine
          niedrigere Aktivierung hat als ein erkanntes; 0,5 = kein Unterschied), je Objektgröße.

Erwartung laut Hypothese ("attenuate in deeper layers"): Unterschied wächst mit der Tiefe des Backbones.

Aufruf:  python phase2_min_A.py   [--features PFAD]
Ausgabe: min_figures/A_small_objects.html
"""
import argparse

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import mannwhitneyu

from phase2_min_common import LAYERS, add_size_bucket, find_features, load_meta, save

SIZES = ["small", "medium", "large"]
SIZE_COLORS = {"small": "#d62728", "medium": "#ff9896", "large": "#c7c7c7"}
STATUS_COLORS = {"correct": "#2ca02c", "missed": "#d62728"}


def auc(correct, missed):
    """P(Aktivierung übersehen < erkannt) = U / (n1·n2) mit U für 'correct > missed'."""
    if len(correct) < 3 or len(missed) < 3:
        return np.nan, np.nan
    r = mannwhitneyu(correct, missed, alternative="two-sided")
    return r.statistic / (len(correct) * len(missed)), r.pvalue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features")
    args = ap.parse_args()
    meta = add_size_bucket(load_meta(find_features(args.features)))
    meta = meta[meta["status"].isin(["correct", "missed"])]
    cols = [f"act_ratio_{n}" for _, n, _ in LAYERS]
    labels = [f"{lab}<br>L{k}" for k, _, lab in LAYERS]

    fig = make_subplots(1, 2, column_widths=[0.55, 0.45], horizontal_spacing=0.1,
                        subplot_titles=("Kleine Objekte: Box/Bild-Aktivierung pro Layer",
                                        "Trennschärfe übersehen vs. erkannt (AUC)"))
    small = meta[meta["size_bucket"] == "small"]
    for st, name in (("correct", "erkannt"), ("missed", "übersehen")):
        d = small[small["status"] == st][cols]
        q25, med, q75 = d.quantile(0.25).values, d.median().values, d.quantile(0.75).values
        c = STATUS_COLORS[st]
        fig.add_trace(go.Scatter(x=labels + labels[::-1], y=list(q75) + list(q25[::-1]), fill="toself",
                                 fillcolor=c, opacity=0.12, line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), 1, 1)
        fig.add_trace(go.Scatter(x=labels, y=med, mode="lines+markers", name=f"klein, {name} (n = {len(d)})",
                                 line=dict(color=c, width=3), marker=dict(size=8),
                                 hovertemplate="%{x}<br>Median %{y:.3f}<extra></extra>"), 1, 1)
    fig.add_hline(y=1, line_dash="dash", line_color="#888", row=1, col=1,
                  annotation_text="= Bilddurchschnitt", annotation_position="bottom right")

    print("\nAUC übersehen vs. erkannt (p-Wert):")
    aucs = {}
    for s in SIZES:
        d = meta[meta["size_bucket"] == s]
        vals = [auc(d.loc[d["status"] == "correct", c].dropna(), d.loc[d["status"] == "missed", c].dropna())
                for c in cols]
        aucs[s] = vals
        n_m = int((d["status"] == "missed").sum())
        print(f"  {s:<7} (missed n = {n_m:>4}): " + "  ".join(f"{a:.2f} ({p:.3f})" for a, p in vals))
        fig.add_trace(go.Bar(x=labels, y=[a for a, _ in vals], name=f"{s} (übersehen n = {n_m})",
                             marker_color=SIZE_COLORS[s],
                             marker_line=dict(color=["#333" if p < 0.05 else "rgba(0,0,0,0)" for _, p in vals],
                                              width=1.5),
                             text=[f"{a:.2f}" for a, _ in vals], textposition="outside", textfont_size=10,
                             hovertemplate="%{x}<br>AUC %{y:.2f}<extra>" + s + "</extra>"), 1, 2)
    fig.add_hline(y=0.5, line_dash="dash", line_color="#888", row=1, col=2,
                  annotation_text="0,5 = kein Unterschied", annotation_position="bottom left")

    for col in (1, 2):  # Backbone / Neck markieren
        fig.add_vrect(x0=-0.5, x1=2.5, fillcolor="rgba(91,125,177,0.07)", line_width=0, row=1, col=col,
                      annotation_text="Backbone", annotation_position="top left")
        fig.add_vrect(x0=2.5, x1=5.5, fillcolor="rgba(217,130,43,0.08)", line_width=0, row=1, col=col,
                      annotation_text="Neck → Head", annotation_position="top left")
    fig.update_yaxes(title="Median Box/Bild-Aktivierung", row=1, col=1)
    fig.update_yaxes(title="AUC", range=[0.4, max(0.85, np.nanmax([a for a, _ in aucs["small"]]) + 0.08)],
                     row=1, col=2)

    a = dict(zip([n for _, n, _ in LAYERS], [x for x, _ in aucs["small"]]))
    fig.update_layout(
        title=dict(text="H2-A · Wo unterscheiden sich übersehene von erkannten kleinen Objekten?<br><sup>"
                        f"Kleine Objekte, AUC: Backbone P5 = {a['bb_P5']:.2f} · Neck P3 = {a['neck_P3']:.2f} · "
                        f"Neck P4 = {a['neck_P4']:.2f} · dunkler Rand = signifikant (p &lt; 0,05)</sup>"),
        barmode="group", height=560, legend=dict(orientation="h", y=-0.2), margin=dict(t=110))
    save(fig, "A_small_objects.html")


if __name__ == "__main__":
    main()
