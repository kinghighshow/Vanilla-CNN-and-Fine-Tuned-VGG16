import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from PIL import Image


class LabPlots:
    CLASS_COLORS = {"cat": "#257de0", "dog": "#f47230"}
    MODEL_COLORS = {"Custom CNN": "#6a4ce2", "VGG16 fine-tuned": "#008a17"}
    SPLIT_ORDER = ["train", "validation", "test"]
    TEXT, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
    BLUES = ["#f4f8fd", "#cfe2f8", "#8dbcf0", "#4f97e6", "#257de0", "#1a5fb0", "#11407a"]

    def __init__(self, renderer="plotly_mimetype+png", width=1000):
        self.width = width
        pio.renderers.default = renderer
        pio.templates["lab"] = go.layout.Template(layout=dict(
            font=dict(family="Inter, Segoe UI, Helvetica, Arial", size=13, color=self.TEXT),
            title=dict(font=dict(size=18), x=0.01, xanchor="left"),
            paper_bgcolor="white", plot_bgcolor="white",
            xaxis=dict(showgrid=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd",
                       title_font_color=self.MUTED, zeroline=False),
            yaxis=dict(gridcolor=self.GRID, zeroline=False, linecolor="#bdbdbd",
                       title_font_color=self.MUTED),
            legend=dict(orientation="h", y=1.09, yanchor="bottom", x=1, xanchor="right", title=None),
            hoverlabel=dict(bgcolor="white", font_size=12),
            margin=dict(l=60, r=30, t=115, b=55), bargap=0.25,
        ))
        pio.templates.default = "lab"

    def _show(self, fig, height=450):
        fig.update_layout(width=self.width, height=height)
        fig.show()

    def class_distribution(self, counts):
        fig = px.bar(counts, x="split", y="images", color="label", barmode="group", text="images",
                     color_discrete_map=self.CLASS_COLORS,
                     category_orders={"split": self.SPLIT_ORDER, "label": ["cat", "dog"]},
                     title="Images per class in each split — perfectly balanced 50/50")
        fig.update_traces(textposition="outside", marker_line_color="white", marker_line_width=2,
                          hovertemplate="%{x} · %{fullData.name}: %{y} images<extra></extra>")
        fig.update_yaxes(title="Images", range=[0, counts["images"].max() * 1.18])
        fig.update_xaxes(title=None)
        self._show(fig, 420)

    def image_grid(self, paths, titles, title, cols=6, size=180, title_colors=None):
        rows = int(np.ceil(len(paths) / cols))
        fig = make_subplots(rows=rows, cols=cols, subplot_titles=titles,
                            horizontal_spacing=0.01, vertical_spacing=0.06 if rows > 1 else 0.02)
        for i, path in enumerate(paths):
            with Image.open(path) as img:
                arr = np.asarray(img.convert("RGB").resize((size, size)))
            fig.add_trace(go.Image(z=arr, hoverinfo="skip"), row=i // cols + 1, col=i % cols + 1)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        for i, ann in enumerate(fig.layout.annotations):
            ann.font.size = 11
            if title_colors:
                ann.font.color = title_colors[i]
        fig.update_layout(title=title, margin=dict(l=10, r=10, t=90, b=10))
        self._show(fig, 70 + rows * (self.width / cols) * 1.05)

    def dimension_scatter(self, table):
        fig = px.scatter(table, x="width", y="height", color="label", opacity=0.45,
                         color_discrete_map=self.CLASS_COLORS, hover_data=["file", "split"],
                         marginal_x="histogram", marginal_y="histogram",
                         title="Original image sizes vary widely (most are ≤ 500 px on the long side)")
        fig.update_traces(marker=dict(size=8, line=dict(width=1, color="white")), selector=dict(type="scatter"))
        fig.update_xaxes(title="Width (px)", row=1, col=1)
        fig.update_yaxes(title="Height (px)", row=1, col=1)
        self._show(fig, 560)

    def distribution_panels(self, table, columns, titles, main_title):
        fig = make_subplots(rows=1, cols=len(columns), subplot_titles=titles, horizontal_spacing=0.06)
        for i, col in enumerate(columns, start=1):
            for label, color in self.CLASS_COLORS.items():
                fig.add_trace(go.Histogram(x=table.loc[table["label"] == label, col], name=label,
                                           marker_color=color, opacity=0.6, nbinsx=40,
                                           legendgroup=label, showlegend=i == 1,
                                           hovertemplate=f"{label}: %{{y}} images<extra></extra>"),
                              row=1, col=i)
        fig.update_layout(barmode="overlay", title=main_title)
        fig.update_yaxes(title="Images", col=1)
        self._show(fig, 400)

    def channel_means(self, table):
        melted = table.melt(id_vars="label", value_vars=["red", "green", "blue"],
                            var_name="channel", value_name="mean intensity")
        fig = px.box(melted, x="channel", y="mean intensity", color="label",
                     color_discrete_map=self.CLASS_COLORS, points=False,
                     title="Average RGB intensity per image — cats and dogs share the same colour profile")
        fig.update_yaxes(title="Mean pixel value (0–255)")
        fig.update_xaxes(title=None)
        self._show(fig, 420)

    def augmentation_preview(self, original, augmented_batch, title):
        cols = len(augmented_batch) + 1
        fig = make_subplots(rows=1, cols=cols, subplot_titles=["original"] + [f"augmented {i}" for i in range(1, cols)],
                            horizontal_spacing=0.01)
        for i, arr in enumerate([original] + list(augmented_batch), start=1):
            fig.add_trace(go.Image(z=np.clip(arr, 0, 255).astype("uint8"), hoverinfo="skip"), row=1, col=i)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        fig.update_layout(title=title, margin=dict(l=10, r=10, t=90, b=10))
        self._show(fig, 80 + self.width / cols)

    def training_curves(self, history, title, color, stage_break=None):
        frame = history.copy()
        if "epoch" not in frame:
            frame["epoch"] = np.arange(1, len(frame) + 1)
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Accuracy", "Loss (binary cross-entropy)"],
                            horizontal_spacing=0.08)
        for col, metric in enumerate(["accuracy", "loss"], start=1):
            for prefix, dash, name in [("", "dot", "training"), ("val_", "solid", "validation")]:
                fig.add_trace(go.Scatter(x=frame["epoch"], y=frame[prefix + metric], mode="lines+markers",
                                         name=name, legendgroup=name, showlegend=col == 1,
                                         line=dict(color=color, width=2, dash=dash),
                                         marker=dict(size=8 if prefix else 6, line=dict(width=1.5, color="white")),
                                         customdata=frame[["stage"]] if "stage" in frame else None,
                                         hovertemplate=f"epoch %{{x}} · {name} {metric}: %{{y:.4f}}<extra></extra>"),
                              row=1, col=col)
            best = frame["val_loss"].idxmin()
            fig.add_trace(go.Scatter(x=[frame.loc[best, "epoch"]], y=[frame.loc[best, "val_" + metric]],
                                     mode="markers", name="best checkpoint (min val_loss)",
                                     legendgroup="best", showlegend=col == 1,
                                     marker=dict(symbol="star", size=16, color="#191919",
                                                 line=dict(width=1.5, color="white")),
                                     hovertemplate="saved checkpoint · epoch %{x}<extra></extra>"),
                          row=1, col=col)
            if stage_break:
                fig.add_vline(x=stage_break + 0.5, line=dict(color="#9c9c9c", dash="dash", width=1.5),
                              row=1, col=col)
        if stage_break:
            fig.add_annotation(text="← head only | fine-tune block5 →", x=stage_break + 0.5, xref="x2",
                               y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                               font=dict(size=11, color=self.MUTED))
        fig.update_xaxes(title="Epoch")
        fig.update_layout(title=title, hovermode="x unified")
        self._show(fig, 450)

    def confusion_matrices(self, matrices, class_names=("cat", "dog")):
        fig = make_subplots(rows=1, cols=len(matrices), subplot_titles=list(matrices), horizontal_spacing=0.12)
        for i, (name, cm) in enumerate(matrices.items(), start=1):
            pct = cm / cm.sum(axis=1, keepdims=True)
            text = [[f"{cm[r, c]}<br>({pct[r, c]:.1%})" for c in range(2)] for r in range(2)]
            fig.add_trace(go.Heatmap(z=pct, x=[f"pred {c}" for c in class_names], y=[f"true {c}" for c in class_names],
                                     text=text, texttemplate="%{text}", textfont=dict(size=15),
                                     colorscale=self.BLUES, zmin=0, zmax=1, showscale=i == len(matrices), xgap=2, ygap=2,
                                     colorbar=dict(title="row %", tickformat=".0%"),
                                     hovertemplate="%{y} → %{x}: %{text}<extra></extra>"),
                          row=1, col=i)
            fig.update_yaxes(autorange="reversed", row=1, col=i)
        fig.update_layout(title="Confusion matrices on the 2,000 test images")
        self._show(fig, 430)

    def metric_bars(self, metrics):
        frame = metrics[["accuracy", "precision", "recall", "f1", "average_precision"]].reset_index().melt(
            id_vars="model", var_name="metric", value_name="score")
        fig = px.bar(frame, x="metric", y="score", color="model", barmode="group",
                     text=frame["score"].map(lambda v: f"{v:.3f}"), color_discrete_map=self.MODEL_COLORS,
                     title="Test-set metrics side by side")
        fig.update_traces(textposition="outside", marker_line_color="white", marker_line_width=2,
                          hovertemplate="%{fullData.name} · %{x}: %{y:.4f}<extra></extra>")
        low = max(0.0, frame["score"].min() - 0.08)
        fig.update_yaxes(range=[low, 1.02], title="Score")
        fig.update_xaxes(title=None)
        self._show(fig, 450)

    def pr_curves(self, curves, ap):
        fig = go.Figure()
        for name, curve in curves.items():
            fig.add_trace(go.Scatter(x=curve["recall"], y=curve["precision"], mode="lines",
                                     name=f"{name} (AP = {ap[name]:.3f})",
                                     line=dict(color=self.MODEL_COLORS[name], width=2.5),
                                     customdata=curve["threshold"],
                                     hovertemplate="recall %{x:.3f} · precision %{y:.3f}<br>threshold %{customdata:.3f}<extra></extra>"))
            at_half = curve.iloc[(curve["threshold"] - 0.5).abs().argmin()]
            fig.add_trace(go.Scatter(x=[at_half["recall"]], y=[at_half["precision"]], mode="markers",
                                     marker=dict(size=11, color=self.MODEL_COLORS[name], line=dict(width=2, color="white")),
                                     showlegend=False, hovertemplate=f"{name} at threshold 0.5<extra></extra>"))
        fig.add_hline(y=0.5, line=dict(color="#9c9c9c", dash="dot"),
                      annotation_text="no-skill baseline (50% dogs)", annotation_position="bottom right")
        fig.update_xaxes(title="Recall (dogs found)", range=[0, 1.01])
        fig.update_yaxes(title="Precision (dog predictions that are right)", range=[0.45, 1.01])
        fig.update_layout(title="Precision–recall curves (positive class = dog) · dots mark the 0.5 threshold",
                          legend=dict(orientation="v", x=0.02, xanchor="left", y=0.05, yanchor="bottom"))
        self._show(fig, 520)

    def probability_histograms(self, frame, names):
        fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.07)
        for i, name in enumerate(names, start=1):
            for label, color in self.CLASS_COLORS.items():
                fig.add_trace(go.Histogram(x=frame.loc[frame["true_label"] == label, f"{name} p(dog)"],
                                           name=f"true {label}", marker_color=color, opacity=0.65,
                                           xbins=dict(start=0, end=1, size=0.025), legendgroup=label,
                                           showlegend=i == 1,
                                           hovertemplate=f"true {label}: %{{y}} images<extra></extra>"),
                              row=1, col=i)
            fig.add_vline(x=0.5, line=dict(color="#9c9c9c", dash="dash"), row=1, col=i)
        fig.update_layout(barmode="overlay", title="How confident is each model? Predicted p(dog) by true class")
        fig.update_yaxes(type="log", title="Images (log scale)")
        fig.update_xaxes(title="Predicted probability of dog")
        self._show(fig, 420)

    def agreement_bar(self, agreement):
        frame = agreement.reset_index()
        frame.columns = ["outcome", "images"]
        fig = px.bar(frame, x="images", y="outcome", orientation="h", text="images",
                     title="Where the two models agree and disagree on the test set")
        fig.update_traces(marker_color="#8dbcf0", marker_line_color="white", marker_line_width=2,
                          textposition="outside", hovertemplate="%{y}: %{x} images<extra></extra>")
        fig.update_xaxes(title="Test images", range=[0, frame["images"].max() * 1.12])
        fig.update_yaxes(title=None, autorange="reversed", automargin=True)
        fig.update_layout(margin=dict(l=170))
        self._show(fig, 360)
