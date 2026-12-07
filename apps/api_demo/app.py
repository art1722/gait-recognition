"""Streamlit client for the gait recognition API: python -m streamlit run apps/api_demo/app.py"""

from __future__ import annotations

import io
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

COCO_EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]
VIEWS = [f"{v:03d}" for v in range(0, 181, 18)]
API_PREFIX = "/api/v1"

st.set_page_config(page_title="Gait recognition API demo", layout="wide")


def api(method: str, path: str, **kwargs):
    response = requests.request(method, st.session_state.api_url.rstrip("/") + API_PREFIX + path, timeout=600, **kwargs)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    return response.json()


@st.cache_data(show_spinner=False)
def clip_index(url: str, split_key: str):
    return api("GET", "/clips")["clips"]


@st.cache_data(show_spinner=False)
def clip_skeleton(url: str, clip_id: str):
    return np.asarray(api("GET", f"/clips/{clip_id}")["skeleton"], dtype=np.float32)


def skeleton_figure(skeleton: np.ndarray, title: str, height: int = 420):
    xy = skeleton[:, :, :2]
    visible = xy[(xy[:, :, 0] != 0) | (xy[:, :, 1] != 0)]
    if len(visible) == 0:
        visible = xy.reshape(-1, 2)
    low, high = visible.min(0), visible.max(0)
    pad = 0.1 * (high - low).max() + 1

    def traces(frame):
        xs, ys = [], []
        for a, b in COCO_EDGES:
            if (frame[a, :2] != 0).any() and (frame[b, :2] != 0).any():
                xs += [frame[a, 0], frame[b, 0], None]
                ys += [frame[a, 1], frame[b, 1], None]
        return [
            go.Scatter(x=xs, y=ys, mode="lines", line=dict(width=3)),
            go.Scatter(x=frame[:, 0], y=frame[:, 1], mode="markers", marker=dict(size=6)),
        ]

    figure = go.Figure(
        data=traces(skeleton[0]), frames=[go.Frame(data=traces(f), name=str(i)) for i, f in enumerate(skeleton)]
    )
    figure.update_layout(
        title=title,
        height=height,
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(range=[low[0] - pad, high[0] + pad], visible=False, scaleanchor="y"),
        yaxis=dict(range=[high[1] + pad, low[1] - pad], visible=False),
        updatemenus=[
            dict(
                type="buttons",
                x=0,
                y=0,
                xanchor="left",
                yanchor="top",
                buttons=[
                    dict(
                        label="Play",
                        method="animate",
                        args=[None, dict(frame=dict(duration=40, redraw=True), fromcurrent=True)],
                    ),
                    dict(
                        label="Pause", method="animate", args=[[None], dict(frame=dict(duration=0), mode="immediate")]
                    ),
                ],
            )
        ],
    )
    return figure


def read_upload(upload) -> list:
    data = upload.getvalue()
    if upload.name.lower().endswith(".npy"):
        array = np.load(io.BytesIO(data), allow_pickle=False)
    else:
        array = np.asarray(json.loads(data.decode("utf-8")), dtype=np.float32)
    return np.asarray(array, dtype=np.float32).tolist()


st.session_state.setdefault("api_url", os.environ.get("GAIT_API_URL", "http://127.0.0.1:8000"))

with st.sidebar:
    st.header("API")
    st.text_input("API URL", key="api_url")
    try:
        health = api("GET", "/health")
        models = api("GET", "/models")
    except Exception as exc:
        st.error(f"Cannot reach the API: {exc}")
        st.stop()
    st.caption(f"Split: **{health['split']}**")
    for model in models:
        info = model["info"]
        if model["status"] == "ready":
            st.success(
                f"**{model['id']}** ready · {info.get('embedding_dim')}-D · epoch {info.get('checkpoint_epoch')}"
            )
        elif model["status"] == "error":
            st.error(f"**{model['id']}**: {model['error']}")
        else:
            st.info(f"**{model['id']}**: {model['status']} ({model['embedded_clips']}/{model['split_clips']} clips)")
    if st.button("Refresh"):
        st.rerun()
    st.markdown(f"[Swagger UI]({st.session_state.api_url.rstrip('/')}/docs)")

ready = [m["id"] for m in models if m["status"] == "ready"]
identify_tab, evaluate_tab = st.tabs(["Identify a walker", "Rank-1 comparison"])

with identify_tab:
    if not ready:
        st.warning("No model is ready yet. Wait for the gallery embeddings, then press Refresh.")
        st.stop()
    clips = pd.DataFrame(clip_index(st.session_state.api_url, health["split"]))
    probes = clips[clips.role == "probe"]
    left, right = st.columns([1, 2])
    with left:
        source = st.radio("Probe", ["CASIA-B clip", "Upload (.npy or .json)"], horizontal=True)
        payload, probe_skeleton, probe_label = {}, None, ""
        if source == "CASIA-B clip":
            subject = st.selectbox("Subject", sorted(probes.subject.unique()))
            sequence = st.selectbox("Sequence", ["nm-05", "nm-06"])
            view = st.selectbox("View", VIEWS, index=VIEWS.index("090"))
            clip = f"{subject}/{sequence}/{view}"
            if clip in set(probes.clip_id):
                payload = {"clip_id": clip}
                probe_skeleton = clip_skeleton(st.session_state.api_url, clip)
                probe_label = f"Probe {clip}"
            else:
                st.warning(f"{clip} is not in the dataset")
            exclude = st.checkbox("Exclude gallery clips from the probe's view", value=True)
        else:
            upload = st.file_uploader("Skeleton (T, 17, 3): x, y, confidence", type=["npy", "json"])
            exclude = False
            if upload is not None:
                try:
                    payload = {"skeleton": read_upload(upload)}
                    probe_skeleton = np.asarray(payload["skeleton"], dtype=np.float32)
                    probe_label = f"Upload {upload.name}"
                except Exception as exc:
                    st.error(f"Could not read {upload.name}: {exc}")
        gallery_view = st.selectbox("Gallery views", ["All"] + VIEWS)
        top_k = st.slider("Top-k matches", 1, 10, 5)
        chosen = st.multiselect("Models", ready, default=ready)
        run = st.button("Identify", type="primary", disabled=not payload or not chosen)
    with right:
        if probe_skeleton is not None:
            st.plotly_chart(skeleton_figure(probe_skeleton, probe_label))
    if run:
        columns = st.columns(len(chosen))
        for column, model_id in zip(columns, chosen):
            with column:
                request = {"top_k": top_k, **payload, "gallery_view": None if gallery_view == "All" else gallery_view}
                if "clip_id" in payload:
                    request["exclude_same_view"] = exclude
                try:
                    result = api("POST", f"/models/{model_id}/identifications", json=request)
                except Exception as exc:
                    st.error(str(exc))
                    continue
                st.subheader(model_id)
                verdict = ""
                if "correct" in result:
                    verdict = " ✅" if result["correct"] else f" ❌ (true: {result['probe']['subject']})"
                st.metric("Predicted subject", result["predicted_subject"] + verdict)
                table = pd.DataFrame(result["matches"])[["rank", "subject", "clip_id", "view", "distance"]]
                st.dataframe(table, hide_index=True)
                top = result["matches"][0]
                if top["clip_id"]:
                    st.plotly_chart(
                        skeleton_figure(
                            clip_skeleton(st.session_state.api_url, top["clip_id"]),
                            f"Top match {top['clip_id']}",
                            height=320,
                        ),
                        key=f"match-{model_id}",
                    )

with evaluate_tab:
    st.write(
        "Cross-view NM Rank-1 on the split: NM-01–04 gallery, NM-05–06 probes, same-view pairs excluded, "
        "mean over probe views. Both models are scored by the same function."
    )
    if st.button("Compute Rank-1", type="primary", disabled=not ready):
        results = {}
        for model_id in ready:
            try:
                results[model_id] = api("GET", f"/models/{model_id}/evaluation")
            except Exception as exc:
                st.error(f"{model_id}: {exc}")
        if results:
            cols = st.columns(len(results))
            for col, (model_id, result) in zip(cols, results.items()):
                col.metric(model_id, f"{result['nm_rank1_percent']:.2f}%")
            figure = go.Figure(
                [
                    go.Bar(name=m, x=list(r["by_probe_view"]), y=list(r["by_probe_view"].values()))
                    for m, r in results.items()
                ]
            )
            figure.update_layout(
                barmode="group",
                xaxis_title="Probe view (°)",
                xaxis_type="category",
                yaxis_title="NM Rank-1 (%)",
                yaxis_range=[0, 100],
                height=420,
            )
            st.plotly_chart(figure)
            first = next(iter(results.values()))
            st.caption(
                f"{first['identities']} identities · {first['gallery_clips']} gallery clips · "
                f"{first['probe_clips']} probe clips · missing: {', '.join(first['missing_clips']) or 'none'}"
            )
