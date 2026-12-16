"""Streamlit client for the gait recognition API: python -m streamlit run apps/api_demo/app.py"""

from __future__ import annotations

import io
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

PLAYER = (Path(__file__).with_name("player.html")).read_text(encoding="utf-8")
FPS = 25
DEFAULT_SUBJECT = 75
GROUP_SIZE = 10
API_PREFIX = "/api/v1"
CASIA_PATH = re.compile(r"^(\d{3})/((?:nm|bg|cl)-\d{2})/(\d{3})/\3\.pkl$")
FOLDER, UPLOAD = "Data folder", "Upload (.npy or .json)"

st.set_page_config(page_title="Gait recognition API demo", layout="wide")


def api(method: str, path: str, **kwargs):
    response = requests.request(method, st.session_state.api_url.rstrip("/") + API_PREFIX + path, timeout=600, **kwargs)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    if response.status_code == 204:
        return None
    return response.json()


@st.cache_data(show_spinner=False, ttl=300)
def all_files(url: str) -> list[str]:
    files, offset = [], 0
    while True:
        page = api("GET", "/files", params={"offset": offset, "limit": 5000})
        files += page["files"]
        offset += len(page["files"])
        if not page["files"] or offset >= page["total"]:
            return files


@st.cache_data(show_spinner=False)
def file_skeleton(url: str, path: str) -> np.ndarray:
    return np.asarray(api("GET", f"/files/{path}")["skeleton"], dtype=np.float32)


@st.cache_data(show_spinner=False)
def registered_skeleton(url: str, person_id: str, clip_id: str) -> np.ndarray:
    return np.asarray(api("GET", f"/registry/persons/{person_id}/clips/{clip_id}")["skeleton"], dtype=np.float32)


def show_skeleton(skeleton: np.ndarray, title: str, height: int = 420) -> None:
    st.markdown(f"**{title}**")
    frames = np.round(np.asarray(skeleton, dtype=np.float32)[:, :, :2], 1).tolist()
    data = {
        "frames": frames,
        "fps": FPS,
        "height": height,
        "dark": st.session_state.get("player-dark", False),
        "loop": st.session_state.get("player-loop", True),
        "follow": st.session_state.get("player-follow", False),
        "sides": st.session_state.get("player-sides", True),
    }
    st.iframe(PLAYER.replace("__PLAYER_DATA__", json.dumps(data)), height=height + 56)


def read_upload(upload) -> list:
    data = upload.getvalue()
    if upload.name.lower().endswith(".npy"):
        array = np.load(io.BytesIO(data), allow_pickle=False)
    else:
        array = np.asarray(json.loads(data.decode("utf-8")), dtype=np.float32)
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] == 0 or array.shape[1:] != (17, 3):
        raise ValueError(f"expected an array of shape (T, 17, 3) with T >= 1, got {array.shape}")
    return array.tolist()


def casia_index(files: list[str]) -> dict:
    index: dict = {}
    for path in files:
        match = CASIA_PATH.match(path)
        if match:
            subject, sequence, view = match.groups()
            index.setdefault(subject, {}).setdefault(sequence, {})[view] = path
    return index


def default_subject(subjects: list[str]) -> int:
    numbers = [int(s) for s in subjects]
    return DEFAULT_SUBJECT if DEFAULT_SUBJECT in numbers else numbers[0]


def copy_state(source: str, target: str, convert) -> None:
    st.session_state[target] = convert(st.session_state[source])


def set_subject(key: str, number: int) -> None:
    st.session_state[key] = number
    st.session_state[f"{key}-list"] = f"{number:03d}"


def subject_input(label: str, low: int, high: int, key: str, default: int) -> int:
    if key not in st.session_state:
        set_subject(key, default)
    typed, listed = st.columns([3, 2], vertical_alignment="bottom")
    typed.number_input(
        label,
        low,
        high,
        step=1,
        format="%03d",
        key=key,
        on_change=copy_state,
        args=(key, f"{key}-list", lambda n: f"{n:03d}"),
    )
    listed.selectbox(
        label,
        [f"{n:03d}" for n in range(low, high + 1)],
        key=f"{key}-list",
        label_visibility="collapsed",
        on_change=copy_state,
        args=(f"{key}-list", key, int),
    )
    return st.session_state[key]


def pick_skeletons(
    key: str, files: list[str], casia: dict, multiple: bool, sequence: str, upload_key: str | None = None
) -> dict:
    chosen = {"request": None, "preview": None, "label": "", "paths": [], "subject": None}
    source = st.radio("Skeleton source", [FOLDER, UPLOAD], horizontal=True, key=f"{key}-source")
    if source == FOLDER:
        if casia:
            subjects = sorted(casia)
            number = subject_input(
                "Subject", int(subjects[0]), int(subjects[-1]), f"{key}-subject", default_subject(subjects)
            )
            subject = f"{number:03d}"
            if subject not in casia:
                st.warning(f"No CASIA-B files for subject {subject}.")
                return chosen
            sequences = sorted(casia[subject])
            default = sequences.index(sequence) if sequence in sequences else 0
            sequence = st.selectbox("Sequence", sequences, index=default, key=f"{key}-sequence")
            views = sorted(casia[subject][sequence])
            if multiple:
                picked = st.multiselect(
                    "Views", views, default=views[len(views) // 2 : len(views) // 2 + 1], key=f"{key}-views"
                )
            else:
                picked = [st.selectbox("View", views, index=len(views) // 2, key=f"{key}-view")]
            paths = [casia[subject][sequence][v] for v in picked]
            chosen["subject"] = subject
        else:
            search = st.text_input("Search files", key=f"{key}-search")
            matching = [f for f in files if search.lower() in f.lower()]
            if len(matching) > 500:
                st.caption(f"{len(matching)} files match; showing the first 500. Refine the search.")
            options = matching[:500]
            if multiple:
                paths = st.multiselect("Files", options, key=f"{key}-files")
            else:
                paths = [st.selectbox("File", options, key=f"{key}-file")] if options else []
        paths = [p for p in paths if p]
        if paths:
            try:
                preview = file_skeleton(st.session_state.api_url, paths[0])
            except Exception as exc:
                st.error(f"Cannot use {paths[0]}: {exc}")
            else:
                chosen.update(
                    request={"files": paths} if multiple else {"file": paths[0]},
                    preview=preview,
                    label=paths[0],
                    paths=paths,
                )
    else:
        uploads = st.file_uploader(
            "Skeleton (T, 17, 3): x, y, confidence",
            type=["npy", "json"],
            accept_multiple_files=multiple,
            key=upload_key or f"{key}-upload",
        )
        uploads = [u for u in (uploads if multiple else [uploads]) if u is not None]
        try:
            skeletons = [read_upload(u) for u in uploads]
        except Exception as exc:
            st.error(f"Could not read the upload: {exc}")
            skeletons = []
        if skeletons:
            label = f"Upload {uploads[0].name}"
            if len(uploads) > 1:
                label += f" (first of {len(uploads)} files)"
            chosen.update(
                request={"skeletons": skeletons} if multiple else {"skeleton": skeletons[0]},
                preview=np.asarray(skeletons[0], dtype=np.float32),
                label=label,
            )
            if multiple:
                names = ", ".join(u.name for u in uploads)
                st.caption(f"{len(uploads)} file(s) will be registered as one person: {names}")
    return chosen


def flash(message: str) -> None:
    st.session_state.flash = message
    st.rerun()


st.session_state.setdefault("api_url", os.environ.get("GAIT_API_URL", "http://127.0.0.1:8000"))
public_url = os.environ.get("GAIT_API_PUBLIC_URL", st.session_state.api_url).rstrip("/")

with st.sidebar:
    st.header("API")
    st.text_input("API URL", key="api_url")
    try:
        health = api("GET", "/health")
    except Exception as exc:
        st.error(f"Cannot reach the API: {exc}")
        st.stop()
    status = health["status"]
    if status == "ready":
        st.success(f"API status: **{status}**")
    elif status == "error":
        st.error(f"API status: **{status}**")
    else:
        st.info(f"API status: **{status}**")
    st.caption(f"Registry: **{health['registry']['persons']}** people · **{health['registry']['clips']}** clips")
    for model_id, model in health["models"].items():
        info = model["info"]
        if model["status"] == "ready":
            st.markdown(
                f"**{model_id}** · ready  \n{info.get('embedding_dim')}-D · {info.get('precision', '?')} · "
                f"{info.get('device', '?')} · epoch {info.get('checkpoint_epoch')}  \n"
                f"checkpoint `{str(info.get('checkpoint_sha256', ''))[:12]}`"
            )
        elif model["status"] == "error":
            st.error(f"**{model_id}**: {model['error']}")
        else:
            st.info(f"**{model_id}**: {model['status']}")
    if st.button("Refresh", key="refresh"):
        api("GET", "/files", params={"refresh": True, "limit": 1})
        all_files.clear()
        st.rerun()
    st.markdown(f"[Swagger UI]({public_url}/docs)")
    st.subheader("Skeleton player")
    st.toggle("Black background", key="player-dark")
    st.toggle("Colour left and right limbs", value=True, key="player-sides")
    st.toggle("Loop", value=True, key="player-loop")
    st.toggle("Follow the walker", key="player-follow", help="Keep the person centred, so zooming in stays on them.")

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

ready = [m for m, v in health["models"].items() if v["status"] == "ready"]
files = all_files(st.session_state.api_url)
casia = casia_index(files)
persons = api("GET", "/registry/persons")
registered = {p["person_id"]: p for p in persons}
registry_tab, query_tab = st.tabs(["Registry", "Query"], key="tab", on_change="rerun")

with registry_tab:
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Register a person")
        st.session_state.setdefault("register-upload-round", 0)
        if st.session_state.pop("register-reset", False):
            st.session_state["register-upload-round"] += 1
            st.session_state["register-person-for"] = "__reset__"
        upload_key = f"register-upload-{st.session_state['register-upload-round']}"
        picked = pick_skeletons("register", files, casia, multiple=True, sequence="nm-01", upload_key=upload_key)
        if st.session_state.get("register-person-for") != picked["subject"]:
            st.session_state["register-person"] = picked["subject"] or ""
            st.session_state["register-person-for"] = picked["subject"]
        person_id = st.text_input("Person ID", key="register-person")
        if st.button("Register", type="primary", disabled=not picked["request"] or not person_id, key="register"):
            try:
                with st.spinner("Embedding with every model…"):
                    created = api("POST", "/registry/persons", json={"person_id": person_id, **picked["request"]})
                st.session_state["register-reset"] = True
                flash(f"Registered {created['person_id']} with {len(created['clips'])} clip(s)")
            except Exception as exc:
                st.error(str(exc))
    with right:
        if picked["preview"] is not None:
            show_skeleton(picked["preview"], picked["label"])

    if casia:
        with st.expander("Register a CASIA-B group (one clip per person)"):
            subjects = sorted(casia)
            low, high = st.columns(2)
            top = int(subjects[-1])
            with low:
                first = subject_input("From subject", int(subjects[0]), top, "group-from", default_subject(subjects))
            if st.session_state.get("group-to-for") != first:
                set_subject("group-to", min(first + GROUP_SIZE - 1, top))
                st.session_state["group-to-for"] = first
            with high:
                last = subject_input("To subject", first, top, "group-to", first)
            sequence = low.selectbox(
                "Sequence", ["nm-01", "nm-02", "nm-03", "nm-04", "nm-05", "nm-06"], key="group-sequence"
            )
            view = high.selectbox("View", [f"{v:03d}" for v in range(0, 181, 18)], index=5, key="group-view")
            plan = []
            for subject in [f"{n:03d}" for n in range(int(first), int(last) + 1)]:
                path = casia.get(subject, {}).get(sequence, {}).get(view)
                existing = registered.get(subject)
                if path is None:
                    state = "missing file"
                elif existing is None:
                    state = "ready"
                elif [c["source"] for c in existing["clips"]] == [path]:
                    state = "already registered"
                else:
                    state = "registered with a different clip"
                plan.append(
                    {"person": subject, "file": path or f"{subject}/{sequence}/{view}/{view}.pkl", "status": state}
                )
            st.dataframe(pd.DataFrame(plan), hide_index=True)
            if any(row["status"] == "registered with a different clip" for row in plan):
                st.warning(
                    "Some people are registered with a different clip. They are skipped; delete them first to use this group setting."
                )
            todo = [row for row in plan if row["status"] == "ready"]
            if st.button(f"Register {len(todo)} people", disabled=not todo, key="group-register"):
                progress = st.progress(0.0)
                outcome = {"registered": 0, "failed": []}
                for number, row in enumerate(todo, start=1):
                    try:
                        api("POST", "/registry/persons", json={"person_id": row["person"], "files": [row["file"]]})
                        outcome["registered"] += 1
                    except Exception as exc:
                        outcome["failed"].append(f"{row['person']}: {exc}")
                    progress.progress(number / len(todo))
                counts = {
                    s: sum(r["status"] == s for r in plan)
                    for s in ("already registered", "registered with a different clip", "missing file")
                }
                summary = (
                    f"Registered {outcome['registered']} · already registered {counts['already registered']} · "
                    f"different clip {counts['registered with a different clip']} · missing file {counts['missing file']} · "
                    f"failed {len(outcome['failed'])}"
                )
                if outcome["failed"]:
                    st.session_state.group_failures = outcome["failed"]
                flash(summary)
            for failure in st.session_state.get("group_failures", []):
                st.error(failure)

    st.subheader("Registered people")
    if not persons:
        st.info("Nobody is registered yet.")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "person": p["person_id"],
                        "clips": len(p["clips"]),
                        "sources": ", ".join(c["source"] for c in p["clips"]),
                        "registered (UTC)": p["created_at"],
                    }
                    for p in persons
                ]
            ),
            hide_index=True,
        )
        inspect, remove = st.columns(2)
        with inspect:
            shown = st.selectbox("Inspect a person", list(registered), key="inspect-person")
            clips = registered[shown]["clips"]
            clip = st.selectbox(
                "Clip", range(len(clips)), format_func=lambda i: f"{i + 1}: {clips[i]['source']}", key="inspect-clip"
            )
            show_skeleton(
                registered_skeleton(st.session_state.api_url, shown, clips[clip]["clip_id"]),
                f"{shown} · {clips[clip]['source']}",
                height=320,
            )
        with remove:
            doomed = st.selectbox("Delete a person", list(registered), key="delete-person")
            if st.session_state.get("delete-confirm-for") != doomed:
                st.session_state["delete-confirm"] = False
                st.session_state["delete-confirm-for"] = doomed
            confirm = st.checkbox(f"Yes, delete {doomed} and their stored data", key="delete-confirm")
            if st.button("Delete", disabled=not confirm, key="delete"):
                try:
                    api("DELETE", f"/registry/persons/{doomed}")
                except Exception as exc:
                    st.error(str(exc))
                else:
                    st.session_state["delete-confirm-for"] = None
                    registered_skeleton.clear()
                    flash(f"Deleted {doomed}")

with query_tab:
    left, right = st.columns([1, 2])
    with left:
        probe = pick_skeletons("query", files, casia, multiple=False, sequence="nm-05")
        chosen_models = st.multiselect("Models", ready, default=ready, key="query-models")
        top_k = st.slider("Top-k people", 1, 10, 5, key="query-top-k")
        run = st.button(
            "Query", type="primary", disabled=not probe["request"] or not chosen_models or not persons, key="query"
        )
        if not persons:
            st.caption("Register people first.")
    with right:
        if probe["preview"] is not None:
            show_skeleton(probe["preview"], probe["label"])

    if run:
        results = {}
        for model_id in chosen_models:
            started = time.perf_counter()
            try:
                result = api("POST", "/query", json={"model": model_id, "top_k": top_k, **probe["request"]})
                results[model_id] = {"result": result, "ms": (time.perf_counter() - started) * 1000}
            except Exception as exc:
                results[model_id] = {"error": str(exc)}
        st.session_state.last_query = {
            "label": probe["label"],
            "path": probe["paths"][0] if probe["paths"] else None,
            "truth": probe["subject"] if probe["paths"] and CASIA_PATH.match(probe["paths"][0]) else None,
            "registered": sorted(registered),
            "results": results,
        }

    last = st.session_state.get("last_query")
    if last:
        st.subheader(f"Query: {last['label']}")
        truth = last["truth"]
        known = set(last["registered"])
        if truth is not None and truth not in known:
            st.warning(
                f"Subject {truth} (from the file path) was not registered at query time, so correctness is not shown."
            )
        columns = st.columns(len(last["results"]))
        predictions = {}
        for column, (model_id, entry) in zip(columns, last["results"].items()):
            with column:
                st.markdown(f"#### {model_id}")
                if "error" in entry:
                    st.error(entry["error"])
                    continue
                result = entry["result"]
                top = result["matches"][0]
                predictions[model_id] = result["predicted_person"]
                verdict = ""
                if truth is not None and truth in known:
                    verdict = " ✅" if result["predicted_person"] == truth else f" ❌ (true: {truth})"
                st.metric("Predicted person", result["predicted_person"] + verdict)
                if last["path"] is not None and top["closest_clip"] == last["path"]:
                    st.warning(
                        "Self-match: the query is the registered clip itself, so this says little about recognition."
                    )
                elif top["distance"] == 0:
                    st.warning("The query is identical to a registered clip.")
                st.caption(
                    f"{entry['ms']:.0f} ms over HTTP · {result['registered_persons']} people, "
                    f"{result['registered_clips']} clips searched"
                )
                st.dataframe(
                    pd.DataFrame(result["matches"])[["rank", "person_id", "distance", "closest_clip"]], hide_index=True
                )
                still_registered = any(
                    c["clip_id"] == top["clip_id"] for c in registered.get(top["person_id"], {}).get("clips", [])
                )
                try:
                    if not still_registered:
                        raise KeyError(top["clip_id"])
                    closest = registered_skeleton(st.session_state.api_url, top["person_id"], top["clip_id"])
                except Exception:
                    st.caption("The closest clip is no longer registered.")
                else:
                    show_skeleton(
                        closest, f"Closest registered clip: {top['person_id']} · {top['closest_clip']}", height=320
                    )
        if len(predictions) > 1:
            if len(set(predictions.values())) == 1:
                st.success(f"The models agree: {next(iter(predictions.values()))}")
            else:
                st.warning("The models disagree: " + ", ".join(f"{m} → {p}" for m, p in predictions.items()))
        st.caption("Distances rank people within one model only; they cannot be compared between models.")
        st.download_button(
            "Download results (JSON)",
            json.dumps(last, indent=2),
            file_name="query_results.json",
            mime="application/json",
            key="query-download",
        )
