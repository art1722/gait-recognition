"""Register CASIA-B test subjects through the API and query every model with their other clips.

  python scripts/registry_scenario.py --api-url http://127.0.0.1:8000

The registry may be empty or already hold some of the planned people with the planned clip; anyone else
stops the run, because extra people would change the gallery. Missing planned people are registered.

Each person has one registered clip, so the accuracy here is not comparable to the CASIA-B cross-view
protocol, which uses four gallery sequences per view. Latency is measured over HTTP and includes embedding.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
VIEWS = [f"{i:03d}" for i in range(0, 181, 18)]
PREFIX = "/api/v1"


def subject_range(text: str) -> list[str]:
    first, _, last = text.partition("-")
    return [f"{n:03d}" for n in range(int(first), int(last or first) + 1)]


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-url", default="http://127.0.0.1:8000")
    p.add_argument("--subjects", type=subject_range, default=subject_range("075-084"), help="e.g. 075-084")
    p.add_argument("--gallery-sequence", default="nm-01")
    p.add_argument("--gallery-view", default="090", choices=VIEWS)
    p.add_argument("--probe-sequences", nargs="+", default=["nm-05", "nm-06"])
    p.add_argument("--views", nargs="+", default=VIEWS, choices=VIEWS)
    p.add_argument("--models", nargs="+", help="default: every ready model")
    p.add_argument("--output", type=Path, help="default: results/registry_scenario/<UTC time>")
    p.add_argument("--timeout", type=float, default=600)
    return p


class Api:
    def __init__(self, url: str, timeout: float):
        self.url = url.rstrip("/") + PREFIX
        self.timeout = timeout

    def __call__(self, method: str, path: str, **kwargs):
        try:
            response = requests.request(method, self.url + path, timeout=self.timeout, **kwargs)
        except requests.ConnectionError:
            raise SystemExit(f"Cannot reach the API at {self.url.removesuffix(PREFIX)}. Start it first.") from None
        if not response.ok:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise RuntimeError(f"{method} {path}: {response.status_code} {detail}")
        return response.json()

    def files(self) -> set[str]:
        names, offset = [], 0
        while True:
            page = self("GET", "/files", params={"offset": offset, "limit": 5000})
            names += page["files"]
            offset += len(page["files"])
            if not page["files"] or offset >= page["total"]:
                return set(names)


def casia_path(subject: str, sequence: str, view: str) -> str:
    return f"{subject}/{sequence}/{view}/{view}.pkl"


def prepare_registry(api: Api, plan: dict[str, str]) -> dict[str, str]:
    registered = {p["person_id"]: [c["source"] for c in p["clips"]] for p in api("GET", "/registry/persons")}
    conflicts = [f"{person}: {sources}" for person, sources in registered.items() if sources != [plan.get(person)]]
    if conflicts:
        raise SystemExit(
            "The registry holds people or clips outside this scenario:\n  "
            + "\n  ".join(conflicts)
            + "\nUse an empty registry_dir, or delete these people first."
        )
    added = {}
    for person, source in plan.items():
        if person not in registered:
            api("POST", "/registry/persons", json={"person_id": person, "files": [source]})
            added[person] = source
    return added


def run_queries(api: Api, models: list[str], probes: list[tuple], available: set[str], people: list[str]):
    rows = []
    for model in models:
        for number, (subject, sequence, view, path) in enumerate(probes, start=1):
            row = {"model": model, "subject": subject, "sequence": sequence, "view": view, "file": path}
            if path not in available:
                rows.append(row | {"status": "missing file"})
                continue
            started = time.perf_counter()
            try:
                result = api("POST", "/query", json={"model": model, "file": path, "top_k": len(people)})
            except RuntimeError as exc:
                rows.append(row | {"status": f"error: {exc}"})
                continue
            elapsed = (time.perf_counter() - started) * 1000
            ranking = [m["person_id"] for m in result["matches"]]
            top = result["matches"][0]
            rows.append(
                row
                | {
                    "status": "ok",
                    "predicted": result["predicted_person"],
                    "correct": result["predicted_person"] == subject,
                    "true_rank": ranking.index(subject) + 1 if subject in ranking else None,
                    "distance": top["distance"],
                    "closest_clip": top["closest_clip"],
                    "ms": round(elapsed, 1),
                }
            )
            if number % 20 == 0 or number == len(probes):
                print(f"{model}: {number}/{len(probes)} queries", flush=True)
    return rows


def accuracy(rows: list[dict]) -> dict:
    done = [r for r in rows if r["status"] == "ok"]
    hits = sum(r["correct"] for r in done)
    return {"correct": hits, "queries": len(done), "rank1": round(100 * hits / len(done), 2) if done else None}


def latency(rows: list[dict]) -> dict:
    times = [r["ms"] for r in rows if r["status"] == "ok"]
    if not times:
        return {}
    rest = sorted(times[1:]) or times
    return {
        "first_ms": times[0],
        "median_ms": round(statistics.median(rest), 1),
        "p95_ms": round(rest[min(len(rest) - 1, int(0.95 * len(rest)))], 1),
        "mean_ms": round(statistics.fmean(rest), 1),
    }


def summarise(rows: list[dict], models: list[str], people: list[str], gallery_view: str) -> dict:
    summary = {}
    for model in models:
        own = [r for r in rows if r["model"] == model]
        matrix = {t: {p: 0 for p in people} for t in people}
        for r in own:
            if r["status"] == "ok" and r["predicted"] in people:
                matrix[r["subject"]][r["predicted"]] += 1
        summary[model] = {
            "overall": accuracy(own),
            "same_view": accuracy([r for r in own if r["view"] == gallery_view]),
            "cross_view": accuracy([r for r in own if r["view"] != gallery_view]),
            "by_sequence": {
                s: accuracy([r for r in own if r["sequence"] == s]) for s in sorted({r["sequence"] for r in own})
            },
            "by_view": {v: accuracy([r for r in own if r["view"] == v]) for v in sorted({r["view"] for r in own})},
            "missing_files": sum(r["status"] == "missing file" for r in own),
            "errors": sum(r["status"].startswith("error") for r in own),
            "latency": latency(own),
            "confusion": matrix,
        }
    return summary


def cell(result: dict) -> str:
    return "–" if result["rank1"] is None else f"{result['rank1']:.1f} ({result['correct']}/{result['queries']})"


def markdown(meta: dict, summary: dict) -> str:
    models = list(summary)
    lines = [
        "# Registry scenario",
        "",
        f"- API: {meta['api_url']} · {meta['finished_utc']} UTC",
        f"- Registered: {len(meta['people'])} people ({meta['people'][0]}–{meta['people'][-1]}), "
        f"one clip each: {meta['gallery_sequence']} at view {meta['gallery_view']}",
        f"- Queries: {', '.join(meta['probe_sequences'])} × {len(meta['views'])} views per person",
        "- One registered clip per person, so these numbers are not comparable to the CASIA-B cross-view protocol.",
        "",
        "| Model | Checkpoint | Precision | Device |",
        "|---|---|---|---|",
    ]
    for model in models:
        info = meta["models"][model]
        lines.append(
            f"| {model} | `{str(info.get('checkpoint_sha256', ''))[:12]}` | {info.get('precision', '?')} | {info.get('device', '?')} |"
        )
    lines += ["", "## Rank-1 accuracy (%)", "", "| | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for label, key in [("Overall", "overall"), ("Same view", "same_view"), ("Cross view", "cross_view")]:
        lines.append(f"| {label} | " + " | ".join(cell(summary[m][key]) for m in models) + " |")
    for sequence in summary[models[0]]["by_sequence"]:
        lines.append(f"| {sequence} | " + " | ".join(cell(summary[m]["by_sequence"][sequence]) for m in models) + " |")
    lines += [
        "",
        "## Rank-1 by query view (%)",
        "",
        "| View | " + " | ".join(models) + " |",
        "|---" * (len(models) + 1) + "|",
    ]
    for view in summary[models[0]]["by_view"]:
        mark = " (registered view)" if view == meta["gallery_view"] else ""
        lines.append(f"| {view}{mark} | " + " | ".join(cell(summary[m]["by_view"][view]) for m in models) + " |")
    lines += [
        "",
        "## Latency over HTTP (ms)",
        "",
        "| Model | First query | Median | p95 | Mean |",
        "|---|---|---|---|---|",
    ]
    for model in models:
        t = summary[model]["latency"]
        lines.append(
            f"| {model} | {t.get('first_ms', '–')} | {t.get('median_ms', '–')} | {t.get('p95_ms', '–')} | {t.get('mean_ms', '–')} |"
        )
    lines.append("")
    lines.append("Median, p95 and mean leave out the first query of each model.")
    for model in models:
        people = list(summary[model]["confusion"])
        lines += ["", f"## Confusion matrix: {model} (rows true, columns predicted)", ""]
        lines.append("| | " + " | ".join(people) + " |")
        lines.append("|---" * (len(people) + 1) + "|")
        for true in people:
            counts = summary[model]["confusion"][true]
            lines.append(f"| **{true}** | " + " | ".join(str(counts[p] or "·") for p in people) + " |")
    lines.append("")
    missing = {m: summary[m]["missing_files"] for m in models if summary[m]["missing_files"]}
    errors = {m: summary[m]["errors"] for m in models if summary[m]["errors"]}
    if missing:
        lines.append(f"Missing query files: {missing}")
    if errors:
        lines.append(f"Failed queries: {errors} (see queries.csv)")
    return "\n".join(lines) + "\n"


def write_outputs(output: Path, rows: list[dict], meta: dict, summary: dict) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fields = [
        "model",
        "subject",
        "sequence",
        "view",
        "file",
        "status",
        "predicted",
        "correct",
        "true_rank",
        "distance",
        "closest_clip",
        "ms",
    ]
    with (output / "queries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for model, result in summary.items():
        people = list(result["confusion"])
        with (output / f"confusion_{model}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true \\ predicted", *people])
            writer.writerows([true, *(result["confusion"][true][p] for p in people)] for true in people)
    (output / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, indent=2), encoding="utf-8")
    (output / "summary.md").write_text(markdown(meta, summary), encoding="utf-8")


def main(argv=None):
    args = parser().parse_args(argv)
    api = Api(args.api_url, args.timeout)
    health = api("GET", "/health")
    if health["status"] != "ready":
        raise SystemExit(f"The API is not ready (status: {health['status']}).")
    ready = [m for m, v in health["models"].items() if v["status"] == "ready"]
    models = args.models or ready
    unknown = sorted(set(models) - set(ready))
    if unknown:
        raise SystemExit(f"Not ready or unknown models: {unknown}. Ready: {ready}")

    available = api.files()
    plan = {s: casia_path(s, args.gallery_sequence, args.gallery_view) for s in args.subjects}
    absent = [s for s, path in plan.items() if path not in available]
    if absent:
        print(f"No registered clip available for {absent}; they are left out.", file=sys.stderr)
        plan = {s: path for s, path in plan.items() if s not in absent}
    if not plan:
        raise SystemExit("No subject has the planned registered clip.")
    added = prepare_registry(api, plan)
    print(f"Registry: {len(plan)} people ({len(added)} registered now, {len(plan) - len(added)} already there)")

    people = list(plan)
    probes = [(s, q, v, casia_path(s, q, v)) for s in people for q in args.probe_sequences for v in args.views]
    rows = run_queries(api, models, probes, available, people)
    meta = {
        "api_url": args.api_url,
        "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "people": people,
        "gallery_sequence": args.gallery_sequence,
        "gallery_view": args.gallery_view,
        "probe_sequences": args.probe_sequences,
        "views": args.views,
        "models": {m: health["models"][m]["info"] for m in models},
        "registered_now": added,
    }
    summary = summarise(rows, models, people, args.gallery_view)
    output = args.output or ROOT / "results/registry_scenario" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    write_outputs(output, rows, meta, summary)
    print(markdown(meta, summary))
    print(f"Saved to {output}")
    return summary


if __name__ == "__main__":
    main()
