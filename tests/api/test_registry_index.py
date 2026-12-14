"""Registry startup refuses an index.json whose entries miss fields the API reads."""

import json

import numpy as np
import pytest

from gaitrec.api.registry import Registry


def registered(root):
    Registry(root).add("075", [("075/nm-01/090/090.pkl", np.ones((30, 17, 3), np.float32))], {})
    return root / "index.json"


def snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "damage, message",
    [
        (lambda person, clip: clip.pop("source"), "has no source"),
        (lambda person, clip: clip.update(source=""), "has no source"),
        (lambda person, clip: clip.update(source=7), "has no source"),
        (lambda person, clip: clip.pop("frames"), "no valid frame count"),
        (lambda person, clip: clip.update(frames=0), "no valid frame count"),
        (lambda person, clip: clip.update(frames="30"), "no valid frame count"),
        (lambda person, clip: clip.update(frames=True), "no valid frame count"),
        (lambda person, clip: person.pop("created_at"), "no registration time"),
        (lambda person, clip: person.update(created_at=None), "no registration time"),
    ],
)
def test_incomplete_entries_are_refused_without_changes(tmp_path, damage, message):
    index = registered(tmp_path)
    contents = json.loads(index.read_text())
    person = contents["persons"]["075"]
    damage(person, person["clips"][0])
    index.write_text(json.dumps(contents))
    before = snapshot(tmp_path)
    with pytest.raises(ValueError, match=message):
        Registry(tmp_path)
    assert snapshot(tmp_path) == before


def test_complete_entries_still_load(tmp_path):
    registered(tmp_path)
    summary = Registry(tmp_path).summary("075")
    assert summary["clips"][0]["source"] == "075/nm-01/090/090.pkl" and summary["clips"][0]["frames"] == 30
