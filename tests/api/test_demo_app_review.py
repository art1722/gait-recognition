"""Streamlit client state: person ID, delete consent, verdict snapshots, bad files, missing subjects, stale clips."""

import json

from demo_support import started, texts


def test_person_follows_subject(service):
    app = started()
    app.selectbox(key="register-subject").select("076").run()
    assert app.text_input(key="register-person").value == "076"


def test_delete_consent_is_person_specific(service):
    app = started()
    app.button(key="group-register").click().run()
    app.checkbox(key="delete-confirm").check().run()
    app.selectbox(key="delete-person").select("076").run()
    assert app.button(key="delete").disabled


def test_delete_requires_fresh_consent_for_next_person(service):
    app = started()
    app.button(key="group-register").click().run()
    app.checkbox(key="delete-confirm").check().run()
    app.button(key="delete").click().run()
    assert len(service.persons()) == 2
    assert app.button(key="delete").disabled


def test_no_retroactive_verdict(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.selectbox(key="query-subject").select("076").run()
    app.button(key="query").click().run()
    assert any("not registered" in t for t in texts(app.warning))
    app.button(key="group-register").click().run()
    assert len(service.persons()) == 3
    assert all("❌" not in m.value for m in app.metric)


def test_bad_preview_does_not_break_ui(service, tmp_path):
    (tmp_path / "data/075/nm-01/090/090.pkl").write_bytes(b"")
    app = started()
    assert app.error or app.warning


def test_group_reports_entirely_missing_subject(service, tmp_path):
    (tmp_path / "data/076").rename(tmp_path / "absent")
    app = started()
    app.button(key="group-register").click().run()
    assert any("missing file 1" in t for t in texts(app.success))


def test_deleted_match_animation_disappears(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.button(key="query").click().run()
    assert any("Closest registered clip: 075" in c.proto.spec for c in app.get("plotly_chart"))
    app.checkbox(key="delete-confirm").check().run()
    app.button(key="delete").click().run()
    assert not service.persons()
    assert not any("Closest registered clip: 075" in c.proto.spec for c in app.get("plotly_chart"))


def test_invalid_empty_clip_list_does_not_erase_stored_files(service, tmp_path):
    from gaitrec.api.registry import Registry

    service.register("075", files=["075/nm-01/090/090.pkl"])
    root = tmp_path / "registry"
    index = root / "index.json"
    contents = json.loads(index.read_text())
    contents["persons"]["075"]["clips"] = []
    index.write_text(json.dumps(contents))
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    refused = False
    try:
        Registry(root)
    except ValueError:
        refused = True
    changes = [p.name for p, data in before.items() if not p.exists() or p.read_bytes() != data]
    assert not changes, changes
    assert refused


def test_picker_reaches_second_page(service, monkeypatch):
    original = service.files
    names = [f"000_misc/{i}.npy" for i in range(5000)] + original("", 0, 500)["files"]
    offsets = []

    def page(prefix, offset, limit):
        offsets.append(offset)
        return {"files": names[offset : offset + limit], "offset": offset, "total": len(names)}

    monkeypatch.setattr(service, "files", page)
    app = started()
    assert len(offsets) >= 2
    assert "077" in app.selectbox(key="query-subject").options
