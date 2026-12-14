"""Streamlit demo against the real FastAPI app, with synthetic models on a small CASIA-B-style folder."""

import json

from demo_support import SUBJECTS, skeleton, started, texts


def test_sidebar_shows_readiness_and_empty_registry(service):
    app = started()
    assert any("ready" in t for t in texts(app.sidebar.success))
    assert any("Nobody is registered" in t for t in texts(app.info))


def test_register_then_delete_with_no_content_response(service):
    app = started()
    assert app.text_input(key="register-person").value == "075"
    app.button(key="register").click().run()
    assert not app.exception and not app.error
    assert any("Registered 075 with 1 clip" in t for t in texts(app.success))
    assert [p["person_id"] for p in service.persons()] == ["075"]
    assert service.persons()[0]["clips"][0]["source"] == "075/nm-01/090/090.pkl"

    app.checkbox(key="delete-confirm").check().run()
    app.button(key="delete").click().run()
    assert not app.exception and not app.error
    assert any("Deleted 075" in t for t in texts(app.success))
    assert service.persons() == []


def test_group_registration_skips_and_warns(service):
    service.register("076", files=["076/nm-05/000/000.pkl"])
    app = started()
    assert app.number_input(key="group-from").value == 75 and app.number_input(key="group-to").value == 77
    assert any("different clip" in t for t in texts(app.warning))
    app.button(key="group-register").click().run()
    assert not app.exception and not app.error
    assert any("Registered 2" in t and "different clip 1" in t for t in texts(app.success))
    sources = {p["person_id"]: [c["source"] for c in p["clips"]] for p in service.persons()}
    assert sources == {
        "075": ["075/nm-01/090/090.pkl"],
        "076": ["076/nm-05/000/000.pkl"],
        "077": ["077/nm-01/090/090.pkl"],
    }


def test_query_compares_models_side_by_side(service):
    for subject in SUBJECTS:
        service.register(subject, files=[f"{subject}/nm-01/090/090.pkl"])
    app = started()
    app.number_input(key="query-subject").set_value(76)
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    assert [m.value for m in app.metric] == ["076 ✅", "076 ✅"]
    assert any("The models agree: 076" in t for t in texts(app.success))
    assert not any("Self-match" in t for t in texts(app.warning))

    app.number_input(key="query-subject").set_value(75)
    app.selectbox(key="query-sequence").select("nm-01")
    app.selectbox(key="query-view").select("090")
    app.button(key="query").click().run()
    assert any("Self-match" in t for t in texts(app.warning))


def test_query_result_survives_an_unrelated_rerun(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.button(key="query").click().run()
    assert len(app.metric) == 2
    app.slider(key="query-top-k").set_value(3).run()
    assert len(app.metric) == 2


def test_closest_uploaded_clip_is_shown(service):
    service.register("077", skeletons=[skeleton("077", "000").tolist(), skeleton("077", "180").tolist()])
    app = started()
    app.number_input(key="query-subject").set_value(77)
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    titles = [t for t in texts(app.markdown) if "Closest registered clip: 077" in t and "upload" in t]
    assert len(titles) == 2


def test_unregistered_subject_shows_no_correctness(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.number_input(key="query-subject").set_value(77)
    app.button(key="query").click().run()
    assert any("Subject 077" in t and "not registered" in t for t in texts(app.warning))
    assert all("✅" not in m.value and "❌" not in m.value for m in app.metric)


def test_typed_person_id_is_kept_until_the_subject_changes(service):
    app = started()
    app.text_input(key="register-person").input("visitor-1").run()
    app.selectbox(key="register-sequence").select("nm-05").run()
    assert app.text_input(key="register-person").value == "visitor-1"
    app.button(key="register").click().run()
    assert [p["person_id"] for p in service.persons()] == ["visitor-1"]
    app.number_input(key="register-subject").set_value(77).run()
    assert app.text_input(key="register-person").value == "077"


def player_settings(app):
    return [json.loads(f.proto.srcdoc.split("const DATA = ", 1)[1].split(";\n", 1)[0]) for f in app.get("iframe")]


def test_group_range_follows_the_first_subject(service):
    app = started()
    app.number_input(key="group-from").set_value(76).run()
    assert app.number_input(key="group-to").value == 77
    assert app.number_input(key="group-to").min == 76
    assert [row for row in app.dataframe[0].value["person"]] == ["076", "077"]


def test_subject_without_files_is_reported(service, tmp_path):
    (tmp_path / "data/076").rename(tmp_path / "absent")
    app = started()
    app.number_input(key="query-subject").set_value(76).run()
    assert not app.exception
    assert any("No CASIA-B files for subject 076" in t for t in texts(app.warning))
    assert app.button(key="query").disabled


def test_empty_upload_is_rejected(service):
    app = started()
    app.radio(key="query-source").set_value("Upload (.npy or .json)").run()
    app.file_uploader(key="query-upload").upload("empty.json", b"[]", "application/json").run()
    assert not app.exception
    assert any("(T, 17, 3)" in t for t in texts(app.error))
    assert app.button(key="query").disabled


def test_player_settings_reach_every_player(service):
    app = started()
    assert player_settings(app)[0] | {"frames": None} == {
        "frames": None,
        "fps": 25,
        "height": 420,
        "dark": False,
        "loop": True,
        "follow": False,
        "sides": True,
    }
    app.toggle(key="player-dark").set_value(True)
    app.toggle(key="player-loop").set_value(False)
    app.toggle(key="player-follow").set_value(True)
    app.toggle(key="player-sides").set_value(False).run()
    settings = player_settings(app)
    assert settings and all(s["dark"] and not s["loop"] and s["follow"] and not s["sides"] for s in settings)
    assert len(settings[0]["frames"]) == 30 and len(settings[0]["frames"][0]) == 17


def test_subject_box_and_list_stay_in_step(service):
    app = started()
    app.selectbox(key="query-subject-list").select("077").run()
    assert app.number_input(key="query-subject").value == 77
    assert app.get("markdown") and any("077/nm-05" in t for t in texts(app.markdown))
    app.number_input(key="query-subject").set_value(76).run()
    assert app.selectbox(key="query-subject-list").value == "076"
    app.selectbox(key="group-from-list").select("076").run()
    assert app.number_input(key="group-to").value == 77
    assert app.selectbox(key="group-to-list").value == "077"
    assert app.selectbox(key="group-to-list").options == ["076", "077"]
