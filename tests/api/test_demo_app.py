"""Streamlit demo against the real FastAPI app, with synthetic models on a small CASIA-B-style folder."""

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
    assert app.selectbox(key="group-from").value == "075" and app.selectbox(key="group-to").value == "077"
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
    app.selectbox(key="query-subject").select("076")
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    assert [m.value for m in app.metric] == ["076 ✅", "076 ✅"]
    assert any("The models agree: 076" in t for t in texts(app.success))
    assert not any("Self-match" in t for t in texts(app.warning))

    app.selectbox(key="query-subject").select("075")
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
    app.selectbox(key="query-subject").select("077")
    app.selectbox(key="query-sequence").select("nm-05")
    app.selectbox(key="query-view").select("180")
    app.button(key="query").click().run()
    assert not app.exception and not app.error
    specs = [c.proto.spec for c in app.get("plotly_chart")]
    charts = [spec for spec in specs if "Closest registered clip: 077" in spec and "upload" in spec]
    assert len(charts) == 2


def test_unregistered_subject_shows_no_correctness(service):
    service.register("075", files=["075/nm-01/090/090.pkl"])
    app = started()
    app.selectbox(key="query-subject").select("077")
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
    app.selectbox(key="register-subject").select("077").run()
    assert app.text_input(key="register-person").value == "077"
