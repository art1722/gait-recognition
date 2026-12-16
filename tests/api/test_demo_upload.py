"""Registering people from uploaded skeleton files in the Streamlit demo."""

import io

import numpy as np
from demo_support import skeleton, started, texts

UPLOAD = "Upload (.npy or .json)"


def npy(array):
    buffer = io.BytesIO()
    np.save(buffer, array)
    return buffer.getvalue()


def upload_tab(app):
    app.radio(key="register-source").set_value(UPLOAD).run()
    return app


def uploader(app):
    return app.file_uploader(key=f"register-upload-{app.session_state['register-upload-round']}")


def register(app, person_id):
    app.text_input(key="register-person").input(person_id).run()
    app.button(key="register").click().run()
    assert not app.exception


def test_next_person_starts_with_an_empty_uploader(service):
    app = upload_tab(started())
    uploader(app).upload("walker_a.npy", npy(skeleton("075", "090", frames=30))).run()
    register(app, "walker-a")
    assert any("Registered walker-a with 1 clip" in t for t in texts(app.success))

    assert uploader(app).value in (None, [])
    assert app.text_input(key="register-person").value == ""
    uploader(app).upload("walker_b.npy", npy(skeleton("076", "090", frames=40))).run()
    register(app, "walker-b")

    clips = {p["person_id"]: [c["frames"] for c in p["clips"]] for p in service.persons()}
    assert clips == {"walker-a": [30], "walker-b": [40]}


def test_several_files_register_as_one_person_and_are_listed(service):
    app = upload_tab(started())
    files = uploader(app)
    files.upload("front.npy", npy(skeleton("077", "000", frames=30)))
    files.upload("side.npy", npy(skeleton("077", "090", frames=35))).run()
    assert any("2 file(s)" in t and "front.npy, side.npy" in t for t in texts(app.caption))
    register(app, "walker-c")
    assert [c["frames"] for c in service.persons()[0]["clips"]] == [30, 35]


def test_failed_registration_keeps_the_input_for_a_retry(service):
    service.register("taken", files=["075/nm-01/090/090.pkl"])
    app = upload_tab(started())
    uploader(app).upload("walker_d.npy", npy(skeleton("077", "180", frames=25))).run()
    register(app, "taken")
    assert any("409" in t for t in texts(app.error))
    assert app.text_input(key="register-person").value == "taken"
    assert len(uploader(app).value) == 1

    register(app, "walker-d")
    persons = {p["person_id"]: [c["frames"] for c in p["clips"]] for p in service.persons()}
    assert persons == {"taken": [30], "walker-d": [25]}
