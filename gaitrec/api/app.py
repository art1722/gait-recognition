"""FastAPI application: register people from skeleton sequences and identify new walkers among them."""

from __future__ import annotations

import threading
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI, HTTPException, Path, Query, Response, status
from pydantic import BaseModel, Field, model_validator

from .registry import CLIP_ID_PATTERN, PERSON_ID_PATTERN
from .service import EmptyRegistryError, GaitService, ModelOutputError, NotReadyError

API_PREFIX = "/api/v1"
MAX_CLIPS_PER_PERSON = 50
Skeleton = list[list[list[float]]]


class ProbeInput(BaseModel):
    file: str | None = Field(None, description="Skeleton file relative to data_root, e.g. 075/nm-05/090/090.pkl")
    skeleton: Skeleton | None = Field(None, description="(T, 17, 3) array: x, y, confidence per COCO-17 joint")

    @model_validator(mode="after")
    def one_input(self):
        if (self.file is None) == (self.skeleton is None):
            raise ValueError("Give exactly one of file or skeleton")
        return self


class QueryRequest(ProbeInput):
    model: str = Field(description="Model id from /health, e.g. gaitgraph1")
    top_k: int = Field(5, ge=1, le=50)


class RegisterRequest(BaseModel):
    person_id: str = Field(pattern=PERSON_ID_PATTERN, description="e.g. 075 or visitor-1")
    files: list[str] | None = Field(None, max_length=MAX_CLIPS_PER_PERSON)
    skeletons: list[Skeleton] | None = Field(None, max_length=MAX_CLIPS_PER_PERSON)

    @model_validator(mode="after")
    def one_source(self):
        if (self.files is None) == (self.skeletons is None) or not (self.files or self.skeletons):
            raise ValueError("Give a non-empty list of files or skeletons")
        return self


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc.args[0] if exc.args else exc)) from exc
    except ModelOutputError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc
    except (NotReadyError, EmptyRegistryError, FileExistsError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def create_app(service: GaitService, start: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        if start:
            service.start()
            threading.Thread(target=service.refresh_files, daemon=True).start()
        yield
        service.close()

    app = FastAPI(
        title="Gait recognition API",
        version="2.0.0",
        lifespan=lifespan,
        description="Register people from skeleton sequences and identify walkers with GaitGraph-1 or GaitGraph2.",
    )
    router = APIRouter(prefix=API_PREFIX)

    @router.get("/health", tags=["service"])
    def get_health():
        return service.health()

    @router.get("/files", tags=["files"])
    def list_files(
        prefix: str = "",
        offset: int = Query(0, ge=0),
        limit: int = Query(500, ge=1, le=5000),
        refresh: bool = Query(False, description="Scan data_root again before listing"),
    ):
        if refresh:
            service.refresh_files()
        return service.files(prefix, offset, limit)

    @router.get("/files/{path:path}", tags=["files"])
    def get_file(path: str):
        array = _call(service.load_file, path)
        return {"file": path, "shape": list(array.shape), "skeleton": array.tolist()}

    @router.post("/registry/persons", status_code=status.HTTP_201_CREATED, tags=["registry"])
    def register_person(request: RegisterRequest):
        return _call(service.register, request.person_id, request.files, request.skeletons)

    @router.get("/registry/persons", tags=["registry"])
    def list_persons():
        return service.persons()

    @router.get("/registry/persons/{person_id}/clips/{clip_id}", tags=["registry"])
    def get_registered_clip(
        person_id: str = Path(pattern=PERSON_ID_PATTERN), clip_id: str = Path(pattern=CLIP_ID_PATTERN)
    ):
        clip = _call(service.registered_clip, person_id, clip_id)
        array = clip.pop("skeleton")
        return {**clip, "shape": list(array.shape), "skeleton": array.tolist()}

    @router.delete("/registry/persons/{person_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["registry"])
    def delete_person(person_id: str = Path(pattern=PERSON_ID_PATTERN)):
        _call(service.delete_person, person_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post("/query", tags=["query"])
    def query(request: QueryRequest):
        return _call(service.query, request.model, request.file, request.skeleton, request.top_k)

    app.include_router(router)
    return app
