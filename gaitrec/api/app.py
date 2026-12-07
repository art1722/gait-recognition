"""FastAPI application serving GaitGraph-1 and GaitGraph2 on CASIA-B HRNet skeletons."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import APIRouter, FastAPI, HTTPException, Path, Query, Response, status
from pydantic import BaseModel, Field, model_validator

from .service import GaitService, NotReadyError

API_PREFIX = "/api/v1"
Skeleton = list[list[list[float]]]
ModelId = Path(description="Model id from /models, e.g. gaitgraph2")


class ProbeInput(BaseModel):
    clip_id: str | None = Field(None, description="Dataset clip, e.g. 075/nm-05/090")
    skeleton: Skeleton | None = Field(None, description="Uploaded (T, 17, 3) array: x, y, confidence")

    @model_validator(mode="after")
    def one_input(self):
        if (self.clip_id is None) == (self.skeleton is None):
            raise ValueError("Give exactly one of clip_id or skeleton")
        return self


class IdentificationRequest(ProbeInput):
    top_k: int = Field(5, ge=1, le=50)
    exclude_same_view: bool | None = Field(None, description="Default: true for dataset probes")
    gallery_view: str | None = Field(None, description="Search one gallery view only, e.g. 090")


class EnrollmentRequest(BaseModel):
    label: str = Field(min_length=1, max_length=64)
    skeleton: Skeleton


def _call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc.args[0] if exc.args else exc)) from exc
    except NotReadyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def create_app(service: GaitService, start: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app):
        if start:
            service.start()
        yield
        service.close()

    app = FastAPI(
        title="Gait recognition API",
        version="1.0.0",
        lifespan=lifespan,
        description="GaitGraph-1 and GaitGraph2 transfer on CASIA-B HRNet skeletons (NM).",
    )
    router = APIRouter(prefix=API_PREFIX)

    @router.get("/health", tags=["service"])
    def get_health():
        return {
            "status": "ok",
            "split": service.settings.split,
            "models": {s["id"]: s["status"] for s in service.models()},
        }

    @router.get("/models", tags=["models"])
    def list_models():
        return service.models()

    @router.get("/models/{model_id}", tags=["models"])
    def get_model(model_id: str = ModelId):
        return _call(service.model, model_id)

    @router.get("/clips", tags=["clips"])
    def list_clips(
        role: Literal["gallery", "probe"] | None = None,
        subject: str | None = Query(None, pattern=r"^\d{3}$"),
        view: str | None = Query(None, pattern=r"^\d{3}$"),
    ):
        return {"split": service.settings.split, "clips": service.clips(role, subject, view)}

    @router.get("/clips/{subject}/{sequence}/{view}", tags=["clips"])
    def get_clip(subject: str, sequence: str, view: str):
        identifier = f"{subject}/{sequence}/{view}"
        record = _call(service.record, identifier)
        array = service.skeleton(identifier)
        return {
            "clip_id": identifier,
            "subject": record["subject"],
            "sequence": record["sequence"],
            "view": record["view"],
            "shape": list(array.shape),
            "skeleton": array.tolist(),
        }

    @router.post("/models/{model_id}/embeddings", tags=["recognition"])
    def create_embedding(request: ProbeInput, model_id: str = ModelId):
        vector = _call(service.embed, model_id, request.clip_id, request.skeleton)
        return {"model": model_id, "dimension": int(vector.shape[0]), "embedding": vector.tolist()}

    @router.post("/models/{model_id}/identifications", tags=["recognition"])
    def create_identification(request: IdentificationRequest, model_id: str = ModelId):
        return _call(
            service.identify,
            model_id,
            request.clip_id,
            request.skeleton,
            request.top_k,
            request.exclude_same_view,
            request.gallery_view,
        )

    @router.get("/models/{model_id}/evaluation", tags=["recognition"])
    def get_evaluation(model_id: str = ModelId):
        return _call(service.evaluate, model_id)

    @router.get("/models/{model_id}/enrollments", tags=["enrollments"])
    def list_enrollments(model_id: str = ModelId):
        return _call(service.enrollments, model_id)

    @router.post("/models/{model_id}/enrollments", status_code=status.HTTP_201_CREATED, tags=["enrollments"])
    def create_enrollment(request: EnrollmentRequest, response: Response, model_id: str = ModelId):
        enrollment = _call(service.enroll, model_id, request.label, request.skeleton)
        response.headers["Location"] = f"{API_PREFIX}/models/{model_id}/enrollments/{enrollment['id']}"
        return enrollment

    @router.get("/models/{model_id}/enrollments/{enrollment_id}", tags=["enrollments"])
    def get_enrollment(enrollment_id: str, model_id: str = ModelId):
        return _call(service.enrollment, model_id, enrollment_id)

    @router.delete(
        "/models/{model_id}/enrollments/{enrollment_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["enrollments"]
    )
    def delete_enrollment(enrollment_id: str, model_id: str = ModelId):
        _call(service.delete_enrollment, model_id, enrollment_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    app.include_router(router)
    return app
