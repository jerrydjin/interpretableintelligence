"""HTTP for ``ii lab``: the bench page and four JSON routes over one ``LabModel``, on this machine only."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from interpretableintelligence.lab.engine import LabError, LabModel

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_BODY_BYTES = 8 * 1024 * 1024


class BlockBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_id: str
    block: int
    neurons: list[int] = []


class ExperimentBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_id: str
    block: int
    neurons: list[int]
    verb: str
    value: float = 4.0


class FindBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_id: str
    label: str | None = None
    box: list[float] | None = None


class NeuronBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    image_id: str
    block: int
    neuron: int


def index_samples(lab: LabModel) -> int:
    """The bundled example pictures, always in the gallery, with their credits."""
    import json

    folder = STATIC / "lab" / "samples"
    samples = json.loads((folder / "samples.json").read_text(encoding="utf-8"))
    credits = {s["file"]: {"credit": s.get("credit"), "url": s.get("url")} for s in samples}
    return lab.index_folder(folder, credits=credits)


def create_app(lab: LabModel) -> FastAPI:
    app = FastAPI(title="ii lab", docs_url=None, redoc_url=None, openapi_url=None)
    lock = asyncio.Lock()  # one experiment at a time: the hooks live on the shared model

    @app.exception_handler(LabError)
    async def _lab_error(_request: Request, exc: LabError) -> JSONResponse:
        return JSONResponse({"error": {"code": exc.code, "message": exc.message}}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = (exc.errors() or [{}])[0]
        where = ".".join(str(part) for part in first.get("loc", ()) if part != "body")
        return JSONResponse({"error": {"code": "bad_request", "message": f"{where}: {first.get('msg', 'invalid')}"}}, status_code=400)

    async def run(fn, *args):
        async with lock:
            return await asyncio.to_thread(fn, *args)

    @app.get("/lab/v1/model")
    def model() -> dict:
        return lab.info()

    @app.post("/lab/v1/read")
    async def read(request: Request) -> dict:
        if request.headers.get("content-type", "").split(";")[0].strip() != "application/octet-stream":
            raise LabError(f"send the picture as application/octet-stream: {lab.size} x {lab.size} RGB, 8 bits each")
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            raise LabError("picture too large")
        return await run(lab.read, body)

    @app.post("/lab/v1/block")
    async def block(body: BlockBody) -> dict:
        return await run(lab.block, body.image_id, body.block, body.neurons)

    @app.post("/lab/v1/experiment")
    async def experiment(body: ExperimentBody) -> dict:
        return await run(lab.experiment, body.image_id, body.block, body.neurons, body.verb, body.value)

    @app.post("/lab/v1/find")
    async def find(body: FindBody) -> dict:
        if (body.label is None) == (body.box is None):
            raise LabError("find by a class (label) or by a box on the picture, not both")
        if body.label is not None:
            return await run(lab.find_class, body.image_id, body.label)
        return await run(lab.find_region, body.image_id, body.box)

    @app.post("/lab/v1/neuron")
    async def neuron(body: NeuronBody) -> dict:
        return await run(lab.neuron, body.image_id, body.block, body.neuron)

    @app.get("/lab/v1/gallery/{index}.jpg")
    async def gallery(index: int) -> Response:
        data = await asyncio.to_thread(lab.gallery_jpeg, index)
        return Response(data, media_type="image/jpeg", headers={"cache-control": "max-age=3600"})

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC / "lab" / "index.html", headers={"cache-control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
