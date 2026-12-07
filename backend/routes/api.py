"""Local REST endpoints; multipart uploads stay in bounded memory buffers."""

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from backend.config import MODEL_IDS
from backend.schemas import PredictionResponse
from src.data.prepare import CLASS_MAPPING
from src.inference.predict import DISCLAIMER, MAX_UPLOAD_BYTES, RECOMMENDATIONS


router = APIRouter(prefix="/api")
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024


class UploadTooLarge(MultiPartException):
    pass


class MemoryMultipartParser(MultiPartParser):
    # The stream is capped below this threshold, so temporary files never roll
    # onto disk. Keep the parser's standard multipart validation/cleanup behavior.
    spool_max_size = MAX_REQUEST_BYTES


def get_service(request: Request):
    return request.app.state.service


@router.get("/health")
def health(service=Depends(get_service)):
    result = service.health()
    return JSONResponse(result, status_code=200 if result["ready"] else 503)


@router.get("/models")
def models(service=Depends(get_service)):
    return {"default_model": "mobilenet_v2", "models": service.model_list()}


@router.get("/classes")
def classes(service=Depends(get_service)):
    if not service.mapping_ready:
        raise HTTPException(503, "Class mapping unavailable.")
    return {"classes": [{"class_name": name, "class_index": index, "sorting_recommendation": RECOMMENDATIONS[name]}
                        for name, index in CLASS_MAPPING.items()], "disclaimer": DISCLAIMER}


@router.get("/metrics")
def metrics(service=Depends(get_service)):
    if not service.metrics:
        raise HTTPException(503, "Evaluation artifacts unavailable.")
    return {"status": "ok" if len(service.metrics) == len(MODEL_IDS) else "degraded", "models": service.metrics,
            "unavailable_models": [name for name in MODEL_IDS if name not in service.metrics]}


@router.get("/experiments")
def experiments(service=Depends(get_service)):
    result = {"status": "ok" if len(service.experiments) == len(MODEL_IDS) else "degraded",
              "models": service.experiments, "unavailable_models": list(service.experiment_errors),
              "errors": service.experiment_errors, "benchmark": service.benchmark}
    if not service.experiments:
        result["status"] = "unavailable"
        return JSONResponse(result, status_code=503)
    return result


@router.get("/metrics/{model_id}")
def model_metrics(model_id: str, service=Depends(get_service)):
    if model_id not in MODEL_IDS:
        raise HTTPException(404, "Unknown model identifier.")
    if model_id not in service.metrics:
        raise HTTPException(503, "Evaluation artifact unavailable for this model.")
    return {"model_id": model_id, "metrics": service.metrics[model_id]}


@router.post("/predict", response_model=PredictionResponse, openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["image"], "properties": {
            "image": {"type": "string", "format": "binary"},
            "model_id": {"type": "string", "enum": list(MODEL_IDS), "default": "mobilenet_v2"},
        },
    }}}},
})
async def predict(request: Request, service=Depends(get_service)):
    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise HTTPException(415, "Expected a multipart image upload.")

    async def limited_stream():
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_REQUEST_BYTES:
                raise UploadTooLarge("Upload exceeds request size limit.")
            yield chunk

    try:
        parser = MemoryMultipartParser(request.headers, limited_stream(), max_files=1, max_fields=1, max_part_size=128)
        form = await parser.parse()
    except UploadTooLarge:
        raise HTTPException(413, "Upload exceeds the 5 MiB image limit.") from None
    except Exception:
        raise HTTPException(400, "Malformed multipart upload.") from None
    try:
        upload = form.get("image")
        model_id = form.get("model_id", "mobilenet_v2")
        if not isinstance(upload, UploadFile) or not isinstance(model_id, str) or any(key not in {"image", "model_id"} for key in form):
            raise HTTPException(422, "Provide an image file and optional model_id.")
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await form.close()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 5 MiB limit.")
    return await run_in_threadpool(service.predict, data, model_id)
