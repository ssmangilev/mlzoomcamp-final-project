from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Request
from contextlib import asynccontextmanager

from service import ModelService
from transform import image_transform


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model_service = ModelService(
        "best_model.pth",
        image_transform
    )
    yield

app = FastAPI(lifespan=lifespan)


def get_model_service(request: Request):
    return request.app.state.model_service


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict-image")
async def predict_image(
    file: UploadFile = File(...),
    model_service: ModelService = Depends(get_model_service),
):
    if file.content_type not in {"image/jpeg", "image/png"}:
        raise HTTPException(400, "Unsupported image type")

    image_bytes = await file.read()
    result = model_service.predict_image(image_bytes)

    print("DEBUG RESULT:", result, type(result["model"]), type(result["year"]))

    return {
        "__fingerprint__": "LOCAL_CONTAINER_DEBUG",
        **result
    }
    # return model_service.predict_image(image_bytes)
