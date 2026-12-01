# Plant Disease Detection API - Hugging Face Spaces (DINOv2)
# Repond au format attendu par pages/1_Detection.py (diagnostic, confidence,
# confidence_pct, is_uncertain, top3). quality/reliability/crop/category/conseil
# sont volontairement omis pour l'instant : le client a deja un repli "-".

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from PIL import Image
import io
import torch
import os
from typing import Literal

import model_core
from model_core import load_model_and_metadata, infer_on_image, DEVICE

app = FastAPI(
    title="Sènè Disease F2 API",
    description="Plant disease and pest diagnosis using the F2 model",
    version="3.0.0",
)

model: model_core.F2Model | None = None
idx_to_class: list[str] | None = None


def load_model():
    global model, idx_to_class
    try:
        print("Loading F2 model from Hugging Face Hub...")
        model, idx_to_class, _ = load_model_and_metadata()
        torch.set_grad_enabled(False)
        print("Model loaded successfully!")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False


@app.on_event("startup")
async def startup_event():
    if not load_model():
        print("Model loading failed - API will return errors")


@app.get("/")
async def root():
    return {
        "message": "Plant Disease Detection API (DINOv2)",
        "status": "running",
        "model_loaded": model is not None,
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None,
        "device": str(DEVICE),
        "metadata_classes": len(idx_to_class) if idx_to_class else 0,
    }


@app.get("/version")
async def version():
    return {
        "model_loaded": model is not None,
        "loaded_model_path": model_core.LOADED_MODEL_PATH,
        "model_repo": model_core.MODEL_REPO,
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    mode: Literal["auto", "disease", "insect", "all"] = Form("auto"),
    culture: str = Form(""),
):
    """
    Predict plant disease from image.
    Retourne un dict compatible avec 1_Detection.py (etape "detection seule").
    """
    if model is None or idx_to_class is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        result = infer_on_image(
            model,
            idx_to_class,
            image,
            DEVICE,
            top_k=3,
            diagnostic_mode=mode,
            culture=culture or None,
        )

        pred_disease = result["predicted_disease"]
        confidence = result["predicted_similarity"] or 0.0
        # Seuil provisoire à recalibrer sur des photos de terrain F2.
        is_uncertain = confidence < 0.30

        top3 = [
            {
                "rank": r["rank"],
                "display_name": r["disease"],
                "disease": r["disease"],
                "confidence": r["similarity"],
                "confidence_pct": f"{r['similarity']*100:.1f}%",
            }
            for r in result["topk_prototypes"][:3]
        ]

        return {
            "diagnostic": pred_disease,
            "confidence": confidence,
            "confidence_pct": f"{confidence*100:.1f}%",
            "is_uncertain": is_uncertain,
            "top3": top3,
            "predicted_disease": pred_disease,
            "predicted_score": confidence,
            "is_unknown": is_uncertain,
            "topk_neighbors": [],
            "proto_ranking": [
                {
                    "rank": item["rank"],
                    "disease": item["disease"],
                    "similarity": item["similarity"],
                }
                for item in result["topk_prototypes"]
            ],
            "culture_predicted": result["culture_predicted"],
            "type_predicted": result["type_predicted"],
        }

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)