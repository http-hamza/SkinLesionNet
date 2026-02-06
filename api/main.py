from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
import io
import numpy as np
# from model_loader import model, index_to_label
# from image_preprocessing import preprocess_image
# from schemas import PredictionResponse

##
from .model_loader import model, index_to_label
from .image_preprocessing import preprocess_image
from .schemas import PredictionResponse


app = FastAPI(
    title="SkinLesionNet API",
    description="Skin lesion classification using deep learning",
    version="1.0"
)

@app.get("/")
def root():
    return {"message": "SkinLesionNet API is running"}

@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        processed_image = preprocess_image(image)
        predictions = model.predict(processed_image)

        class_index = int(np.argmax(predictions))
        confidence = float(np.max(predictions))

        return PredictionResponse(
            predicted_class=index_to_label[class_index],
            confidence=confidence
        )

    except Exception as e:
        return JSONResponse(
            status_code=400,
            content={"error": str(e)}
        )
