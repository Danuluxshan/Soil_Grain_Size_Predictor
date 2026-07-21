from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms
import io
import torch
from model import load_model

app = FastAPI(title="Soil Grain Size Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = load_model('soil_grain_model.pth', device)

grain_cols = ['0.002','0.0063','0.02','0.063','0.2','0.63','2','6.3','20','63','200']

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor).cpu().numpy()[0]

    # Dict-ku badhilu ordered list of pairs return pannunga
    result = [{"diameter_mm": grain_cols[i], "percent": round(float(output[i]), 2)} for i in range(11)]
    return {"filename": file.filename, "grain_distribution": result}

@app.get("/health")
async def health():
    return {"status": "ok"}

app.mount("/", StaticFiles(directory="../static", html=True), name="static")