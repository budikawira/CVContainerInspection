from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import io, base64
from collections import Counter

app = FastAPI()
model = YOLO("best.pt")

templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/detect", response_class=HTMLResponse)
async def detect(request: Request, file: UploadFile = File(...)):
    # Load image into memory
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")

    # Run YOLO in memory
    results = model(image, conf=0.25)
    boxes = results[0].boxes
    names = model.names

    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()

    detected_classes = []

    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        label = f"{names[cls_id]} ({conf * 100:.1f}%)"
        draw.rectangle(xyxy, outline="red", width=3)
        draw.text((xyxy[0], xyxy[1] - 10), label, fill="red", font=font)
        detected_classes.append(names[cls_id])

    # Encode image to base64
    img_bytes = io.BytesIO()
    image.save(img_bytes, format="PNG")
    img_base64 = base64.b64encode(img_bytes.getvalue()).decode("utf-8")
    img_data_url = f"data:image/png;base64,{img_base64}"

    return templates.TemplateResponse("index.html", {
        "request": request,
        "result_image": img_data_url,
        "detections": dict(Counter(detected_classes))
    })
