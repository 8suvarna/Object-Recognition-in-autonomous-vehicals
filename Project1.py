# app.py
# Simple Flask app:
# upload form
# analyze -> handle image upload, run YOLO detection, a CNN scene label, and produce text about surrounding
# Requirements:
# pip install flask ultralytics torchvision pillow opencv-python torch
import io
import os
import math
from PIL import Image
import numpy as np
from flask import Flask, request, render_template_string, send_file, jsonify
import cv2
import torch
from ultralytics import YOLO
from torchvision import models, transforms

app = Flask(__name__)
# -------------------------
# Configuration / models
# -------------------------
YOLO_WEIGHTS = os.environ.get("YOLO_WEIGHTS", "yolov8n")  
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load YOLO model (Ultralytics)
print("Loading YOLO model...", YOLO_WEIGHTS, "on", DEVICE)
yolo = YOLO(YOLO_WEIGHTS)

# Load a pretrained CNN for scene label (ImageNet labels, best-effort)
print("Loading MobileNetV2 (pretrained on ImageNet) for scene hint")
mobilenet = models.mobilenet_v2(pretrained=True).to(DEVICE).eval()

# simple imagenet label loader (downloaded once by torchvision usually)
IMAGENET_LABELS = None
try:
    # small mapping: torchvision doesn't provide labels; we attempt to read local file if present
    # but fallback to a tiny built-in map for common classes
    IMAGENET_LABELS = {}
    # A few human-friendly names for demonstration (not exhaustive).
    IMAGENET_LABELS.update({281: "tabby cat", 282: "tiger cat", 283: "Persian cat"})
except Exception:
    IMAGENET_LABELS = {}

# Image transforms for mobilenet
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Assumed real heights (meters) for quick monocular distance estimate (very approximate)
ASSUMED_HEIGHTS = {
    "person": 1.7,
    "car": 1.5,
    "truck": 3.0,
    "bus": 3.0,
    "motorbike": 1.2,
    "bicycle": 1.2,
    # default:
    "default": 1.5
}

# A simple RNN/LSTM placeholder class — optional use if you train one later.
import torch.nn as nn
class SimpleLSTMDesc(nn.Module):
    def __init__(self, input_dim=10, hidden=64, out_dim=128):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, out_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# If you have a trained LSTM description model, set path and load
LSTM_MODEL_PATH = os.environ.get("LSTM_MODEL_PATH", None)
lstm_model = None
if LSTM_MODEL_PATH and os.path.exists(LSTM_MODEL_PATH):
    lstm_model = SimpleLSTMDesc()
    lstm_model.load_state_dict(torch.load(LSTM_MODEL_PATH, map_location=DEVICE))
    lstm_model.to(DEVICE).eval()
    print("Loaded LSTM description model.")

# -------------------------
# Helper functions
# -------------------------
def pil_to_cv2(img_pil):
    arr = np.array(img_pil)
    if arr.ndim == 2:
        return arr
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def compute_direction_and_distance(img_w, img_h, bbox):
    """
    bbox: [x1,y1,x2,y2]
    returns: direction (left/center/right), normalized_center_x, bbox_height_pixels
    Also returns a rough distance estimate (meters) using assumed real height and simple pinhole model:
       distance = (real_height * focal_length_px) / bbox_height_px
    We don't know focal length; assume focal_px = img_w (very rough)
    """
    x1,y1,x2,y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bbox_h = max(1.0, y2 - y1)
    # direction
    if cx < img_w * 0.33:
        direction = "left"
    elif cx > img_w * 0.66:
        direction = "right"
    else:
        direction = "center"
    # rough focal guess
    focal_px = img_w  # rough heuristic
    return direction, cx / img_w, bbox_h, focal_px

def estimate_distance_for_class(class_name, bbox_h, focal_px, img_w):
    """very rough monocular distance estimate"""
    real_h = ASSUMED_HEIGHTS.get(class_name, ASSUMED_HEIGHTS["default"])
    if bbox_h <= 0:
        return None
    # distance = (real_height * focal_length_px) / bbox_height_pixels
    dist = (real_h * focal_px) / bbox_h
    # clamp and round
    if dist > 500:
        return None
    return round(float(dist), 1)

def top_scene_label(pil_img):
    """Run mobilenet to get a top scene-ish label (ImageNet top-1)."""
    try:
        inp = transform(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = mobilenet(inp)
            idx = int(out.argmax(dim=1)[0].cpu().numpy())
        # try to map idx to a friendly label (best-effort)
        label = IMAGENET_LABELS.get(idx, f"imagenet:{idx}")
        return label
    except Exception as e:
        return None

def generate_textual_summary(detections, scene_label, image_size):
    """
    detections: list of dicts with keys: name, conf, xyxy
    Returns a natural language summary describing surroundings.
    If an LSTM model is loaded, you could feed engineered features into it (not implemented here).
    """
    img_w, img_h = image_size
    counts = {}
    objects_info = []
    for d in detections:
        name = d["name"]
        counts[name] = counts.get(name, 0) + 1
        dirn, nx, bbox_h, focal = compute_direction_and_distance(img_w, img_h, d["xyxy"])
        dist = estimate_distance_for_class(name, bbox_h, focal, img_w)
        objects_info.append((name, round(d["conf"],2), dirn, dist))

    # Build sentences
    parts = []
    if scene_label:
        parts.append(f"Scene hint: {scene_label}.")
    if len(objects_info) == 0:
        parts.append("No relevant objects detected.")
    else:
        # group by direction
        by_dir = {}
        for name, conf, dirn, dist in objects_info:
            by_dir.setdefault(dirn, []).append((name, conf, dist))
        for dirn in ["left","center","right"]:
            items = by_dir.get(dirn, [])
            if not items:
                continue
            # summarize counts
            names = [it[0] for it in items]
            # simple frequency summary
            freqs = {}
            for n in names: freqs[n] = freqs.get(n,0)+1
            item_summ = ", ".join([f"{v} {k}" if v>1 else f"a {k}" for k,v in freqs.items()])
            # pick nearest distance if available
            dists = [it[2] for it in items if it[2] is not None]
            dist_text = ""
            if dists:
                nearest = min(dists)
                if nearest < 5:
                    dist_text = f" (nearest ~{nearest} m)"
                else:
                    dist_text = f" (nearest ~{nearest} m)"
            parts.append(f"On the {dirn}: {item_summ}{dist_text}.")
    # final safety hint
    parts.append("Note: distances are approximate (monocular estimate). For safety use LiDAR/stereo.")
    return " ".join(parts), objects_info

# -------------------------
# Routes / UI
# -------------------------
UPLOAD_HTML = """
<!doctype html>
<title>Upload Image - Surroundings Info</title>
<h2>Upload an image and get surroundings info (YOLO + CNN)</h2>
<form method=post enctype=multipart/form-data action="/analyze">
  <input type=file name=file>
  <input type=submit value="Analyze">
</form>
<p>Example: Place a photo of road/dashcam/person/car.</p>
"""

@app.route("/", methods=["GET"])
def index():
    return render_template_string(UPLOAD_HTML)

@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return "No file uploaded", 400
    f = request.files["file"]
    img_bytes = f.read()
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img_w, img_h = pil_img.size
    # Run YOLO detection (fast, returns Results for single image)
    # Use model.predict or model() — ultralytics accepts PIL/numpy
    try:
        results = yolo.predict(source=np.array(pil_img), conf=0.25, iou=0.45, verbose=False)
    except Exception as e:
        # fallback to simple call
        results = yolo(np.array(pil_img))

    # parse detections
    dets = []
    res0 = results[0]
    if hasattr(res0, "boxes") and res0.boxes is not None:
        boxes = res0.boxes.xyxy.cpu().numpy()
        scores = res0.boxes.conf.cpu().numpy()
        cls_inds = res0.boxes.cls.cpu().numpy().astype(int)
        names = yolo.model.names if hasattr(yolo, "model") and getattr(yolo, "model") else {}
        for box, sc, ci in zip(boxes, scores, cls_inds):
            x1,y1,x2,y2 = [float(x) for x in box]
            name = names.get(int(ci), str(int(ci)))
            dets.append({"xyxy":[x1,y1,x2,y2], "conf":float(sc), "cls":int(ci), "name":str(name)})

    # scene label from mobilenet
    scene_label = top_scene_label(pil_img)

    # Generate textual summary (rule-based). If you have a trained LSTM you could call it here.
    summary_text, objects_info = generate_textual_summary(dets, scene_label, (img_w,img_h))

    # Annotate image with boxes + labels
    cv_img = pil_to_cv2(pil_img)
    for d in dets:
        x1,y1,x2,y2 = map(int, d["xyxy"])
        name = d["name"]
        conf = d["conf"]
        # color by class (hash)
        color = tuple(int((hash(name)+i*37) % 256) for i in range(3))
        cv2.rectangle(cv_img, (x1,y1), (x2,y2), color, 2)
        text = f"{name} {conf:.2f}"
        cv2.putText(cv_img, text, (x1, max(15,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # convert annotated image to bytes
    _, buf = cv2.imencode(".jpg", cv_img)
    annotated_bytes = buf.tobytes()

    response = {
        "summary": summary_text,
        "objects": [
            {"name": name, "conf": conf, "direction": dirn, "approx_distance_m": dist}
            for (name, conf, dirn, dist) in objects_info
        ]
    }

    # Return a simple HTML page containing the annotated image and result text
    html = f"""
    <h2>Surroundings Summary</h2>
    <p><b>Summary:</b> {response['summary']}</p>
    <p><b>Objects (detected):</b></p>
    <ul>
    {''.join(f"<li>{o['name']} — conf {o['conf']} — {o['direction']} — {o['approx_distance_m']} m</li>" for o in response['objects'])}
    </ul>
    <p><a href="/">Analyze another image</a></p>
    <img src="/annotated.jpg" />
    """
    # store annotated bytes in memory for sending
    app.config['ANNOTATED_BYTES'] = annotated_bytes
    return html

@app.route("/annotated.jpg")
def annotated_jpg():
    b = app.config.get('ANNOTATED_BYTES', None)
    if not b:
        return "No image", 404
    return send_file(io.BytesIO(b), mimetype="image/jpeg")

# Run the app
if __name__ == "__main__":
    # port 5000 by default
    app.run(host="0.0.0.0", port=5000, debug=False)