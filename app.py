import os
import cv2
import torch
import pandas as pd
import numpy as np
import torch.nn as nn
from flask import Flask, redirect, render_template, request, jsonify, Response
from PIL import Image
from torchvision import transforms, models
import io

# ---------------------------
# Load disease/supplement info
# ---------------------------
disease_info = pd.read_csv('disease_info.csv', encoding='cp1252')
supplement_info = pd.read_csv('supplement_info.csv', encoding='cp1252')

# ---------------------------
# Define temporary model
# ---------------------------
class TempModel(nn.Module):
    def __init__(self):
        super(TempModel, self).__init__()
        self.conv1 = nn.Conv2d(3, 5, (3, 3))

    def forward(self, inp):
        return self.conv1(inp)

# ---------------------------
# Load ResNet50 model
# ---------------------------
model = models.resnet50(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(disease_info))
model.load_state_dict(torch.load("trained_model.pth", map_location=torch.device("cpu")))
model.eval()

# ---------------------------
# Transforms
# ---------------------------
upload_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

live_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ---------------------------
# Prediction (for uploads)
# ---------------------------
def predict(file_path):
    try:
        img = Image.open(file_path).convert("RGB")
        img = upload_transform(img)
        with torch.no_grad():
            output = model(img.unsqueeze(0))
            predicted_class = torch.argmax(output)
        return predicted_class.item()
    except Exception as e:
        return str(e)

# ---------------------------
# Flask app initialization
# ---------------------------
app = Flask(__name__)

@app.route('/')
def home_page():
    return render_template('home.html')

@app.route('/contact')
def contact():
    return render_template('contact-us.html')

@app.route('/index')
def ai_engine_page():
    return render_template('index.html')

@app.route('/mobile-device')
def mobile_device_detected_page():
    return render_template('mobile-device.html')

# ---------------------------
# Upload Feature (existing)
# ---------------------------
@app.route('/submit', methods=['GET', 'POST'])
def submit():
    if request.method == 'POST':
        image = request.files['image']
        filename = image.filename
        file_path = os.path.join('static/uploads', filename)
        image.save(file_path)

        pred = predict(file_path)
        title = disease_info['disease_name'][pred]
        description = disease_info['description'][pred]
        prevent = disease_info['Possible Steps'][pred]
        image_url = disease_info['image_url'][pred]
        supplement_name = supplement_info['supplement name'][pred]
        supplement_image_url = supplement_info['supplement image'][pred]
        supplement_buy_link = supplement_info['buy link'][pred]

        return render_template(
            'submit.html',
            title=title,
            desc=description,
            prevent=prevent,
            image_url=image_url,
            pred=pred,
            sname=supplement_name,
            simage=supplement_image_url,
            buy_link=supplement_buy_link
        )

# ---------------------------
# Market Page
# ---------------------------
@app.route('/market', methods=['GET', 'POST'])
def market():
    return render_template(
        'market.html',
        supplement_image=list(supplement_info['supplement image']),
        supplement_name=list(supplement_info['supplement name']),
        disease=list(disease_info['disease_name']),
        buy=list(supplement_info['buy link'])
    )

# ---------------------------
# Live Camera Feature
# ---------------------------
camera = cv2.VideoCapture(0)  # default webcam

def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            # Convert BGR to RGB
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img_tensor = live_transform(img).unsqueeze(0)

            # Prediction
            with torch.no_grad():
                outputs = model(img_tensor)
                _, predicted = torch.max(outputs, 1)
                label = disease_info['disease_name'][predicted.item()]

            # Display prediction text on frame
            cv2.putText(frame, f'Prediction: {label}', (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Encode frame
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/live')
def live_page():
    return render_template('live.html')  # optional extra page

# ---------------------------
# Prediction API for frontend (AJAX)
# ---------------------------
@app.route("/predict_frame", methods=["POST"])
def predict_frame():

    # Safe converter for Pandas fields
    def safe(x):
        return "" if pd.isna(x) else str(x)

    try:
        if "frame" not in request.files:
            return jsonify({"success": False, "error": "No frame uploaded"})

        file = request.files["frame"]
        img = Image.open(io.BytesIO(file.read())).convert("RGB")
        img = upload_transform(img).unsqueeze(0)

        with torch.no_grad():
            output = model(img)
            pred_idx = torch.argmax(output).item()

        disease = safe(disease_info['disease_name'][pred_idx])
        desc = safe(disease_info['description'][pred_idx])
        prevent = safe(disease_info['Possible Steps'][pred_idx])
        supplement = safe(supplement_info['supplement name'][pred_idx])

        return jsonify({
            "success": True,
            "disease": disease,
            "description": desc,
            "prevent": prevent,
            "supplement": supplement
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

# ---------------------------
# Run app
# ---------------------------
if __name__ == '__main__':
    app.run(debug=True)
