from flask import Flask, render_template, request
import torch
import json
from torchvision import transforms, models
from torch import nn
from PIL import Image

app = Flask(__name__)

# -------------------------
# Device
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------
# Load class names & bio map
# -------------------------
with open("models/class_names.json", "r") as f:
    class_names = json.load(f)

with open("models/biodegradability_map.json", "r") as f:
    bio_map = json.load(f)

# -------------------------
# Load trained model
# -------------------------
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

checkpoint = torch.load("models/waste_classifier.pth", map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

# -------------------------
# Image transforms
# -------------------------
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    biodegradable = None
    image_url = None

    if request.method == "POST":
        file = request.files.get("image")

        if file:
            image = Image.open(file).convert("RGB")
            x = transform(image).unsqueeze(0).to(device)

            with torch.no_grad():
                outputs = model(x)
                _, pred = torch.max(outputs, 1)

            label = class_names[pred.item()]
            prediction = label.replace("_", " ").title()
            biodegradable = "Yes" if bio_map.get(label, False) else "No"

    return render_template(
        "index.html",
        prediction=prediction,
        biodegradable=biodegradable
    )


if __name__ == "__main__":
    app.run(debug=True)