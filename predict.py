import argparse
import json
from pathlib import Path

import torch
from torchvision import transforms, models
from PIL import Image
from torch import nn


def build_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_saved_model(model_path, device):
    ckpt = torch.load(model_path, map_location=device)
    class_names = ckpt.get('class_names')
    state = ckpt.get('model_state_dict')
    if class_names is None or state is None:
        raise RuntimeError('Model file does not contain expected keys (class_names, model_state_dict)')
    num_classes = len(class_names)
    model = models.resnet18(pretrained=False)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, class_names


def load_bio_map(bio_map_path):
    if bio_map_path and Path(bio_map_path).exists():
        with open(bio_map_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    # fallback to the map saved alongside model
    alt = Path(model_path := 'models/biodegradability_map.json')
    if alt.exists():
        with open(alt, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def predict(image_path, model, class_names, bio_map, transform=None, device='cpu'):
    if transform is None:
        transform = build_transforms()
    img = Image.open(image_path).convert('RGB')
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        _, pred = torch.max(out, 1)
    pred_label = class_names[pred.item()]
    biodegradable = bool(bio_map.get(pred_label, False))
    return pred_label, biodegradable


def main():
    parser = argparse.ArgumentParser(description='Predict waste class and biodegradability')
    parser.add_argument('--model-path', type=str, default='models/waste_classifier.pth')
    parser.add_argument('--bio-map', type=str, default=None, help='Optional biodegradability JSON')
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    device = args.device
    model, class_names = load_saved_model(args.model_path, device)
    bio_map = load_bio_map(args.bio_map)

    label, biodegradable = predict(args.image, model, class_names, bio_map, device=device)
    print(f"Predicted: {label}")
    print(f"Biodegradable: {biodegradable}")


if __name__ == '__main__':
    main()