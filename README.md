# Smart Waste Management — Image Classifier

This project trains a classifier to identify waste categories and whether the item is biodegradable.

Quick start

1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

2. Train (reads images from `dataset/unified_dataset`):

```bash
python model.py --epochs 6 --batch-size 16 --output-dir models
```

3. After training, model and metadata are saved to the `models` folder. Use the `predict_image` function in `model.py` to run inference on a single image, or load the saved `waste_classifier.pth`.

Customization

- To override biodegradability mapping, provide a JSON file with a dict mapping class names to booleans and pass `--bio-map-json your_map.json`.
- To fine-tune all layers, omit `--feature-extract` (script defaults to feature-extract mode).

Notes

- Edit the `DEFAULT_BIO_MAP` in `model.py` if you want different default biodegradable labels for classes like `textiles`.
- Ensure each class in `dataset/unified_dataset` has images arranged in subfolders (ImageFolder format).
