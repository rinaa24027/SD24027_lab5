# ResNet18 Image Classifier (CPU only)

BSD3513 Introduction to Artificial Intelligence – Lab Report 5 (Computer Vision)
Student: Masturina Husna binti Abang Zainal Abidin (SD24027), Section 02G

A simple web app that classifies images with a **pre-trained ResNet18** (ImageNet-1K, 1000 classes).
It runs on **CPU only** using **PyTorch** and **Streamlit**.

**Live app:** https://YOUR-APP-NAME.streamlit.app

## Features
- Upload one or more JPG / PNG images
- Top-5 predicted classes with probabilities (softmax)
- Bar chart of the top-5 probabilities
- Confidence level for the top-1 prediction (High ≥ 70%, Medium 40–70%, Low < 40%)
- "Process path": tensor shape after every ResNet18 block (224×224×3 → 1000 scores)

## How it works
1. Image → RGB → resize 256 → centre crop 224 → scale 0–1 → normalise (ImageNet mean/std)
2. Tensor `[1, 3, 224, 224]` → ResNet18 (`model.eval()`, `torch.no_grad()`) → 1000 logits
3. `softmax` → probabilities → `topk(5)` → table + bar chart

## Screenshots
| Interface | Cat | German shepherd | Blurred house |
|---|---|---|---|
| ![](screenshots/app_interface.png) | ![](screenshots/result1_cat.png) | ![](screenshots/result2_german_shepherd.png) | ![](screenshots/result3_blurred_house.png) |

## Run locally
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
pip install -r requirements.txt
python -m streamlit run SD24027_Lab5.py
```
The first run downloads the ResNet18 weights (about 45 MB), so it needs internet.

## Files
- `SD24027_Lab5.py` – the Streamlit app
- `requirements.txt` – Python packages (CPU build of PyTorch)
- `screenshots/` – test results used in the report

## Tags
`computer-vision` `image-classification` `resnet18` `pytorch` `streamlit` `cpu` `imagenet`
