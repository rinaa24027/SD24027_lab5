# ResNet18 Image Classifier (CPU only)

BSD3513 Introduction to Artificial Intelligence – Lab Report 5 (Computer Vision)
Student ID: SD24027

A simple web app that classifies images with a **pre-trained ResNet18** (ImageNet-1K, 1000 classes).
It runs on **CPU only** using **PyTorch** and **Streamlit**.

**Live app:** https://sd24027lab5-69kourhokdihvkgfqk5qzj.streamlit.app/
**GitHub:** https://github.com/rinaa24027/SD24027_lab5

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
**App interface**

![App interface](screenshots/app_interface.png)

**Test results**

| Image | Top-1 prediction | Probability | Confidence level |
|---|---|---|---|
| Orange cat | tiger cat | 49.77% | Medium |
| German shepherd | German shepherd | 99.98% | High |
| Blurred house | birdhouse | 15.10% | Low |

![Cat result](screenshots/result1_cat.png)
![German shepherd result](screenshots/result2_german_shepherd.png)
![Blurred house result](screenshots/result3_blurred_house.png)

## Run locally
```bash
git clone https://github.com/rinaa24027/SD24027_lab5.git
cd SD24027_lab5
pip install -r requirements.txt
python -m streamlit run SD24027_Lab5.py
```
The first run downloads the ResNet18 weights (about 45 MB), so it needs internet.

## Files
- `SD24027_Lab5.py` – the Streamlit app
- `requirements.txt` – Python packages (CPU build of PyTorch)
- `screenshots/` – app interface and test results

## Model information
- Model: ResNet18, about 11.7 million parameters
- Weights: `ResNet18_Weights.IMAGENET1K_V1` (torchvision)
- Device: CPU

## Tags
`computer-vision` `image-classification` `resnet18` `pytorch` `streamlit` `cpu` `imagenet`
