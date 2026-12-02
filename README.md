# BSD3513 Lab 5 — Image Classification with ResNet18 (CPU)

A simple web app that classifies images using a **pre-trained ResNet18** model (ImageNet-1K, 1,000 classes) built with **PyTorch** and **Streamlit**, configured to run on **CPU only**[cite: 79].

- **Live App:** https://sd24027lab5-69kourhokdihvkgfqk5qzj.streamlit.app/
- **GitHub Repository:** https://github.com/rinaa24027/SD24027_lab5

## Features
- Upload one or more JPG / JPEG / PNG images
- Top-5 predicted classes with softmax probabilities[cite: 79]
- Interactive bar chart of the top-5 prediction probabilities[cite: 79]
- Confidence level indicator for the top-1 prediction (`High` ≥ 70%, `Medium` 40–69.99%, `Low` < 40%)
- **Process path** view showing tensor shapes after each ResNet18 block (`[1, 3, 224, 224]` → `[1, 1000]`)[cite: 79]

## How It Works
1. Input image is converted to RGB and preprocessed (`ResNet18_Weights.IMAGENET1K_V1.transforms()`: resize 256, centre crop 224, scale to `[0, 1]`, and normalize) into tensor shape `[1, 3, 224, 224]`.
2. Model inference runs on `cpu` with `model.eval()` and `torch.no_grad()` to produce 1,000 class logits[cite: 79].
3. Softmax converts logits into probabilities, `torch.topk(..., 5)` extracts the top-5 classes, and Streamlit renders the table, bar chart, and block shape trace[cite: 79].

## Sample Test Summary
Full screenshots, process-path tables, and discussions are included in the lab report PDF (`SD24027_Lab5.pdf`)[cite: 79].

| Test Image | Top-1 Prediction | Probability | Confidence Level |
| :--- | :--- | :---: | :---: |
| Orange cat | `tiger cat` | 49.77% | Medium |
| German shepherd | `German shepherd` | 99.98% | High |
| Blurred house | `birdhouse` | 15.10% | Low |

## Run Locally
```bash
git clone [https://github.com/rinaa24027/SD24027_lab5.git](https://github.com/rinaa24027/SD24027_lab5.git)
cd SD24027_lab5
pip install -r requirements.txt
python -m streamlit run SD24027_Lab5.py
