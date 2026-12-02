"""
BSD3513 Lab Report 5 - CPU-based image classifier
ResNet18 (pre-trained on ImageNet-1K) + PyTorch + Streamlit
Run locally:  python -m streamlit run SD24027_Lab5.py
"""

# ---------------------------------------------------------------
# STEP 2: Import the required libraries
# ---------------------------------------------------------------
import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import pandas as pd

# ---------------------------------------------------------------
# STEP 1: Create the Streamlit app (page title and layout)
# set_page_config must be the first Streamlit command
# ---------------------------------------------------------------
st.set_page_config(
    page_title="ResNet18 Image Classifier (CPU)",
    layout="wide",
)

# ---------------------------------------------------------------
# STEP 3: Run only on CPU
# ---------------------------------------------------------------
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------
# STEP 4 + STEP 5: Load pre-trained ResNet18, set eval mode,
# and get the recommended preprocessing for these weights
# @st.cache_resource loads the model only once (faster app)
# ---------------------------------------------------------------
@st.cache_resource(show_spinner="Loading ResNet18 model...")
def load_model():
    weights = models.ResNet18_Weights.IMAGENET1K_V1   # same as DEFAULT
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()                                       # evaluation mode
    preprocess = weights.transforms()                  # resize 256, crop 224, normalise
    categories = weights.meta["categories"]            # 1000 ImageNet class names
    return model, preprocess, categories


model, preprocess, categories = load_model()


# ---------------------------------------------------------------
# STEP 7 + STEP 8: Inference without gradients, then softmax
# Forward hooks record the output shape after every main block
# so we can show the "process path" through the network
# ---------------------------------------------------------------
def classify(image):
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)   # shape [1, 3, 224, 224]

    trace = [("input tensor", tuple(tensor.shape))]
    hooks = []
    for name, module in model.named_children():
        hooks.append(
            module.register_forward_hook(
                lambda m, i, o, n=name: trace.append((n, tuple(o.shape)))
            )
        )

    with torch.no_grad():                                # no gradient computation
        logits = model(tensor)                           # shape [1, 1000]

    for h in hooks:
        h.remove()

    probs = F.softmax(logits[0], dim=0)                  # probabilities, sum = 1
    top_p, top_i = torch.topk(probs, 5)                  # top-5 classes

    df = pd.DataFrame(
        {
            "Rank": range(1, 6),
            "Class": [categories[i] for i in top_i.tolist()],
            "Probability (%)": [round(p * 100, 2) for p in top_p.tolist()],
        }
    )
    return df, trace


def confidence_level(p):
    """Simple label for the top-1 probability (our own thresholds)."""
    if p >= 70:
        return "High"
    if p >= 40:
        return "Medium"
    return "Low"


# ---------------------------------------------------------------
# STEP 6: User interface - upload one or more images
# ---------------------------------------------------------------
st.title("Image Classification with ResNet18 (CPU only)")
st.write(
    "Upload JPG or PNG images. The model (ResNet18, pre-trained on ImageNet-1K) "
    "predicts the top-5 classes out of 1000 and shows their probabilities."
)

with st.sidebar:
    st.header("About this app")
    st.write("Model: ResNet18 (11.7 million parameters)")
    st.write("Device: CPU")
    st.write("Classes: 1000 (ImageNet-1K)")
    st.write("Preprocessing: resize 256, centre crop 224, normalise")
    st.caption("BSD3513 Lab Report 5")

files = st.file_uploader(
    "Choose image file(s)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if not files:
    st.info("Upload at least one image to start.")

for f in files:
    image = Image.open(f).convert("RGB")                 # make sure 3 channels (RGB)
    df, trace = classify(image)

    st.divider()
    st.subheader(f.name)
    left, right = st.columns([1, 2])

    with left:
        st.image(image, caption=f"{image.width} x {image.height} pixels")

    with right:
        top1 = df.iloc[0]
        st.metric("Top-1 prediction", top1["Class"])
        st.write(
            f'Probability: **{top1["Probability (%)"]}%**  |  '
            f'Confidence level: **{confidence_level(top1["Probability (%)"])}**'
        )
        st.dataframe(df, hide_index=True)

        # STEP 9: bar chart of the top-5 probabilities
        st.bar_chart(df.set_index("Class")["Probability (%)"])

        with st.expander("Process path (tensor shape after each block)"):
            st.dataframe(
                pd.DataFrame(trace, columns=["Block", "Output shape"]),
                hide_index=True,
            )