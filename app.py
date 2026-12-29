import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image
from transformers import CLIPVisionModelWithProjection

MODEL = json.loads((Path(__file__).parent / "model.json").read_text())
CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

st.set_page_config(page_title="Phishing.ML", layout="centered")


@st.cache_resource(show_spinner="Loading the model...")
def load_clip():
    torch.set_num_threads(2)
    return CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").eval()


def phishing_score(image):
    """Same steps as in the training notebook."""
    height = min(image.height, max(1, int(image.width * 0.75)))  # keep the top part of the page
    image = image.crop((0, 0, image.width, height)).resize((224, 224), Image.BICUBIC)
    pixels = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    pixels = (pixels - CLIP_MEAN) / CLIP_STD
    with torch.inference_mode():
        features = load_clip()(pixel_values=pixels[None]).image_embeds[0].numpy()
    z = (features - np.array(MODEL["mean"])) / np.array(MODEL["scale"])
    return float(1 / (1 + np.exp(-(z @ np.array(MODEL["coef"]) + MODEL["intercept"]))))


st.title("Phishing.ML")
st.subheader("Can AI spot a fake website just by looking at it?")
st.write(
    "I once nearly got phished by a fake Harvard Review website, so I built this. "
    "Upload a screenshot and the model will tell you if it looks like a phishing page."
)
st.warning(
    "This is a learning project, not a security tool. It misses some phishing pages and "
    "flags many genuine ones. Always check the address yourself."
)

uploaded = st.file_uploader("Upload a website screenshot", type=["png", "jpg", "jpeg"])
st.caption(
    "Use a screenshot of the page only, without the browser bar. "
    "Don't upload anything with passwords or personal information."
)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except Exception:
        st.error("This image could not be opened. Please try another one.")
        st.stop()
    st.image(image, caption="Your screenshot")
    if st.button("Check this website", type="primary"):
        with st.spinner("Looking at the design..."):
            score = phishing_score(image)
        if score >= MODEL["threshold"]:
            st.error("This looks like a phishing page to the model. It could still be a false alarm.")
        else:
            st.success("This looks more like a genuine page to the model. Still check the address.")
        st.metric("Phishing score", f"{score * 100:.0f} / 100")
        st.caption(
            f"Scores of {MODEL['threshold'] * 100:.0f} or higher are marked as phishing. "
            "The score is not an exact probability."
        )

st.divider()
st.write("### How well does it work?")
left, middle, right = st.columns(3)
left.metric("Phishing pages caught", "55 of 62")
middle.metric("Genuine pages flagged", "66 of 175")
right.metric("Balanced accuracy", "75%")
st.write(
    "Tested on 237 screenshots the model had never seen. Balanced accuracy is the average of the "
    "scores for the two classes, so 50% would mean random guessing. Plain accuracy is 69%, which is "
    "lower than the 74% you would get by always answering \"genuine\". But a model that always says "
    "\"genuine\" would never catch a phishing page, so accuracy alone is misleading here."
)

st.write("### What I learned")
st.write(
    "My first model caught only 36 of 110 phishing pages. When I looked into the data, I found that "
    "303 of the 1,697 screenshots were in groups of near-identical images that had both labels. "
    "Many were blank pages or \"404 Not Found\" errors. The design alone is also not enough, "
    "because good phishing pages copy the real ones."
)
st.write(
    "**Method:** CLIP image features with logistic regression. "
    "**Data:** [phishing sites screenshot dataset]"
    "(https://www.kaggle.com/datasets/zackyzac/phishing-sites-screenshot) on Kaggle. "
    "**Code:** [GitHub](https://github.com/zehraadizlek/phishingwebsitedetectorML)"
)
st.caption("Built by Zehra (@zehradecodes)")
