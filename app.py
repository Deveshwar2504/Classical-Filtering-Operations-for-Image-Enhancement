import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Classical Filtering", layout="wide")

st.title("Image Enhancement Using Classical Filtering Techniques")


def show_image(image, caption, channels=None):
    kwargs = {"caption": caption, "width": "stretch"}
    if channels is not None:
        kwargs["channels"] = channels

    try:
        st.image(image, **kwargs)
    except TypeError:
        st.image(image, **kwargs)


uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image correctly
    image = Image.open(uploaded_file).convert("RGB")
    img = np.array(image)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Filtering
    mean = cv2.blur(gray, (5,5))
    gaussian = cv2.GaussianBlur(gray, (5,5), 0)
    median = cv2.medianBlur(gray, 5)
    bilateral = cv2.bilateralFilter(gray, 9, 75, 75)

    st.subheader("Filtering Results")

    col1, col2 = st.columns(2)
    with col1:
        show_image(img, "Original Image")
        show_image(gray, "Grayscale", channels="GRAY")
        show_image(mean, "Mean Filter", channels="GRAY")

    with col2:
        show_image(gaussian, "Gaussian Filter", channels="GRAY")
        show_image(median, "Median Filter", channels="GRAY")
        show_image(bilateral, "Bilateral Filter", channels="GRAY")

    st.write("Image Shape:", gray.shape)
    st.write("Data Type:", gray.dtype)
    st.write("Minimum Pixel:", gray.min())
    st.write("Maximum Pixel:", gray.max())
