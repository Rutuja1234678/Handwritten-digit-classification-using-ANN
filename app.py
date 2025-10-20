import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from streamlit_drawable_canvas import st_canvas

# Load your pre-trained model
@st.cache_resource
def load_digit_model():
    return load_model("digit_model.keras")  # Make sure this file exists

model = load_digit_model()

st.title("Digit Classifier")
st.write("Draw a digit (0-9) below:")

# Create a canvas component
canvas_result = st_canvas(
    fill_color="#000000",  # Black
    stroke_width=10,
    stroke_color="#FFFFFF",  # White ink
    background_color="#000000",  # Black canvas
    height=280,
    width=280,
    drawing_mode="freedraw",
    key="canvas",
)

if canvas_result.image_data is not None:
    # Resize and preprocess the image
    img = canvas_result.image_data
    img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGBA2GRAY)
    img = cv2.resize(img, (28, 28))  # MNIST size
    img = img / 255.0  # Normalize
    img = 1 - img  # Invert color: black background, white digit
    img = img.reshape(1, 28, 28, 1)

    if st.button("Predict"):
         if canvas_result.image_data is not None:
            img = canvas_result.image_data
            if np.all(img == 0):
                st.warning("Please draw a digit before predicting.")
            else:
                img = cv2.cvtColor(img.astype("uint8"), cv2.COLOR_RGBA2GRAY)
                img = cv2.resize(img, (28, 28))
                img = img / 255.0
                img = img.reshape(1, 28 * 28)  # ⚠️ Use this for (None, 784)

                prediction = model.predict(img)
                predicted_class = np.argmax(prediction)
                st.success(f"🎯 Predicted Digit: **{predicted_class}**")