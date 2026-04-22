import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
from groq import Groq
# Load env
from dotenv import load_dotenv
import os
st.set_page_config(page_title="AI Cooking Assistant", layout="wide")

st.markdown("""
<style>

/* Full background */
.stApp {
    background-image: url("https://images.unsplash.com/photo-1506368249639-73a05d6f6488");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Strong overlay (this fixes blending issue) */
.stApp::before {
    content: "";
    position: fixed;
    inset: 0;
    background: rgba(0, 0, 0, 0.75);
    z-index: -1;
}

/* MAIN CARD CONTAINER (THIS IS THE FIX) */
.block-container {
    max-width: 850px;
    margin: auto;
    background: rgba(15, 23, 42, 0.9);
    padding: 2rem 2.5rem;
    border-radius: 20px;
    backdrop-filter: blur(10px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.6);
}

/* Title styling */
h1 {
    font-size: 2.5rem;
    font-weight: 700;
    text-align: center;
}

/* Subtext */
p {
    text-align: center;
    opacity: 0.8;
}

/* Upload box */
section[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.05);
    padding: 1rem;
    border-radius: 12px;
}

/* Button */
.stButton>button {
    background-color: #22c55e;
    border-radius: 10px;
    color: white;
}

/* Info box */
.stAlert {
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

load_dotenv()
# Load model
model = load_model("ingredient_model.h5")


# Secure API
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
# Class names
class_names = [
    "apple","banana","beetroot","bell pepper","cabbage","capsicum",
    "carrot","cauliflower","mango","milk","onion","orange","potato","tomato"
]

# Predict function (TOP 3)
def predict_image(img):
    img = img.convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0]
    top_indices = prediction.argsort()[-3:][::-1]

    return [(class_names[i], float(prediction[i])) for i in top_indices]

# AI recipe
def generate_recipe(ingredients):
    prompt = f"""
You are an intelligent cooking assistant.

Given these ingredients: {ingredients}

Decide the best type of recipe based on ingredients:

- If fruits → suggest smoothie, juice, dessert, or shake
- If vegetables → suggest curry, sabzi, stir-fry, or cooked dish,mostly indian -cuisine oriented
- If mixed → choose the most logical dish
dishes can be like gajar ka halwa , potato sabzi , mango milkshake, fruit smoothie, these are just examples i am giving you but take this as refernce when you are giving the reciepe 

Rules:
- Use given ingredients as MAIN ingredients
- You can add basic kitchen items (salt, oil, spices, sugar, milk)
- DO NOT force Indian cooking unless it makes sense
- Keep the recipe realistic and common

Generate:

Recipe Name:
Short Description:
Cooking Time:
Step-by-step Instructions (5–7 steps)
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # ✅ UPDATED MODEL
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content


# ---------------- UI ---------------- #

st.markdown("<h1>🍳 AI Recipe Generator</h1>", unsafe_allow_html=True)
st.markdown("<p>Turn your ingredients into delicious meals instantly</p>", unsafe_allow_html=True)


detected = []

uploaded_files = st.file_uploader(
    "Upload ingredient images",
    type=["jpg", "png"],
    accept_multiple_files=True
)

if uploaded_files:


    st.subheader("📸 Uploaded Images")

    for file in uploaded_files:
        img = Image.open(file)
        st.image(img, width=150)

        results = predict_image(img)

        best_label, best_conf = results[0]

        st.markdown(f"🔍 **Detected:** {best_label} ({best_conf:.2f})")
        best_label, best_conf = results[0]

        detected.append(best_label)

    # Remove duplicates
    detected = list(set(detected))

    st.subheader("🧾 Detected Ingredients")
    for item in detected:
        st.markdown(f"🔹 {item}")

    if detected:
        with st.spinner("Cooking your recipe... 🍲"):
            recipe_text = generate_recipe(", ".join(detected))

        st.subheader("🍽️ AI Generated Recipe")
        st.success("Recipe generated successfully 🍽️")
        st.markdown(recipe_text)

else:
    st.info("Upload images to get started")
