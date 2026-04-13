import streamlit as st
import torch
import clip
from PIL import Image
import os
import pickle
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load the AI Model
@st.cache_resource
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    return model, preprocess, device

model, preprocess, device = load_model()

def extract_features(img_input):
    image = preprocess(img_input).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encode_image(image)
    return features.cpu().numpy().flatten()

# 2. UI Styling
st.set_page_config(page_title="AI Outfit Matcher", layout="wide")
st.title("👗 AI Fashion Assistant")

# Folders
IMAGE_DIR = "data/images"
DB_PATH = "data/features.pkl"

# Create folders if they don't exist
if not os.path.exists(IMAGE_DIR):
    os.makedirs(IMAGE_DIR)

# 3. Sidebar
with st.sidebar:
    st.header("Wardrobe Management")
    st.write("First, put images in `data/images` folder.")
    if st.button("🔄 Sync Wardrobe"):
        with st.spinner("Analyzing style..."):
            feature_list = []
            image_paths = []
            files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))]
            
            if not files:
                st.error("No images found in data/images!")
            else:
                for filename in files:
                    path = os.path.join(IMAGE_DIR, filename)
                    feat = extract_features(Image.open(path))
                    feature_list.append(feat)
                    image_paths.append(path)
                
                with open(DB_PATH, 'wb') as f:
                    pickle.dump({'features': feature_list, 'paths': image_paths}, f)
                st.success(f"Synced {len(files)} items!")

# 4. Main App
uploaded_file = st.file_uploader("Upload an item you want to match...", type=["jpg", "png", "jpeg"])

if uploaded_file:
    query_img = Image.open(uploaded_file)
    st.image(query_img, caption="Your Uploaded Item", width=300)
    
    if os.path.exists(DB_PATH):
        if st.button("✨ Find Best Matches"):
            query_feat = extract_features(query_img)
            with open(DB_PATH, 'rb') as f:
                db = pickle.load(f)
            
            # Compare uploaded image with wardrobe
            sims = cosine_similarity([query_feat], db['features'])[0]
            top_indices = sims.argsort()[-3:][::-1]
            
            st.subheader("We recommend these from your wardrobe:")
            cols = st.columns(3)
            for i, idx in enumerate(top_indices):
                with cols[i]:
                    st.image(db['paths'][idx], use_container_width=True)
                    st.write(f"Match: {sims[idx]:.1%}")
    else:
        st.warning("👈 Please click 'Sync Wardrobe' in the sidebar first!")