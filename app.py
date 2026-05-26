
import streamlit as st
import numpy as np
import cv2
from sklearn.cluster import KMeans
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Dominant Colour Picker",
    page_icon="🍊",
    layout="wide"
)

st.markdown("""
<style>
.main {
  background-color: #0f172a;
}

h1, h3 {
  color: white;
  text-align: center;
}

.color-box {
  height: 120px;
  border-radius: 15px;
  border: 2px solid white;
}

.hex-text, .rgb-text {
  text-align: center;
  color: white;
}
</style>
""", unsafe_allow_html=True)

st.title("🍊 Dominant Colour Picker")
st.write("Upload image untuk mendapatkan 5 warna dominan.")

def rgb_to_hex(rgb):
  return '#%02x%02x%02x' % tuple(rgb)

def extract_colors(image, num_colors=5):

  image = np.array(image)
  image = cv2.resize(image, (300, 300))

  pixels = image.reshape((-1, 3))

  kmeans = KMeans(
      n_clusters=num_colors,
      random_state=42,
      n_init=10
  )

  kmeans.fit(pixels)

  colors = np.array(kmeans.cluster_centers_, dtype='uint8')

  labels = kmeans.labels_
  counts = np.bincount(labels)

  sorted_idx = np.argsort(counts)[::-1]

  dominant_colors = colors[sorted_idx]

  return dominant_colors

uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

  image = Image.open(uploaded_file).convert("RGB")

  st.image(image, caption="Uploaded Image", use_container_width=True)

  dominant_colors = extract_colors(image)

  st.subheader("5 Most Dominant Colors")

  cols = st.columns(5)

  for i, color in enumerate(dominant_colors):

    hex_color = rgb_to_hex(color)

    with cols[i]:
      st.markdown(
          f'''
          <div class="color-box"
          style="background-color: {hex_color};">
          </div>

          <p class="hex-text">{hex_color}</p>
          <p class="rgb-text">
          RGB({color[0]}, {color[1]}, {color[2]})
          </p>
          ''',
          unsafe_allow_html=True
      )

  st.subheader("Palette Visualization")

  palette = np.zeros((100, 500, 3), dtype='uint8')

  step = 500 // len(dominant_colors)

  for i, color in enumerate(dominant_colors):
    palette[:, i*step:(i+1)*step, :] = color

  fig, ax = plt.subplots(figsize=(10, 2))

  ax.imshow(palette)
  ax.axis("off")

  st.pyplot(fig)
