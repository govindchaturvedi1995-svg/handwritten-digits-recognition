from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import mnist

st.set_page_config(
    page_title="PRCP-1002 | Handwritten Digits Recognition",
    page_icon="✍️",
    layout="wide",
)


def resolve_model_path() -> Path | None:
  """Try relative path fallbacks to locate model.pkl cleanly."""
  here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
  candidates = [
      here / "model.pkl",
      Path.cwd() / "model.pkl",
      Path.cwd().parent / "model.pkl",
      here.parent / "model.pkl",
  ]
  for path in candidates:
    if path.exists() and path.is_file():
      return path
  return None


@st.cache_resource
def load_digit_model():
  model_path = resolve_model_path()
  if model_path is None:
    return None, None
  bundle = joblib.load(model_path)
  model = tf.keras.Sequential.from_config(bundle["model_config"])
  model.set_weights(bundle["model_weights"])
  return model, bundle


@st.cache_data
def load_sample_test_data():
  try:
    (_, _), (x_test, y_test) = mnist.load_data()
    return x_test, y_test
  except Exception:
    return None, None


def prepare_28x28_image(
    img_gray_uint8: np.ndarray,
    auto_invert: bool = True,
    center_digit: bool = True,
) -> np.ndarray:
  """Convert a 2D grayscale uint8 array into a normalized (1, 28, 28, 1) tensor."""
  arr = img_gray_uint8.astype(np.float32)

  # Auto-invert if background is bright (e.g., white paper with dark ink)
  if auto_invert and np.median(arr) > 127.5:
    arr = 255.0 - arr

  # Threshold faint noise
  arr[arr < 20.0] = 0.0

  if center_digit and (arr > 0).any():
    ys, xs = np.where(arr > 0)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    cropped = arr[y0:y1, x0:x1]

    # Fit largest side into 20x20 box so MNIST-style padding surrounds the digit
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    new_h = max(1, int(round(h * scale)))
    new_w = max(1, int(round(w * scale)))
    resized_crop = np.array(
        Image.fromarray(np.clip(cropped, 0, 255).astype(np.uint8)).resize(
            (new_w, new_h), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )

    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - new_h) // 2
    left = (28 - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized_crop
    arr = canvas
  else:
    arr = np.array(
        Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(
            (28, 28), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )

  norm = np.clip(arr / 255.0, 0.0, 1.0)
  return norm.reshape(1, 28, 28, 1)


def predict_digit(model, class_names, tensor_28x28x1: np.ndarray):
  probs = model.predict(tensor_28x28x1, verbose=0)[0]
  pred_idx = int(np.argmax(probs))
  pred_label = class_names[pred_idx] if class_names else str(pred_idx)
  confidence = float(probs[pred_idx]) * 100.0
  return pred_label, confidence, probs


def main():
  st.title("✍️ Handwritten Digits Recognition (PRCP-1002)")
  st.caption(
      "Interactive digit classifier powered by our trained 2D CNN model on MNIST"
  )

  model, bundle = load_digit_model()
  if model is None or bundle is None:
    st.error(
        "Could not find `model.pkl`. Please run Step 7 in "
        "`notebooks/handwritten_digits_recognition.ipynb` first to generate "
        "`model.pkl` in the project root."
    )
    st.stop()

  class_names = bundle.get("class_names", [str(i) for i in range(10)])
  metadata = bundle.get("metadata", {})

  with st.sidebar:
    st.header("Input & Preprocessing")
    input_mode = st.radio(
        "Choose input source:",
        ["Sample MNIST Test Digit", "Upload Image File", "Interactive Grid"],
    )
    auto_invert = st.checkbox(
        "Auto-invert light background",
        value=True,
        help="Useful if uploading dark digits on a white page.",
    )
    center_digit = st.checkbox(
        "Crop & center digit onto 28x28",
        value=True,
        help="Centers active strokes like MNIST preprocessing.",
    )
    st.divider()
    st.subheader("Model Metadata")
    st.write(f"**Project:** {metadata.get('project_name', 'Handwritten Digits Recognition')}")
    st.write(f"**Dataset:** {metadata.get('dataset', 'MNIST')}")
    st.write(f"**Features:** {len(bundle.get('feature_columns', []))}")

  input_tensor = None
  preview_img = None
  ground_truth = None

  if input_mode == "Sample MNIST Test Digit":
    x_test, y_test = load_sample_test_data()
    if x_test is None:
      st.warning("Could not fetch MNIST sample test images offline.")
    else:
      col_a, col_b = st.columns(2)
      selected_digit = col_a.selectbox("Filter by true digit:", list(range(10)), index=7)
      matching_indices = np.where(y_test == selected_digit)[0]
      sample_pos = col_b.slider(
          "Sample index within digit:",
          min_value=0,
          max_value=len(matching_indices) - 1,
          value=0,
      )
      actual_idx = int(matching_indices[sample_pos])
      raw_img = x_test[actual_idx]
      ground_truth = int(y_test[actual_idx])
      preview_img = raw_img
      input_tensor = prepare_28x28_image(
          raw_img, auto_invert=auto_invert, center_digit=center_digit
      )

  elif input_mode == "Upload Image File":
    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image (PNG, JPG, JPEG)",
        type=["png", "jpg", "jpeg"],
    )
    if uploaded_file is not None:
      pil_img = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("L")
      raw_img = np.array(pil_img, dtype=np.uint8)
      preview_img = raw_img
      input_tensor = prepare_28x28_image(
          raw_img, auto_invert=auto_invert, center_digit=center_digit
      )

  else:  # Interactive Grid (14x14 editable matrix upscaled cleanly)
    st.write(
        "Edit cells below (`0` = background, `255` = bright stroke) or pick a "
        "quick starter pattern to test live predictions:"
    )
    preset = st.selectbox(
        "Starter pattern:",
        ["Blank", "Vertical Stroke (1)", "Box / Loop (0)", "Cross / Plus"],
    )
    grid = np.zeros((14, 14), dtype=np.int32)
    if preset == "Vertical Stroke (1)":
      grid[2:12, 6:8] = 255
    elif preset == "Box / Loop (0)":
      grid[3:11, 4:10] = 255
      grid[5:9, 6:8] = 0
    elif preset == "Cross / Plus":
      grid[6:8, 3:11] = 255
      grid[3:11, 6:8] = 255

    edited_df = st.data_editor(
        pd.DataFrame(grid),
        num_rows="fixed",
        width="stretch",
        key="digit_grid_editor",
    )
    edited_arr = np.clip(edited_df.to_numpy(dtype=np.float32), 0, 255).astype(
        np.uint8
    )
    upscaled = np.array(
        Image.fromarray(edited_arr).resize((28, 28), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )
    preview_img = upscaled
    input_tensor = prepare_28x28_image(
        upscaled, auto_invert=False, center_digit=center_digit
    )

  left_col, right_col = st.columns([1, 1.4])

  with left_col:
    st.subheader("Processed Input")
    if input_tensor is not None:
      processed_28 = (input_tensor[0, :, :, 0] * 255.0).astype(np.uint8)
      st.image(
          Image.fromarray(processed_28).resize((224, 224), Image.Resampling.NEAREST),
          caption="Model Input (28x28 normalized, scaled for display)",
          width=224,
      )
      if preview_img is not None:
        st.caption(f"Source resolution: {preview_img.shape[1]}x{preview_img.shape[0]}")
    else:
      st.info("Select a sample digit, upload an image, or edit the grid to predict.")

  with right_col:
    st.subheader("Prediction & Class Probabilities")
    if input_tensor is not None:
      pred_label, confidence, probs = predict_digit(model, class_names, input_tensor)
      m1, m2, m3 = st.columns(3)
      m1.metric("Predicted Digit", pred_label)
      m2.metric("Confidence", f"{confidence:.2f}%")
      m3.metric(
          "Ground Truth",
          str(ground_truth) if ground_truth is not None else "N/A",
      )

      prob_df = pd.DataFrame({
          "Digit": class_names,
          "Probability": np.round(probs * 100.0, 2),
      }).set_index("Digit")
      st.bar_chart(prob_df, height=260)


if __name__ == "__main__":
  main()