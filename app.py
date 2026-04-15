from flask import Flask, render_template, request
import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from flask import send_from_directory
import numpy as np
import tensorflow as tf

app = Flask(__name__)

model = load_model("forgery_model.keras")
IMG_SIZE = 128

def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.outputs[0]]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        tape.watch(conv_outputs)
        loss = predictions[0]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        print("Gradients is None")
        return np.zeros((IMG_SIZE,IMG_SIZE))
    
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(heatmap, img_path):
    img = cv2.imread(img_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.convertScaleAbs(heatmap, alpha=2)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed = cv2.addWeighted(img, 0.3, heatmap, 0.7, 0)
    return superimposed

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory('uploads', filename)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    image_path = None
    confidence = None
    heatmap_path = None
    if request.method == "POST":
        file = request.files["image"]

        if file:
            filename = file.filename
            path = os.path.join("uploads", filename)
            file.save(path)

            img = preprocess_image(path)
            pred = model.predict(img)[0][0]

            confidence = pred if pred > 0.5 else (1 - pred)
            confidence = round(confidence * 100, 2)

            if pred > 0.5:
                result = "Forged ❌"

                heatmap = make_gradcam_heatmap(img, model, "conv2d")
                overlay = overlay_heatmap(heatmap, path)

                heatmap_path = f"heatmap_{filename}"
                cv2.imwrite(os.path.join("uploads", heatmap_path), overlay)
                cv2.imwrite(os.path.join("uploads", heatmap_path), overlay)
            
            else:
                result = "Genuine ✅"

            image_path = filename

    return render_template("index.html", result=result, image_path=image_path, confidence=confidence, heatmap_path=heatmap_path)

if __name__ == "__main__":
    app.run(debug=True)