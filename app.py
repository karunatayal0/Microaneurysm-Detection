
import os
import cv2
import joblib
import numpy as np

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained models
svm_model = joblib.load(
    os.path.join(BASE_DIR, "svm_model.pkl")
)

dt_model = joblib.load(
    os.path.join(BASE_DIR, "decision_tree_model.pkl")
)


def predict_image(image_path, model, model_name):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image.")

    green = image[:, :, 1]

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(green)

    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (3, 3)
    )

    cleaned = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel
    )

    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(cleaned, 8)
    )

    features = []
    candidate_ids = []

    for i in range(1, count):

        area = stats[i, cv2.CC_STAT_AREA]

        if 3 <= area <= 100:

            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]

            if height == 0:
                continue

            features.append([
                area,
                width,
                height,
                width / height,
                np.sqrt(4 * area / np.pi)
            ])

            candidate_ids.append(i)

    output = image.copy()
    predictions = []

    if features:

        predictions = model.predict(
            np.array(features, dtype=np.float32)
        )

        color = (
            (0, 0, 255)
            if model_name == "SVM"
            else (255, 0, 0)
        )

        for component_id, prediction in zip(
            candidate_ids, predictions
        ):

            if prediction == 1:
                output[labels == component_id] = color

    result = cv2.addWeighted(
        image, 0.65, output, 0.35, 0
    )

    filename = model_name.lower().replace(
        " ", "_"
    ) + "_result.png"

    result_path = os.path.join(
        RESULT_FOLDER, filename
    )

    cv2.imwrite(result_path, result)

    predicted_count = (
        int(np.sum(predictions == 1))
        if len(predictions) > 0 else 0
    )

    return filename, predicted_count


@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        file = request.files.get("retinal_image")
        model_name = request.form.get("model")

        if not file or file.filename == "":
            error = "Please select an image."

        elif model_name not in ["SVM", "Decision Tree"]:
            error = "Please select a valid model."

        else:

            filename = secure_filename(file.filename)

            if not filename:
                error = "Invalid filename."

            else:

                image_path = os.path.join(
                    UPLOAD_FOLDER, filename
                )

                file.save(image_path)

                try:

                    model = (
                        svm_model
                        if model_name == "SVM"
                        else dt_model
                    )

                    result_image, count = predict_image(
                        image_path, model, model_name
                    )

                    result = {
                        "original": "uploads/" + filename,
                        "prediction": "results/" + result_image,
                        "model": model_name,
                        "count": count
                    }

                except Exception as e:
                    error = "Prediction failed: " + str(e)

    return render_template(
        "index.html",
        result=result,
        error=error
    )


if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )
