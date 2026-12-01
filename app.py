
import os
import uuid
import cv2
import joblib
import numpy as np

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

# Flask application
app = Flask(__name__)

# Project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Folder locations
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# Load trained models
svm_model = joblib.load(
    os.path.join(BASE_DIR, "svm_model.pkl")
)

dt_model = joblib.load(
    os.path.join(BASE_DIR, "decision_tree_model.pkl")
)


# Check image extension
def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# Image preprocessing and prediction
def predict_image(image_path, model, model_name):

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    # Extract green channel
    green = image[:, :, 1]

    # CLAHE enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(green)

    # Adaptive thresholding
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        5
    )

    # Morphological operation
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    cleaned = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    # Connected component detection
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            cleaned,
            connectivity=8
        )
    )

    features = []
    candidate_ids = []

    # Extract five candidate features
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

    # Prepare output image
    output = image.copy()

    predicted_count = 0

    if features:

        feature_array = np.asarray(
            features,
            dtype=np.float32
        )

        # Check trained model feature count
        expected_features = getattr(
            model, "n_features_in_", 5
        )

        if expected_features != feature_array.shape[1]:
            raise ValueError(
                "Model expects "
                + str(expected_features)
                + " features, but application provides 5."
            )

        # Predict candidate regions
        predictions = model.predict(feature_array)

        # Red for SVM, Blue for Decision Tree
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
                predicted_count += 1

    # Blend original and predicted image
    result = cv2.addWeighted(
        image,
        0.65,
        output,
        0.35,
        0
    )

    # Save prediction image
    result_filename = (
        model_name.lower().replace(" ", "_")
        + "_"
        + uuid.uuid4().hex
        + ".png"
    )

    result_path = os.path.join(
        RESULT_FOLDER,
        result_filename
    )

    if not cv2.imwrite(result_path, result):
        raise ValueError("Unable to save prediction image.")

    return result_filename, predicted_count


# Main application route
@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    error = None

    if request.method == "POST":

        file = request.files.get("retinal_image")
        model_name = request.form.get("model")

        if not file or file.filename == "":
            error = "Please select a retinal image."

        elif model_name not in ["SVM", "Decision Tree"]:
            error = "Please select a valid model."

        elif not allowed_file(file.filename):
            error = "Please upload JPG, JPEG or PNG image."

        else:

            original_name = secure_filename(file.filename)

            if not original_name:
                error = "Invalid image filename."

            else:

                # Generate unique upload filename
                filename = (
                    uuid.uuid4().hex
                    + "_"
                    + original_name
                )

                image_path = os.path.join(
                    UPLOAD_FOLDER,
                    filename
                )

                try:

                    # Save uploaded image
                    file.save(image_path)

                    # Select model
                    model = (
                        svm_model
                        if model_name == "SVM"
                        else dt_model
                    )

                    # Run prediction
                    result_image, predicted_count = (
                        predict_image(
                            image_path,
                            model,
                            model_name
                        )
                    )

                    # Send results to HTML
                    result = {
                        "original": "uploads/" + filename,
                        "prediction": "results/" + result_image,
                        "model": model_name,
                        "count": predicted_count
                    }

                except Exception as e:

                    app.logger.exception(
                        "Prediction error"
                    )

                    error = (
                        "Prediction failed: " + str(e)
                    )

    return render_template(
        "index.html",
        result=result,
        error=error
    )


# Render server
if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port
    )
