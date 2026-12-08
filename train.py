"""
Train a simple CNN on CIFAR-10.
Run: python train.py
The dataset is downloaded automatically by Keras on the first run.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
MODEL_DIR = BASE_DIR / "model"
RESULTS_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "cnn_model.keras"

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

def build_model():
    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ], name="data_augmentation")

    model = models.Sequential([
        layers.Input(shape=(32, 32, 3)),
        layers.Rescaling(1.0 / 255),
        augmentation,

        layers.Conv2D(32, (3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), padding="same"),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(10, activation="softmax"),
    ], name="cifar10_cnn")

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def main():
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.squeeze()
    y_test = y_test.squeeze()

    print("Building CNN model...")
    model = build_model()
    model.summary()

    # Start monitoring early stopping after epoch 10 so training runs for
    # at least 10 epochs while still allowing training to stop early later.
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        start_from_epoch=10,
    )

    print("Training model...")
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.2,
        epochs=25,
        batch_size=64,
        callbacks=[early_stopping],
        verbose=1,
    )

    print("Evaluating on the test dataset...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Test loss: {test_loss:.4f}")

    model.save(MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")

    # Accuracy and loss graphs
    plt.figure()
    plt.plot(history.history["accuracy"], label="Training accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("CNN Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "accuracy.png", dpi=150)
    plt.close()

    plt.figure()
    plt.plot(history.history["loss"], label="Training loss")
    plt.plot(history.history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CNN Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "loss.png", dpi=150)
    plt.close()

    predictions = model.predict(x_test, batch_size=64, verbose=1)
    predicted_labels = np.argmax(predictions, axis=1)

    report = classification_report(
        y_test,
        predicted_labels,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    (RESULTS_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    print("\nClassification Report:\n")
    print(report)

    matrix = confusion_matrix(y_test, predicted_labels)
    display = ConfusionMatrixDisplay(matrix, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(10, 10))
    display.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("CIFAR-10 Confusion Matrix")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print(f"Evaluation files saved in: {RESULTS_DIR}")
    print("Training and evaluation completed.")

if __name__ == "__main__":
    main()
