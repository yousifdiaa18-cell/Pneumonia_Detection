from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ---------------- Configuration ----------------
SEED = 42
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10
TRAIN_DIR = Path("dataset/train")
TEST_DIR = Path("dataset/test")
MODEL_DIR = Path("model")
MODEL_DIR.mkdir(exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# ---------------- Check dataset ----------------
for folder in [TRAIN_DIR / "NORMAL", TRAIN_DIR / "PNEUMONIA",
               TEST_DIR / "NORMAL", TEST_DIR / "PNEUMONIA"]:
    if not folder.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {folder}\n"
            "راجع README_AR.md وضع الصور في dataset/train و dataset/test."
        )

# Use a validation split from TRAIN only. TEST remains untouched until evaluation.
train_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["NORMAL", "PNEUMONIA"],
)

val_raw = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["NORMAL", "PNEUMONIA"],
)

test_raw = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False,
    label_mode="binary",
    class_names=["NORMAL", "PNEUMONIA"],
)

print("\nClass mapping:", train_raw.class_names)
print("Label 0 = NORMAL | Label 1 = PNEUMONIA")

def prepare(ds):
    return ds.map(
        lambda images, labels: (preprocess_input(images), labels),
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

train_ds = prepare(train_raw)
val_ds = prepare(val_raw)
test_ds = prepare(test_raw)

# ---------------- Model ----------------
augmentation = models.Sequential(
    [
        layers.RandomRotation(0.025),
        layers.RandomZoom(0.08),
    ],
    name="data_augmentation",
)

backbone = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3),
)
backbone.trainable = False

inputs = layers.Input(shape=(224, 224, 3), name="xray_image")
x = augmentation(inputs)
x = backbone(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.30)(x)
outputs = layers.Dense(1, activation="sigmoid", name="pneumonia_probability")(x)
model = models.Model(inputs, outputs, name="pneumonia_mobilenetv2")

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc"),
    ],
)

model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ModelCheckpoint(
       str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True,
    ),
    ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6),
]

# ---------------- Training ----------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# Load best checkpoint and evaluate once on held-out test set.
best_model = tf.keras.models.load_model(MODEL_DIR / "best_model.keras")
test_metrics = best_model.evaluate(test_ds, return_dict=True, verbose=1)

with open(MODEL_DIR / "test_metrics.json", "w", encoding="utf-8") as f:
    json.dump({k: float(v) for k, v in test_metrics.items()}, f, indent=2)

# ---------------- Classification report ----------------
y_true = np.concatenate([labels.numpy().ravel() for _, labels in test_ds]).astype(int)
y_scores = best_model.predict(test_ds, verbose=1).ravel()
y_pred = (y_scores >= 0.5).astype(int)

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=["NORMAL", "PNEUMONIA"],
    output_dict=True,
    zero_division=0,
)

with open(MODEL_DIR / "classification_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

print("\nTest metrics:")
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")

print("\nClassification report:")
print(classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=["NORMAL", "PNEUMONIA"],
    zero_division=0,
))

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
disp = ConfusionMatrixDisplay(cm, display_labels=["NORMAL", "PNEUMONIA"])
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - Test Set")
plt.tight_layout()
plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=160)
plt.close()

# ---------------- Training curves ----------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(history.history["accuracy"], label="Training")
axes[0].plot(history.history["val_accuracy"], label="Validation")
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="Training")
axes[1].plot(history.history["val_loss"], label="Validation")
axes[1].set_title("Loss")
axes[1].set_xlabel("Epoch")
axes[1].legend()

fig.tight_layout()
fig.savefig(MODEL_DIR / "training_history.png", dpi=160)
plt.close(fig)

print("\nTraining and evaluation finished.")
print(f"Model saved to: {MODEL_DIR / 'best_model.keras'}")
