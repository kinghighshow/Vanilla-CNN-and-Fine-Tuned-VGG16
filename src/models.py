import pathlib

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers


@keras.saving.register_keras_serializable(package="lab")
class VGGPreprocess(layers.Layer):
    MEAN_BGR = (103.939, 116.779, 123.68)

    def call(self, inputs):
        bgr = keras.ops.flip(inputs, axis=-1)
        return bgr - keras.ops.convert_to_tensor(self.MEAN_BGR, dtype=inputs.dtype)


def _history_frame(history, stage):
    frame = pd.DataFrame(history.history)
    frame["stage"] = stage
    return frame


class CustomCNN:
    def __init__(self, image_size=(180, 180), filters=(32, 64, 128, 256, 256),
                 dropout=0.4, learning_rate=1e-3, model_dir="models"):
        self.image_size = image_size
        self.filters = filters
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.checkpoint_path = pathlib.Path(model_dir) / "custom_cnn_best.keras"
        self.model = None
        self.history = None

    @staticmethod
    def augmentation():
        return keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.2),
            layers.RandomContrast(0.15),
        ], name="augmentation")

    def build(self):
        inputs = keras.Input(shape=(*self.image_size, 3), name="image")
        x = self.augmentation()(inputs)
        x = layers.Rescaling(1.0 / 255)(x)
        for i, n_filters in enumerate(self.filters, start=1):
            x = layers.Conv2D(n_filters, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
            x = layers.BatchNormalization(name=f"bn{i}")(x)
            x = layers.Activation("relu", name=f"relu{i}")(x)
            x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.GlobalAveragePooling2D(name="gap")(x)
        x = layers.Dropout(self.dropout, name="dropout")(x)
        outputs = layers.Dense(1, activation="sigmoid", name="dog_probability")(x)
        self.model = keras.Model(inputs, outputs, name="custom_cnn")
        self.model.compile(optimizer=keras.optimizers.Adam(self.learning_rate),
                           loss="binary_crossentropy", metrics=["accuracy"])
        return self.model

    def callbacks(self, patience=10):
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        return [
            keras.callbacks.ModelCheckpoint(self.checkpoint_path, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience),
        ]

    def train(self, train_ds, val_ds, epochs=50):
        history = self.model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                                 callbacks=self.callbacks(), verbose=2)
        self.history = _history_frame(history, "custom CNN")
        return self.history

    def load_best(self):
        return keras.models.load_model(self.checkpoint_path)


class VGG16FineTuner:
    def __init__(self, image_size=(180, 180), cut_layer="block4_pool", head_units=256,
                 dropout=0.5, model_dir="models"):
        self.image_size = image_size
        self.cut_layer = cut_layer
        self.head_units = head_units
        self.dropout = dropout
        self.model_dir = pathlib.Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.head_path = self.model_dir / "vgg16_head_only.keras"
        self.top_path = self.model_dir / "vgg16_top_finetuned.keras"
        self.full_path = self.model_dir / "vgg16_finetuned.keras"
        self.conv_base = keras.applications.vgg16.VGG16(
            weights="imagenet", include_top=False, input_shape=(*image_size, 3))
        self.frozen_body = keras.Model(self.conv_base.input,
                                       self.conv_base.get_layer(cut_layer).output,
                                       name="vgg16_blocks1_4")
        self.frozen_body.trainable = False
        cut_index = [l.name for l in self.conv_base.layers].index(cut_layer)
        self.tunable_layers = self.conv_base.layers[cut_index + 1:]
        self.top = None
        self.history = []

    def layer_table(self):
        frozen = {l.name for l in self.frozen_body.layers}
        return pd.DataFrame([
            {"layer": l.name, "type": type(l).__name__, "params": l.count_params(),
             "status": "frozen" if l.name in frozen else "fine-tuned"}
            for l in self.conv_base.layers[1:]
        ])

    def extract_features(self, dataset, with_flips=False):
        preprocess = VGGPreprocess()
        feats, labels = [], []
        for images, y in dataset:
            feats.append(self.frozen_body(preprocess(images), training=False).numpy())
            labels.append(y.numpy())
            if with_flips:
                flipped = tf.image.flip_left_right(images)
                feats.append(self.frozen_body(preprocess(flipped), training=False).numpy())
                labels.append(y.numpy())
        return np.concatenate(feats), np.concatenate(labels)

    def build_top(self):
        inputs = keras.Input(shape=self.frozen_body.output.shape[1:], name="block4_features")
        x = inputs
        for layer in self.tunable_layers:
            x = layer(x)
        x = layers.Flatten(name="flatten")(x)
        x = layers.Dense(self.head_units, activation="relu", name="head_dense")(x)
        x = layers.Dropout(self.dropout, name="head_dropout")(x)
        outputs = layers.Dense(1, activation="sigmoid", name="dog_probability")(x)
        self.top = keras.Model(inputs, outputs, name="vgg16_block5_and_head")
        return self.top

    def _fit(self, stage, train, val, epochs, optimizer, path, patience, batch_size):
        self.top.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
        callbacks = [
            keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience),
        ]
        history = self.top.fit(*train, validation_data=val, epochs=epochs, batch_size=batch_size,
                               shuffle=True, callbacks=callbacks, verbose=2)
        frame = _history_frame(history, stage)
        self.history.append(frame)
        return frame

    def train_head(self, train, val, epochs=8, learning_rate=1e-4, batch_size=32):
        for layer in self.tunable_layers:
            layer.trainable = False
        return self._fit("1 · head only (VGG16 frozen)", train, val, epochs,
                         keras.optimizers.Adam(learning_rate), self.head_path, 4, batch_size)

    def fine_tune(self, train, val, epochs=20, learning_rate=1e-5, batch_size=32):
        self.top = keras.models.load_model(self.head_path)
        for layer in self.top.layers:
            if layer.name.startswith("block5"):
                layer.trainable = True
        return self._fit("2 · fine-tune block5 + head", train, val, epochs,
                         keras.optimizers.RMSprop(learning_rate), self.top_path, 6, batch_size)

    def trainable_summary(self):
        return pd.DataFrame([
            {"layer": l.name, "trainable": l.trainable, "params": l.count_params()}
            for l in self.top.layers if l.count_params() > 0
        ])

    def full_history(self):
        frame = pd.concat(self.history, ignore_index=True)
        frame["epoch"] = np.arange(1, len(frame) + 1)
        return frame

    def assemble_best(self):
        best_top = keras.models.load_model(self.top_path)
        inputs = keras.Input(shape=(*self.image_size, 3), name="image")
        x = VGGPreprocess(name="vgg_preprocess")(inputs)
        x = self.frozen_body(x, training=False)
        outputs = best_top(x)
        full = keras.Model(inputs, outputs, name="vgg16_finetuned")
        full.save(self.full_path)
        return full

    def load_best(self):
        return keras.models.load_model(self.full_path)
