from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import tensorflow as tf
from tensorflow.keras import Model, regularizers
from tensorflow.keras import layers
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.optimizers import Adam


@tf.keras.utils.register_keras_serializable(package="pipeline2_novel")
class ToThreeChannelImage(layers.Layer):
    """
    Convert a spectrogram tensor into a 3-channel image tensor.

    Supported inputs
    ----------------
    - (batch, height, width, 1)
    - (batch, height, width, 3)
    - (batch, height, width, C>3)

    Behavior
    --------
    A tensor with one channel is repeated to three channels.
    A tensor with more than one non-RGB channel is reduced to one
    channel by averaging across the channel axis before repetition.

    Why a custom layer is used
    --------------------------
    A registered custom layer is safely serializable in saved Keras
    model artifacts, unlike anonymous Lambda functions.
    """

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        channels = tf.shape(inputs)[-1]

        def repeat_one_channel() -> tf.Tensor:
            return tf.repeat(inputs, repeats=3, axis=-1)

        def keep_rgb() -> tf.Tensor:
            return inputs

        def reduce_then_repeat() -> tf.Tensor:
            x_mean = tf.reduce_mean(inputs, axis=-1, keepdims=True)
            return tf.repeat(x_mean, repeats=3, axis=-1)

        return tf.case(
            pred_fn_pairs=[
                (tf.equal(channels, 1), repeat_one_channel),
                (tf.equal(channels, 3), keep_rgb),
            ],
            default=reduce_then_repeat,
            exclusive=True,
        )

    def get_config(self) -> dict:
        """
        Return the serializable configuration for Keras saving/loading.
        """
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="pipeline2_novel")
class MinMaxScaleToUnitInterval(layers.Layer):
    """
    Min-max scale each sample to the range [0, 1].

    Why this layer is used
    ----------------------
    Spectrogram values are not natural-image RGB values. Per-sample
    min-max scaling keeps the transfer-learning input range stable
    before passing tensors into the pretrained image backbone.
    """

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x_min = tf.reduce_min(inputs, axis=[1, 2, 3], keepdims=True)
        x_max = tf.reduce_max(inputs, axis=[1, 2, 3], keepdims=True)
        denom = tf.maximum(x_max - x_min, 1e-6)
        return (inputs - x_min) / denom

    def get_config(self) -> dict:
        """
        Return the serializable configuration for Keras saving/loading.
        """
        return super().get_config()


@dataclass
class NovelModelFactory:
    """
    Factory for Pipeline 2 deep-learning models.

    Supported models
    ----------------
    - cnn_baseline
    - cnn_bilstm
    - inceptionv3_transfer

    Why this factory exists
    -----------------------
    A single factory keeps architecture naming, compilation rules,
    and tunable hyperparameters consistent across training,
    evaluation, and registry export.
    """

    seed: int = 42
    default_num_classes: int = 1

    def __post_init__(self) -> None:
        """
        Set deterministic TensorFlow seeds where possible.
        """
        tf.keras.utils.set_random_seed(self.seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @staticmethod
    def available_models() -> list[str]:
        """
        Return the stable list of supported model names.
        """
        return [
            "cnn_baseline",
            "cnn_bilstm",
            "inceptionv3_transfer",
        ]

    def build_models(
        self,
        input_shape: tuple[int, int, int],
        model_names: Iterable[str] | None = None,
        *,
        learning_rate: float = 1e-4,
        dropout: float = 0.5,
        l2_weight: float = 1e-4,
        dense_units: int = 128,
        batch_norm: bool = False,
        freeze_backbone: bool = True,
        fine_tune_at: int | None = None,
    ) -> dict[str, Model]:
        """
        Build multiple compiled models with shared high-level settings.
        """
        selected_names = (
            list(model_names) if model_names is not None else self.available_models()
        )

        models: dict[str, Model] = {}
        for model_name in selected_names:
            models[model_name] = self.build_model(
                model_name=model_name,
                input_shape=input_shape,
                learning_rate=learning_rate,
                dropout=dropout,
                l2_weight=l2_weight,
                dense_units=dense_units,
                batch_norm=batch_norm,
                freeze_backbone=freeze_backbone,
                fine_tune_at=fine_tune_at,
            )
        return models

    def build_model(
        self,
        model_name: str,
        input_shape: tuple[int, int, int],
        *,
        learning_rate: float = 1e-4,
        dropout: float = 0.5,
        l2_weight: float = 1e-4,
        dense_units: int = 128,
        batch_norm: bool = False,
        freeze_backbone: bool = True,
        fine_tune_at: int | None = None,
    ) -> Model:
        """
        Build and compile one model by name.
        """
        model_name = str(model_name).strip()

        if model_name == "cnn_baseline":
            model = self._build_cnn_baseline(
                input_shape=input_shape,
                dropout=dropout,
                l2_weight=l2_weight,
                dense_units=dense_units,
                batch_norm=batch_norm,
            )
        elif model_name == "cnn_bilstm":
            model = self._build_cnn_bilstm(
                input_shape=input_shape,
                dropout=dropout,
                l2_weight=l2_weight,
                dense_units=dense_units,
                batch_norm=batch_norm,
            )
        elif model_name == "inceptionv3_transfer":
            model = self._build_inceptionv3_transfer(
                input_shape=input_shape,
                dropout=dropout,
                l2_weight=l2_weight,
                dense_units=dense_units,
                freeze_backbone=freeze_backbone,
                fine_tune_at=fine_tune_at,
            )
        else:
            raise ValueError(
                f"Unsupported model_name='{model_name}'. "
                f"Available models: {self.available_models()}"
            )

        self._compile_binary_model(model, learning_rate=learning_rate)
        return model

    # ------------------------------------------------------------------
    # Architecture builders
    # ------------------------------------------------------------------

    def _build_cnn_baseline(
        self,
        input_shape: tuple[int, int, int],
        *,
        dropout: float,
        l2_weight: float,
        dense_units: int,
        batch_norm: bool,
    ) -> Model:
        """
        Build a simple spectrogram CNN baseline.
        """
        reg = self._get_regularizer(l2_weight)

        inputs = layers.Input(shape=input_shape, name="input_spectrogram")
        x = inputs

        x = self._conv_block(
            x,
            filters=32,
            kernel_size=(3, 3),
            pool_size=(2, 2),
            regularizer=reg,
            batch_norm=batch_norm,
            block_name="block1",
        )
        x = self._conv_block(
            x,
            filters=64,
            kernel_size=(3, 3),
            pool_size=(2, 2),
            regularizer=reg,
            batch_norm=batch_norm,
            block_name="block2",
        )
        x = self._conv_block(
            x,
            filters=128,
            kernel_size=(3, 3),
            pool_size=(2, 2),
            regularizer=reg,
            batch_norm=batch_norm,
            block_name="block3",
        )

        # Stable Grad-CAM target across all Pipeline 2 models.
        # This is a no-op layer placed on the final convolutional
        # feature map before any pooling or dense head operations.
        x = layers.Activation("linear", name="gradcam_target")(x)

        x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
        x = layers.Dense(
            dense_units,
            activation="relu",
            kernel_regularizer=reg,
            name="dense_head",
        )(x)
        x = layers.Dropout(dropout, name="dropout_head")(x)
        outputs = layers.Dense(
            1,
            activation="sigmoid",
            kernel_regularizer=reg,
            name="prediction",
        )(x)

        return Model(inputs=inputs, outputs=outputs, name="cnn_baseline")


    def _build_cnn_bilstm(
        self,
        input_shape: tuple[int, int, int],
        *,
        dropout: float,
        l2_weight: float,
        dense_units: int,
        batch_norm: bool,
    ) -> Model:
        """
        Build the CNN-BiLSTM model aligned to the selected paper design.
        """
        reg = self._get_regularizer(l2_weight)

        inputs = layers.Input(shape=input_shape, name="input_spectrogram")
        x = inputs

        x = layers.Conv2D(
            filters=32,
            kernel_size=(3, 3),
            padding="same",
            activation="relu",
            kernel_regularizer=reg,
            name="paper_conv1",
        )(x)
        if batch_norm:
            x = layers.BatchNormalization(name="paper_bn1")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name="paper_pool1")(x)

        x = layers.Conv2D(
            filters=64,
            kernel_size=(2, 3),
            padding="same",
            activation="relu",
            kernel_regularizer=reg,
            name="paper_conv2",
        )(x)
        if batch_norm:
            x = layers.BatchNormalization(name="paper_bn2")(x)
        
        x = layers.MaxPooling2D(pool_size=(2, 2), name="paper_pool2")(x)

        # Stable Grad-CAM target across all Pipeline 2 models.
        # This captures the last 2D convolutional feature map before
        # it is flattened into a temporal sequence for the BiLSTM.
        x = layers.Activation("linear", name="gradcam_target")(x)

        x = layers.TimeDistributed(
            layers.Flatten(),
            name="paper_time_distributed_flatten",
        )(x)



        x = layers.Bidirectional(
            layers.LSTM(
                64,
                return_sequences=True,
                kernel_regularizer=reg,
                recurrent_regularizer=reg,
            ),
            name="paper_bilstm1",
        )(x)
        x = layers.Bidirectional(
            layers.LSTM(
                32,
                return_sequences=False,
                kernel_regularizer=reg,
                recurrent_regularizer=reg,
            ),
            name="paper_bilstm2",
        )(x)

        x = layers.Dense(
            dense_units,
            activation="relu",
            kernel_regularizer=reg,
            name="paper_dense",
        )(x)
        x = layers.Dropout(dropout, name="paper_dropout")(x)
        outputs = layers.Dense(
            1,
            activation="sigmoid",
            kernel_regularizer=reg,
            name="prediction",
        )(x)

        return Model(inputs=inputs, outputs=outputs, name="cnn_bilstm")

    def _build_inceptionv3_transfer(
        self,
        input_shape: tuple[int, int, int],
        *,
        dropout: float,
        l2_weight: float,
        dense_units: int,
        freeze_backbone: bool,
        fine_tune_at: int | None,
    ) -> Model:
        """
        Build a transfer-learning model using InceptionV3.
        """
        reg = self._get_regularizer(l2_weight)

        inputs = layers.Input(shape=input_shape, name="input_spectrogram")

        x = layers.Resizing(224, 224, name="inception_resize")(inputs)
        x = ToThreeChannelImage(name="inception_rgb_adapter")(x)
        x = MinMaxScaleToUnitInterval(name="inception_minmax_norm")(x)

        backbone = InceptionV3(
            include_top=False,
            weights="imagenet",
            input_shape=(224, 224, 3),
        )

        self._configure_transfer_backbone(
            backbone=backbone,
            freeze_backbone=freeze_backbone,
            fine_tune_at=fine_tune_at,
        )

        x = backbone(x, training=not freeze_backbone)

        # Stable Grad-CAM target across all Pipeline 2 models.
        # This is the final spatial feature map coming out of the
        # transfer backbone, before global pooling collapses it.
        x = layers.Activation("linear", name="gradcam_target")(x)

        x = layers.GlobalAveragePooling2D(name="inception_gap")(x)

        x = layers.BatchNormalization(name="inception_head_bn")(x)
        x = layers.Dense(
            dense_units,
            activation="relu",
            kernel_regularizer=reg,
            name="inception_head_dense",
        )(x)
        x = layers.Dropout(dropout, name="inception_head_dropout")(x)
        outputs = layers.Dense(
            1,
            activation="sigmoid",
            kernel_regularizer=reg,
            name="prediction",
        )(x)

        return Model(inputs=inputs, outputs=outputs, name="inceptionv3_transfer")

    # ------------------------------------------------------------------
    # Shared building blocks
    # ------------------------------------------------------------------

    @staticmethod
    def _get_regularizer(l2_weight: float):
        """
        Return an L2 regularizer or None when the strength is non-positive.
        """
        l2_weight = float(l2_weight)
        if l2_weight <= 0.0:
            return None
        return regularizers.l2(l2_weight)

    @staticmethod
    def _conv_block(
        x,
        *,
        filters: int,
        kernel_size: tuple[int, int],
        pool_size: tuple[int, int],
        regularizer,
        batch_norm: bool,
        block_name: str,
    ):
        """
        Apply a standard Conv2D -> optional BN -> MaxPool block.
        """
        x = layers.Conv2D(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
            kernel_regularizer=regularizer,
            name=f"{block_name}_conv",
        )(x)
        if batch_norm:
            x = layers.BatchNormalization(name=f"{block_name}_bn")(x)
        x = layers.MaxPooling2D(pool_size=pool_size, name=f"{block_name}_pool")(x)
        return x

    @staticmethod
    def _configure_transfer_backbone(
        *,
        backbone: Model,
        freeze_backbone: bool,
        fine_tune_at: int | None,
    ) -> None:
        """
        Configure trainability of the transfer-learning backbone.
        """
        if freeze_backbone:
            backbone.trainable = False
            return

        backbone.trainable = True

        if fine_tune_at is None:
            return

        fine_tune_at = int(fine_tune_at)
        for idx, layer in enumerate(backbone.layers):
            layer.trainable = idx >= fine_tune_at

    # ------------------------------------------------------------------
    # Compilation
    # ------------------------------------------------------------------

    @staticmethod
    def _compile_binary_model(model: Model, *, learning_rate: float) -> None:
        """
        Compile a binary classifier with a consistent optimizer and metrics.
        """
        model.compile(
            optimizer=Adam(learning_rate=float(learning_rate)),
            loss="binary_crossentropy",
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )
