"""
Offline Data Preparation Reference Module (CRISP-DM Phase 3).

In the reference notebook (Project_FGD_Deteksi_Dan_Tracking_Kendaraan.ipynb, Cells 20-25),
image denoising (2D Convolutional AutoEncoder) and bounding-box-aware augmentations
(Albumentations) are strictly OFFLINE training-set preparation steps applied prior to
Genetic Algorithm hyperparameter search and YOLO training — NOT runtime operations on
user inference videos.
"""

from __future__ import annotations

from typing import Any

PHASE3_DATA_PREP_SUMMARY: dict[str, Any] = {
    "denoising_autoencoder": {
        "input_shape": (128, 128, 3),
        "noise_factor": 0.4,
        "encoder_layers": [
            "Conv2D(32, 3x3, relu, same) + MaxPooling2D(2x2)",
            "Conv2D(16, 3x3, relu, same) + MaxPooling2D(2x2)",
        ],
        "decoder_layers": [
            "Conv2D(16, 3x3, relu, same) + UpSampling2D(2x2)",
            "Conv2D(32, 3x3, relu, same) + UpSampling2D(2x2)",
            "Conv2D(3, 3x3, sigmoid, same)",
        ],
        "optimizer": "adam",
        "loss": "mse",
        "epochs": 15,
        "batch_size": 32,
        "val_loss_start": 0.0795,
        "val_loss_end": 0.0207,
    },
    "albumentations_pipeline": [
        {
            "name": "brightness",
            "transform": "A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0)",
            "purpose": "Ketahanan terhadap variasi pencahayaan siang/sore/mendung.",
        },
        {
            "name": "hsv",
            "transform": "A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=15, val_shift_limit=15, p=1.0)",
            "purpose": "Adaptasi variasi suhu warna kamera CCTV & warna kendaraan.",
        },
        {
            "name": "flip",
            "transform": "A.HorizontalFlip(p=1.0)",
            "purpose": "Invariansi orientasi lajur kiri/kanan jalan.",
        },
        {
            "name": "motion",
            "transform": "A.MotionBlur(p=1.0)",
            "purpose": "Simulasi motion blur dari kendaraan berkecepatan tinggi.",
        },
        {
            "name": "noise",
            "transform": "A.GaussNoise(p=1.0)",
            "purpose": "Ketahanan terhadap sensor noise kamera pengawas.",
        },
        {
            "name": "affine",
            "transform": "A.Affine(scale=(0.9, 1.1), rotate=(-10, 10), shear=(-5, 5), p=1.0)",
            "purpose": "Ketahanan terhadap variasi sudut kemiringan & jarak kamera.",
        },
    ],
    "bbox_params": "A.BboxParams(format='yolo', label_fields=['class_labels'])",
    "generated_samples": 768,
}


def get_offline_augmentation_table():
    """Return a concise, insight-focused DataFrame of the 6 offline training transforms."""
    import pandas as pd

    concise_rows = [
        {
            "Transformasi Latih": "Brightness & Contrast (±30%)",
            "Kondisi Nyata yang Diatasi": "Perubahan cahaya siang terik ke mendung/sore",
        },
        {
            "Transformasi Latih": "Hue, Saturation & Value",
            "Kondisi Nyata yang Diatasi": "Bias warna sensor antar-kamera CCTV berbeda",
        },
        {
            "Transformasi Latih": "Horizontal Flip",
            "Kondisi Nyata yang Diatasi": "Arah lajur kiri maupun kanan tidak membiaskan deteksi",
        },
        {
            "Transformasi Latih": "Motion Blur",
            "Kondisi Nyata yang Diatasi": "Kendaraan melaju kencang yang tampak kabur di frame",
        },
        {
            "Transformasi Latih": "Gaussian Noise",
            "Kondisi Nyata yang Diatasi": "Bintik kualitas rekaman rendah atau kompresi tinggi",
        },
        {
            "Transformasi Latih": "Affine (Skala, Rotasi ±10°, Shear)",
            "Kondisi Nyata yang Diatasi": "Kemiringan tiang kamera dan variasi jarak pandang",
        },
    ]
    return pd.DataFrame(concise_rows)

