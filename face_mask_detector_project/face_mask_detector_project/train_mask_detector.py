import os
import argparse
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from utils import plot_training

def build_model(input_shape=(224,224,3), classes=2):
    baseModel = MobileNetV2(weights='imagenet', include_top=False,
                            input_tensor=Input(shape=input_shape))
    headModel = baseModel.output
    headModel = AveragePooling2D(pool_size=(7,7))(headModel)
    headModel = Flatten(name='flatten')(headModel)
    headModel = Dense(128, activation='relu')(headModel)
    headModel = Dropout(0.5)(headModel)
    headModel = Dense(classes, activation='softmax')(headModel)
    model = Model(inputs=baseModel.input, outputs=headModel)
    # freeze base
    for layer in baseModel.layers:
        layer.trainable = False
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="path to input dataset (folder with train/val subfolders)")
    ap.add_argument("--model", default="mask_detector.model", help="output model path")
    ap.add_argument("--epochs", type=int, default=10, help="number of epochs")
    ap.add_argument("--batch-size", type=int, default=32, help="batch size")
    args = ap.parse_args()

    # Expect dataset to have train and val directories each with with_mask and without_mask
    train_dir = os.path.join(args.dataset, "train")
    val_dir = os.path.join(args.dataset, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise ValueError("Dataset directory structure not found. See README for expected layout.")

    # Data generators
    trainAug = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        zoom_range=0.15,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    valAug = ImageDataGenerator(preprocessing_function=preprocess_input)

    trainGen = trainAug.flow_from_directory(
        train_dir,
        target_size=(224,224),
        color_mode='rgb',
        batch_size=args.batch_size,
        class_mode='categorical'
    )
    valGen = valAug.flow_from_directory(
        val_dir,
        target_size=(224,224),
        color_mode='rgb',
        batch_size=args.batch_size,
        class_mode='categorical'
    )

    model = build_model(input_shape=(224,224,3), classes=2)
    print(model.summary())

    INIT_LR = 1e-4
    opt = Adam(learning_rate=INIT_LR)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])

    H = model.fit(
        trainGen,
        steps_per_epoch=max(1, trainGen.samples // args.batch_size),
        validation_data=valGen,
        validation_steps=max(1, valGen.samples // args.batch_size),
        epochs=args.epochs
    )

    # save model
    model.save(args.model, save_format="h5")
    print(f"[INFO] model saved to {args.model}")
    try:
        plot_training(H, args.epochs, "training_plot.png")
        print("[INFO] training_plot.png saved")
    except Exception as e:
        pass

if __name__ == '__main__':
    main()
