import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from sklearn.preprocessing import LabelBinarizer
import os

def load_images_from_directory(directory, target_size=(224,224)):
    images = []
    labels = []
    for label in sorted(os.listdir(directory)):
        label_path = os.path.join(directory, label)
        if not os.path.isdir(label_path):
            continue
        for imgf in os.listdir(label_path):
            p = os.path.join(label_path, imgf)
            try:
                img = load_img(p, target_size=target_size)
                img = img_to_array(img)
                images.append(img)
                labels.append(label)
            except Exception as e:
                # skip unreadable files
                continue
    images = np.array(images, dtype='float32')
    labels = np.array(labels)
    return images, labels

def plot_training(H, epochs, plotPath):
    plt.style.use('default')
    plt.figure()
    plt.plot(np.arange(0, epochs), H.history['loss'], label='train_loss')
    plt.plot(np.arange(0, epochs), H.history['val_loss'], label='val_loss')
    plt.plot(np.arange(0, epochs), H.history['accuracy'], label='train_acc')
    plt.plot(np.arange(0, epochs), H.history['val_accuracy'], label='val_acc')
    plt.title('Training Loss and Accuracy')
    plt.xlabel('Epoch #')
    plt.ylabel('Loss/Accuracy')
    plt.legend()
    plt.savefig(plotPath)
    plt.close()
