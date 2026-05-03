import numpy as np
import cv2
import os
import pandas as pd
import random
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from tkinter import Tk, filedialog  # Added for file selection

################# Parameters #####################
path = "myData"
labelFile = 'labels.csv'
batch_size_val = 50
epochs_val = 10
imageDimesions = (32, 32, 3)
testRatio = 0.2
validationRatio = 0.2
threshold = 0.75  # Probability threshold for prediction
model_name = "traffic_sign_model.h5"

###################################################

# ... [Keep your grayscale, equalize, and preprocessing functions exactly as they are] ...
def grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def equalize(img):
    return cv2.equalizeHist(img)


def preprocessing(img):
    img = grayscale(img)
    img = equalize(img)
    img = img / 255.0
    return img


def getClassName(classNo):
    labels = {0: 'Speed Limit 20 km/h', 1: 'Speed Limit 30 km/h', 2: 'Speed Limit 50 km/h',
              3: 'Speed Limit 60 km/h', 4: 'Speed Limit 70 km/h', 5: 'Speed Limit 80 km/h',
              6: 'End of Speed Limit 80 km/h', 7: 'Speed Limit 100 km/h', 8: 'Speed Limit 120 km/h',
              9: 'No passing', 10: 'No passing for vehicles over 3.5 metric tons',
              11: 'Right-of-way at next intersection', 12: 'Priority road', 13: 'Yield',
              14: 'Stop', 15: 'No vehicles', 16: 'Vehicles over 3.5 metric tons prohibited',
              17: 'No entry', 18: 'General caution', 19: 'Dangerous curve left',
              20: 'Dangerous curve right', 21: 'Double curve', 22: 'Bumpy road',
              23: 'Slippery road', 24: 'Road narrows on right', 25: 'Road work',
              26: 'Traffic signals', 27: 'Pedestrians', 28: 'Children crossing',
              29: 'Bicycles crossing', 30: 'Beware of ice/snow', 31: 'Wild animals crossing',
              32: 'End of all speed and passing limits', 33: 'Turn right ahead',
              34: 'Turn left ahead', 35: 'Ahead only', 36: 'Go straight or right',
              37: 'Go straight or left', 38: 'Keep right', 39: 'Keep left',
              40: 'Roundabout mandatory', 41: 'End of no passing',
              42: 'End of no passing by vehicles over 3.5 metric tons'}
    return labels.get(classNo, "Unknown")


# --- Load Model ---
if os.path.exists(model_name):
    model = load_model(model_name)
else:
    print("Please ensure the model is trained first!")
    exit()


def predict_frame(imgOriginal):
    """Helper function to process and predict a single frame"""
    img = np.asarray(imgOriginal)
    img = cv2.resize(img, (32, 32))
    img = preprocessing(img)
    img = img.reshape(1, 32, 32, 1)

    predictions = model.predict(img, verbose=0)
    classIndex = np.argmax(predictions)
    probabilityValue = np.amax(predictions)

    # Draw UI
    cv2.putText(imgOriginal, "CLASS: ", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
    cv2.putText(imgOriginal, "PROB: ", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    if probabilityValue > threshold:
        cv2.putText(imgOriginal, f"{getClassName(classIndex)}", (120, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0),
                    2)
        cv2.putText(imgOriginal, f"{round(probabilityValue * 100, 2)}%", (120, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                    (0, 255, 0), 2)
    return imgOriginal


def handle_image_upload():
    Tk().withdraw()
    path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png")])
    if path:
        img = cv2.imread(path)
        result = predict_frame(img)
        cv2.imshow("Image Prediction", result)
        cv2.waitKey(0)
        cv2.destroyWindow("Image Prediction")


def handle_video_upload():
    Tk().withdraw()
    path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi *.mov")])
    if path:
        v_cap = cv2.VideoCapture(path)
        while v_cap.isOpened():
            ret, v_frame = v_cap.read()
            if not ret: break
            result = predict_frame(v_frame)
            cv2.imshow("Video Prediction", result)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
        v_cap.release()
        cv2.destroyWindow("Video Prediction")


# --- Main Webcam Loop ---
cap = cv2.VideoCapture(0)
print("System Ready. Press 'i' for Image, 'v' for Video, 'q' to Quit.")

while True:
    success, imgOriginal = cap.read()
    if not success: break

    # Overlay Instructions
    cv2.putText(imgOriginal, "Webcam Mode - 'i': Upload Image | 'v': Upload Video", (10, 460),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    display_img = predict_frame(imgOriginal)
    cv2.imshow("Traffic Sign Detection", display_img)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('i'):
        handle_image_upload()
    elif key == ord('v'):
        handle_video_upload()

cap.release()
cv2.destroyAllWindows()