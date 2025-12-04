from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import cv2
import time

#image analysis functions
from imageRecognition_module import image_recognition
from objectDetection_module import object_detection
# --- add functions as necessary ---

#brain configs
videoPath = 0
tempMemoryDir = "tempMemory"
permMemoryDir = "permanentMemory"
imagePath = os.path.join(tempMemoryDir, "image_data.jpg")

#determining if the video capture is opened successfully
cap = cv2.VideoCapture(videoPath)
if (cap.isOpened() == False):
    print("Error opening video capture...")
    exit()
(success, image) = cap.read()

#making sure memory directories exist
if not os.path.exists(tempMemoryDir):
    os.makedirs(tempMemoryDir)
if not os.path.exists(permMemoryDir):
    os.makedirs(permMemoryDir)

#running detection functions -> analyzing data gathered -> running outputs from timers
while success:
    #will break out of this loop if the 'q' button is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

    #running detection functions and gathering data
    with ThreadPoolExecutor() as executor:
        #running functions with their parameters
        futures = [
            executor.submit(image_recognition, image),
            executor.submit(object_detection, image, permMemoryDir),
            # --- add functions as necessary ---
        ]

    #process data from thread outputs

    #execute output threads if necessary

    #showing the video feed and getting the next image
    cv2.imshow("Video Feed", image)
    (success, image) = cap.read()
cv2.destroyAllWindows()