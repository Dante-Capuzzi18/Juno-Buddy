import cv2
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
import os
import json

#config for image recognition
videoPath = 0
tempMemoryDir = "tempMemory"

#making sure memory directories exist
if not os.path.exists(tempMemoryDir):
    os.makedirs(tempMemoryDir)

#load the model and processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

#determining if the video capture is up and running
cap = cv2.VideoCapture(videoPath)
if (cap.isOpened() == False):
    print("Error opening video capture...")
    exit()

(success, image) = cap.read()

while success:
    # Convert frame to RGB and prepare it for the BLIP processor
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb_image, return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        generated_ids = model.generate(**inputs)
        caption = processor.decode(generated_ids[0], skip_special_tokens=True)
    
    print("Generated Caption: ", caption)

    #showing window and saving all processed data to memory
    cv2.imshow("ImageRecognition", image)
    temp_memory_path = os.path.join(tempMemoryDir, "image_recognition_data.json")
    with open(temp_memory_path, 'w') as file:
        json.dump(caption, file)

    #will break out of this loop if the 'q' button is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == ord("i"):
        break

    (success, image) = cap.read()
cv2.destroyAllWindows()