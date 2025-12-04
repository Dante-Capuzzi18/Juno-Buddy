import cv2
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch
import os
import json

#load the model and processor
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

#will generate a caption and return it given an image
def image_recognition(image):
    # Convert frame to RGB and prepare it for the BLIP processor
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    inputs = processor(images=rgb_image, return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        generated_ids = model.generate(**inputs)
        caption = processor.decode(generated_ids[0], skip_special_tokens=True)
    
    #writing the data to memory to be processed by the brain
    with open("imageRecognitionData.txt", 'w') as file:
                file.write(f"image caption - {caption}\n")