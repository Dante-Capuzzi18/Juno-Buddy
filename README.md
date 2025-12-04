# Juno-Buddy
Little AI buddy I made in 2024 named 'Juno'. Most of the files here are disconnected, they're the research and precursor software to a robot I'm working on, but GPTtesting.py works as a silly voice buddy program.

## About
Juno-Buddy is an early research prototype for a personal robot assistant concept.  
The project explores:

- Speech recognition and voice-command interaction  
- Text-to-speech and audio responses  
- YOLO and CV2-based object detection and face detection  
- Image captioning (BLIP)  
- Local language modeling (GPT-2)  
- A modular multimodal “brain” architecture  

The system is implemented across several experimental modules.  
The primary interactive demo is **GPTtesting.py**, which runs a lightweight voice assistant that listens, responds, and executes commands.

## Features

### Voice Buddy (GPTtesting.py)
- Real-time speech recognition  
- Command parsing (e.g., `command bark`, `command exit`)  
- Plays sound effects and music  
- Conversational fallback using GPT-2 Large  
- Maintains last 3 interactions for short-term memory  
- Basic assistant behavior and personality  

### Vision & Detection Modules
Located in **brain.py** and the `deprecated/` folder:

- YOLO-based object detection  
- CV2 Haar Cascade face detection  
- BLIP image captioning  
- Prototypes of the perception pipeline for the planned robot  

These modules may run slowly depending on your hardware, but they demonstrate functional image and face recognition.

# Libraries Used

Common
- os, time, random, re and json standard python libraries
- cv2
- numpy
- concurrent.futures for threading
- mutagen

Speech Recognition
- speech_recognition
- pygame
- pyttsx3

Object Detection/Image Recognition
- face_recognition
- transformers, including Blip, GPT2
- PyTorch

  
