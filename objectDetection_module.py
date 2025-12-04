import cv2
import numpy as np
import face_recognition
import os
import json

#reads class info to object detector
def readClasses():
    with open(classesPath, 'r') as f:
        classesList = f.read().splitlines()
        classesList.insert(0, '__Background__')
        colorList = np.random.uniform(low = 0, high = 255, size=(len(classesList), 3))
        return classesList, colorList
    
#will load all known faces from facial memory for face detection
def load_known_faces(file_path):
    # If the file doesn't exist, create it with empty face data
    if not os.path.exists(file_path):
        data = {'encodings': [], 'names': []}
        with open(file_path, 'w') as file:
            json.dump(data, file)

    #then attempt to load the file
    with open(file_path, 'r') as file:
        data = json.load(file)
    known_face_encodings = [np.array(encoding) for encoding in data['encodings']]
    known_face_names = data['names']
    return known_face_encodings, known_face_names
    
#will save all known faces to facial memory (done after updating the dictionary)
def save_known_faces(file_path, encodings, names):
    data = {
        'encodings': [encoding.tolist() for encoding in encodings],
        'names': names
    }
    with open(file_path, 'w') as file:
        json.dump(data, file)

#model configs
configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
modelPath = "frozen_inference_graph.pb"
classesPath = "coco.names"
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
net = cv2.dnn_DetectionModel(modelPath, configPath)
net.setInputSize(320, 320)
net.setInputScale(1.0/127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)
classesList, colorList = readClasses()

#will detect objects and faces (if there are people) and return them as arrays
def object_detection(image, permMemoryDir):
    file_path = os.path.join(permMemoryDir, "known_faces.json")
    known_face_encodings, known_face_names = load_known_faces(file_path)

    #setting the class labels, boxes and confidences for objects detected in the image
    classLabelIDs, confidences, bboxs = net.detect(image, confThreshold = 0.5)
    bboxs = list(bboxs)
    confidences = list(np.array(confidences).reshape(1, -1)[0])
    confidences = list(map(float, confidences))
    bboxIdx = cv2.dnn.NMSBoxes(bboxs, confidences, score_threshold = 0.65, nms_threshold = 0.2)
            
    #if the length of the array holding the class label ID's is greater than 0, an object has been detected
    objectsDetected = []
    facesDetected = []
    if len(bboxIdx) != 0:

        #for each ID in the array, figure out what type of object it is
        for i in range(0, len(bboxIdx)):
            #getting the box, confidence and the label from the ID and array position
            bbox = bboxs[np.squeeze(bboxIdx[i])]
            classConfidence = confidences[np.squeeze(bboxIdx[i])]
            classLabelID = np.squeeze(classLabelIDs[np.squeeze(bboxIdx[i])])

            #is this object class known or unknown
            if classLabelID < len(classesList):
                classLabel = classesList[classLabelID]
            else:
                classLabel = "Unknown"

            #adding this object to the array of detected objects
            objectsDetected.append(classLabel)

            #if a person is detected, try and get a face
            if classLabel == "person":
                #change image to greyscale and then scan for faces
                grayImage = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                        
                #getting face location images and the encodings for those images
                face_locations = face_cascade.detectMultiScale(grayImage, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

                #getting the face encodings and setting a rectangle around the face
                face_encodings = []
                for (x, y, w, h) in face_locations:
                    # Convert the detected face region to RGB (face_recognition requires RGB)
                    face_image_rgb = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)
                    # Get the face encoding
                    encoding = face_recognition.face_encodings(face_image_rgb)
                    if encoding:
                        face_encodings.append(encoding[0])

                for face_encoding, (x, y, w, h) in zip(face_encodings, face_locations):
                    #getting facial mathes to this detected face
                    matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                    name = "Unknown"

                    #if there are known facial encodings, get who it is
                    if known_face_encodings:
                        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                        best_match_index = np.argmin(face_distances)
                        if matches[best_match_index]:
                            name = known_face_names[best_match_index]
                            facesDetected.append(name)

                    # Draw a rectangle around the face and label it
                    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(image, name, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

                    #if this face is unknown, get a new facial encoding set for it
                    if name == "Unknown":
                        #getting image of the face, a new name, and showing the image
                        face_image = image[y:y+h, x:x+w]
                        new_name = f"Person {len(known_face_names) + 1}"
                        cv2.imshow("Unknown Face", face_image)

                        #appending encodings and name to the dictionary and saving it to file
                        known_face_encodings.append(face_encoding)
                        known_face_names.append(new_name)
                        save_known_faces(file_path, known_face_encodings, known_face_names)
                        print(f"Added {new_name} to known faces.")
                    save_known_faces(file_path, known_face_encodings, known_face_names)

    #writing the data to memory to be processed by the brain
    with open("imageRecognitionData.txt", 'w') as file:
        file.write(f"objects detected - {objectsDetected}\n")
        file.write(f"faces detected - {objectsDetected}\n")