from objectDetector import *

def main():
    #configuring object detector variables
    videoPath = 0
    configPath = "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
    modelPath = "frozen_inference_graph.pb"
    classesPath = "coco.names"

    #configuring memory directories
    tempMemDir = "tempMemory"
    perMemDir = "permanentMemory"

    #toggle switches
    faceDetectionActive = True

    #setting up and running object detector code
    objectDetector = ObjectDetector(
        videoPath, 
        configPath, 
        modelPath, 
        classesPath, 
        tempMemDir, 
        perMemDir, 
        faceDetectionActive
    )
    print("Object Detection Active")
    objectDetector.onVideo()

if __name__ == '__main__':
    main()