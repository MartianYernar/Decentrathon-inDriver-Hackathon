from ultralytics import YOLO
import cv2

# Load model
model = YOLO('last2.pt')

# Load image
img = cv2.imread('test2.webp')  # Replace with your image path

# Run inference
results = model(img)

# # Draw predictions
anno = results[0].plot()

for result in results:
    if len(result.boxes) == 0:   # no detections
        name = "No objects detected"
    else:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            name = result.names[cls_id]
            conf = float(box.conf[0])
            print(f"Detected: {name} ({conf:.2f})")

print(name)
# # Show result
cv2.imshow('Result', anno)
cv2.waitKey(0)  # Wait until a key is pressed
cv2.destroyAllWindows()


# from ultralytics import YOLO
# import cv2
# import numpy as np
# import torch

# # Load an existing image
# img = cv2.imread('ty.jpg') # Replace 'input_image.png' with your image file

# # Or create a new image (e.g., a blank white image)
# # img = 255 * np.ones((480, 640, 3), dtype=np.uint8)

# model = YOLO('bestbl.pt')
# cap = cv2.VideoCapture(0)



# while True:
#     try:
#         # ret, frame = cap.read()
#         results = model(img)
#         anno = results[0].plot()
        
#         cv2.imshow('', anno)
#         cv2.waitKey(1)
#     except Exception as ex:
#         print(ex)



        