# Image Processing using OpenCV – ROI Segmentation, Handwriting Detection and Object Detection

## Developed By:

### Name : Chandru M

### Reg No: 212224230041



## Aim

To write a Python program using OpenCV and Matplotlib to perform the following image processing operations:

i) Perform ROI (Region of Interest) segmentation in an image using Bitwise AND.

ii) Perform handwriting detection in an image using Canny Edge Detection and Contours.

iii) Perform object detection with labels in an image using the MobileNet-SSD pretrained DNN model.

## Software Required

- Anaconda - Python 3.7 or above
- OpenCV library (`opencv-python`)
- NumPy library (`numpy`)
- Matplotlib library (`matplotlib`)
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) ROI Segmentation in an Image using Bitwise AND

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Read the input image using `cv2.imread()`.
- Step 3: Convert the image from BGR to RGB using `cv2.cvtColor()` and display the original image.
- Step 4: Define the ROI coordinates using array slicing.
- Step 5: Create a blank mask using `np.zeros_like()` with the same dimensions as the original image.
- Step 6: Place the extracted ROI onto the blank mask.
- Step 7: Perform Bitwise AND operation using `cv2.bitwise_and()` between the original image and the mask.
- Step 8: Convert the segmented ROI image from BGR to RGB.
- Step 9: Display the segmented ROI using `plt.imshow()`.

### II) Handwriting Detection in an Image

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Read the input image using `cv2.imread()` and convert it from BGR to RGB.
- Step 3: Display the original image using Matplotlib.
- Step 4: Convert the input image into grayscale using `cv2.cvtColor()`.
- Step 5: Apply Gaussian Blur using `cv2.GaussianBlur()` with a 5×5 kernel to reduce noise.
- Step 6: Apply Canny Edge Detection using `cv2.Canny()` with threshold values 50 and 150.
- Step 7: Find contours in the edge-detected image using `cv2.findContours()`.
- Step 8: Filter contours based on area greater than 50 pixels.
- Step 9: Draw bounding rectangles around the detected contours using `cv2.rectangle()`.
- Step 10: Convert the result image from BGR to RGB and display the handwriting detection result using Matplotlib.

### III) Object Detection with Labels in an Image using MobileNet-SSD

- Step 1: Import the necessary packages: `cv2`, `numpy`, and `matplotlib.pyplot`.
- Step 2: Load the pretrained MobileNet-SSD model using the configuration file (`deploy.prototxt`) and weights file (`mobilenet_iter_73000.caffemodel`).
- Step 3: Define the class labels for the 20 object categories.
- Step 4: Read the input image using `cv2.imread()` and obtain its height and width.
- Step 5: Convert the image from BGR to RGB for displaying with Matplotlib.
- Step 6: Create a blob from the input image using `cv2.dnn.blobFromImage()` with size 300×300.
- Step 7: Set the input blob to the network using `net.setInput()` and perform forward propagation using `net.forward()`.
- Step 8: Extract the confidence score and class index from the detection results.
- Step 9: Apply a confidence threshold of 0.5 to identify valid detections.
- Step 10: Calculate the bounding box coordinates and draw rectangles around detected objects using `cv2.rectangle()`.
- Step 11: Display the detected object labels using `cv2.putText()`.
- Step 12: Display the final object detection result using `plt.imshow()`.

## Program:

```python
I) ROI Segmentation in an Image using Bitwise AND


import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread(r"E:\College\THIRD YEAR\5TH SEM\DIPT\chandru1.jpeg")  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

II) Handwriting Detection in an Image

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread(r"E:\College\THIRD YEAR\5TH SEM\DIPT\chandru1.jpeg")  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

III) Object Detection with Labels in an Image using MobileNet-SSD

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set and add the config_file, weights to your folder
# Ensure you have the MobileNet-SSD files downloaded:
# Download: https://github.com/chuanqi305/MobileNet-SSD

config_file = 'deploy.prototxt'  # Path to the config file
weights = 'mobilenet_iter_73000.caffemodel'  # Path to the weights file

# Step 2: Use a pretrained DNN model (MobileNet-SSD v3)
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label and print the same
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}

# Step 5: Read the image
image = cv2.imread(r"E:\College\THIRD YEAR\5TH SEM\DIPT\chandru1.jpeg")  # Replace with your image path
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)

# Step 6: Set the model and threshold to 0.5
net.setInput(blob)
detections = net.forward()

# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
# Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()

```

## Output : 

### ROI Segmentation in an Image using Bitwise AND

#### Orginal Image 

<img width="242" height="434" alt="download" src="https://github.com/user-attachments/assets/eedae672-447b-4494-af8d-f862cd9ce80e" />


#### Segmented ROI

<img width="196" height="410" alt="download" src="https://github.com/user-attachments/assets/29f32530-bec9-44a6-9eba-db066234ef38" />


### Handwriting Detection in an Image

#### Orginal Image

<img width="196" height="410" alt="download" src="https://github.com/user-attachments/assets/7496de8b-f66d-436d-b510-b5503f08d8c2" />


#### Canny Edge Detection


<img width="208" height="410" alt="download" src="https://github.com/user-attachments/assets/04b89900-f06b-44bb-9fc6-ee8cf60a1ed5" />


#### Handwriting Detection

<img width="212" height="410" alt="download" src="https://github.com/user-attachments/assets/bd46db98-ba8c-41fb-b041-e2738220bbaa" />



### Object Detection with Labels in an Image using MobileNet-SSD


<img width="336" height="410" alt="download" src="https://github.com/user-attachments/assets/e587b4f3-b24a-4029-800c-2af0d8a5e9e5" />




## Result

Thus, ROI segmentation using Bitwise AND, handwriting detection using Canny Edge Detection and Contours, and object detection with labels using the MobileNet-SSD pretrained DNN model were successfully performed using OpenCV and Matplotlib.
