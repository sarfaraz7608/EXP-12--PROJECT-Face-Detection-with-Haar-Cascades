@'
# EXP-12 - PROJECT: Face Detection with Haar Cascades

## Name: SARFARAZ I

## Reg No: 212225230252

## Aim

To implement image segmentation using Region of Interest, handwriting detection using edge detection and contours, and object detection using MobileNet-SSD using OpenCV and Python.

## Software Required

- Anaconda - Python 3.7
- Python
- OpenCV
- NumPy
- Matplotlib

## Algorithm

### I) Image Segmentation using Region of Interest

1. Import the required libraries.
2. Read the input image and convert it from BGR to RGB.
3. Display the original image.
4. Define the Region of Interest using the specified coordinates.
5. Create a blank mask of the same size as the original image and place the ROI on the mask.
6. Perform bitwise conjunction using `cv2.bitwise_and()`.
7. Convert the segmented ROI to RGB and display the result.

### II) Handwriting Detection in an Image

1. Import the required libraries and read the input image.
2. Convert the image to grayscale.
3. Apply Gaussian blur using a 5 × 5 kernel to reduce noise.
4. Apply the Canny edge detector with thresholds 50 and 150.
5. Display the Canny edge detection result.
6. Find contours using `cv2.findContours()`.
7. Filter contours based on area greater than 50.
8. Draw bounding boxes around the detected contours.
9. Display the handwriting detection result.

### III) Object Detection with Labels using MobileNet-SSD

1. Import the required libraries.
2. Set the MobileNet-SSD configuration file and weights file.
3. Load the pretrained model using `cv2.dnn.readNetFromCaffe()`.
4. Create the class label dictionary.
5. Read the input image and obtain its height and width.
6. Convert the image to RGB and create a blob.
7. Set the model input and perform forward propagation.
8. Select detections with confidence greater than 0.5.
9. Obtain the class index, label, and bounding box coordinates.
10. Display the final object detection result.

## Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# I) Image Segmentation using Region of Interest

image = cv2.imread('3-IMAGE.jpg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented_roi = cv2.bitwise_and(image, mask)

segmented_roi_rgb = cv2.cvtColor(
    segmented_roi,
    cv2.COLOR_BGR2RGB
)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# II) Handwriting Detection in an Image

image = cv2.imread('note.jpg')

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

blurred_image = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

edges = cv2.Canny(
    blurred_image,
    50,
    150
)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

plt.imshow(
    cv2.cvtColor(
        result_image,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Handwriting Detection")
plt.axis('off')
plt.show()


# III) Object Detection using MobileNet-SSD

config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

net = cv2.dnn.readNetFromCaffe(
    config_file,
    weights
)

class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'person',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}

image = cv2.imread('group.jpg')
(h, w) = image.shape[:2]

image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

plt.imshow(image_rgb)
plt.title("Original Image for Object Detection")
plt.axis('off')
plt.show()

blob = cv2.dnn.blobFromImage(
    image,
    0.007843,
    (300, 300),
    127.5
)

net.setInput(blob)
detections = net.forward()

for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = (
            detections[0, 0, i, 3:7]
            * np.array([w, h, w, h])
        )

        (startX, startY, endX, endY) = box.astype("int")

        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()

```

## Output

### I) Segmented ROI

The original image is displayed and the specified Region of Interest is extracted using the given coordinates and displayed as the segmented ROI.

**Input image**

<img width="363" height="471" alt="Screenshot 2026-11-29 225840" src="https://github.com/user-attachments/assets/7a562aba-4f54-4d63-b5b2-2af49946c4ae" />

**output image**

<img width="371" height="454" alt="Screenshot 2026-11-29 225828" src="https://github.com/user-attachments/assets/dce8c80b-4e45-476c-8903-72d0466ccda3" />



### II) Handwriting Detection

The image is converted to grayscale and blurred. Canny edge detection is applied and contours with an area greater than 50 are detected. Bounding boxes are drawn around the detected regions.
**input image**

<img width="311" height="214" alt="image" src="https://github.com/user-attachments/assets/fed4bf73-bc1f-49c5-b401-16e541c5b7f9" />

**Canny Edge detection**

<img width="307" height="208" alt="image" src="https://github.com/user-attachments/assets/3b347a8d-c342-4f3e-b39f-646bc37c1664" />

**Handwriting detection**

<img width="312" height="211" alt="image" src="https://github.com/user-attachments/assets/b298f3e2-8184-46b6-856b-a089aa8dcd38" />



### III) Object Detection with MobileNet-SSD

The MobileNet-SSD model detects objects with a confidence greater than 0.5. The detected objects are displayed with bounding boxes and their corresponding class labels.

**object detection**

<img width="318" height="243" alt="image" src="https://github.com/user-attachments/assets/b6e2d6c1-2e7f-460e-aa4e-ae4ed88d7f9d" />


## Result

Thus, image segmentation using Region of Interest, handwriting detection using Canny edge detection and contours, and object detection using MobileNet-SSD were implemented successfully using OpenCV and Python.
