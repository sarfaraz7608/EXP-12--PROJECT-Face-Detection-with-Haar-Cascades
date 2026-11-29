# EXP-12: IMAGE PROCESSING PROJECT

## Student Details

**Name:** SARFARAZ I

**Register Number:** 212225230252

## Aim

To implement image processing techniques using OpenCV and Python, including Region of Interest (ROI) segmentation, handwriting detection, and object detection using the MobileNet-SSD model.

## Software Required

- Anaconda - Python 3.7
- Python
- OpenCV
- NumPy
- Matplotlib

## I) REGION OF INTEREST (ROI) SEGMENTATION

### Algorithm

1. Import all the necessary modules.
2. Read an image using `cv2.imread()`.
3. Convert the image from BGR to RGB format.
4. Display the original image using Matplotlib.
5. Define the Region of Interest (ROI) coordinates.
6. Create a blank mask using NumPy.
7. Place the selected ROI on the mask.
8. Apply the `cv2.bitwise_and()` operation to segment the ROI.
9. Display the segmented ROI.

### Python Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert to RGB
image = cv2.imread('3-IMAGE.jpg')

if image is None:
    print("Error: Image not found!")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 3: Define the Region of Interest (ROI)
roi = image[100:420, 200:550]

# Step 4: Create a blank mask
mask = np.zeros_like(image)

# Step 5: Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 6: Perform bitwise AND operation
segmented_roi = cv2.bitwise_and(image, mask)

# Step 7: Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(
    segmented_roi,
    cv2.COLOR_BGR2RGB
)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

## II) HANDWRITING DETECTION IN AN IMAGE

### Algorithm

1. Import the necessary modules.
2. Read the input image using `cv2.imread()`.
3. Convert the image into grayscale.
4. Apply Gaussian Blur to reduce noise.
5. Use Canny Edge Detection to identify edges.
6. Find contours in the edge-detected image using `cv2.findContours()`.
7. Filter contours based on area.
8. Draw bounding boxes around the detected regions using `cv2.rectangle()`.
9. Display the handwriting detection result.

### Python Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image
image = cv2.imread('3-IMAGE.jpg')

if image is None:
    print("Error: Image not found!")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Step 3: Apply Gaussian Blur
blurred_image = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

# Step 4: Apply Canny Edge Detection
edges = cv2.Canny(
    blurred_image,
    50,
    150
)

# Display Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Step 5: Find contours
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Step 6: Filter contours and draw bounding boxes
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

# Step 7: Display handwriting detection result
plt.imshow(
    cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
)
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()
```

## III) OBJECT DETECTION WITH LABELS USING MOBILENET-SSD

### Algorithm

1. Import the necessary modules.
2. Download and add the MobileNet-SSD configuration file and weights file.
3. Load the pretrained model using `cv2.dnn.readNetFromCaffe()`.
4. Define the class labels for object detection.
5. Read the input image.
6. Convert the image into a blob using `cv2.dnn.blobFromImage()`.
7. Set the model input and perform object detection using `net.forward()`.
8. Check the confidence value of each detected object.
9. Draw bounding boxes and object labels on the image.
10. Display the final object detection result using Matplotlib.

### Required Model Files

- `deploy.prototxt`
- `mobilenet_iter_73000.caffemodel`

Model reference: https://github.com/chuanqi305/MobileNet-SSD

### Python Program

```python
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set configuration and weights files
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 2: Load the pretrained MobileNet-SSD model
net = cv2.dnn.readNetFromCaffe(
    config_file,
    weights
)

# Step 3: Define class labels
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

# Step 4: Read the image
image = cv2.imread('3-IMAGE.jpg')

if image is None:
    print("Error: Image not found!")
    exit()

(h, w) = image.shape[:2]

# Step 5: Convert image to RGB
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# Step 6: Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image,
    0.007843,
    (300, 300),
    127.5
)

# Step 7: Perform object detection
net.setInput(blob)
detections = net.forward()

# Step 8: Process detected objects
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(detections[0, 0, i, 1])
        label = class_labels[index]

        box = detections[0, 0, i, 3:7] * np.array(
            [w, h, w, h]
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Draw bounding box
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        # Add object label
        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 9: Display the result
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Output
### 1.1. Original Image
<img width="363" height="471" alt="image" src="https://github.com/user-attachments/assets/37765dad-e646-43e1-8246-1429db737860" />


### 2. ROI Segmentation
<img width="371" height="454" alt="image" src="https://github.com/user-attachments/assets/9c854044-5d31-475b-a052-485fd55889ee" />

### 3.Canny Edge Detection

<img width="736" height="496" alt="image" src="https://github.com/user-attachments/assets/04257538-a9c4-4acc-97db-12738441819b" />


### 4. Handwriting Detection
<img width="706" height="498" alt="image" src="https://github.com/user-attachments/assets/8d4ad824-44f7-493b-984e-da12d814ba2c" />

### 5. Object Detection Using MobileNet-SSD
<img width="586" height="443" alt="image" src="https://github.com/user-attachments/assets/38a67d9b-f420-4579-8b75-faeb1ca9e3fa" />

## Result

Thus, the image processing project was implemented successfully using OpenCV and Python. ROI segmentation, handwriting detection, and object detection using MobileNet-SSD were performed and the results were displayed successfully.
