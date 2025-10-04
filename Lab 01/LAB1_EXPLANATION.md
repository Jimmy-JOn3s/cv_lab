# Lab 1: Your First Computer Vision Program - Quick Reference

## Overview
This lab introduces fundamental OpenCV operations for image loading, display, color space conversion, and basic manipulations.

---

## 1. Read Image

### 1.1 Read Image from File
```python
image = cv2.imread('assets/photo.png')
```
**What it does:** Loads an image from disk into memory as a NumPy array

**Why use it:** 
- First step in any image processing pipeline
- Returns image in BGR format (OpenCV's default)
- Returns `None` if file doesn't exist (always check!)

**Key points:**
- Image is a 3D NumPy array: `(height, width, channels)`
- dtype is `uint8` (values 0-255)

---

### 1.2 Inspect Properties
```python
image.shape   # (height, width, channels)
image.dtype   # uint8
```
**What it does:** Shows image dimensions and data type

**Why use it:**
- Verify image loaded correctly
- Understand structure before processing
- Debug size/channel issues

---

### 1.3 Read from Webcam
```python
cap = cv2.VideoCapture(0)
ret, frame = cap.read()
```
**What it does:** Captures live video stream from camera

**Why use it:**
- Real-time computer vision applications
- Testing algorithms on live input
- Video processing

**Key points:**
- `0` = default camera (1, 2... for additional cameras)
- `ret` = success flag, `frame` = captured image
- Always release: `cap.release()` and `cv2.destroyAllWindows()`

---

## 2. Display Image

### 2.1 Display with OpenCV
```python
cv2.imshow('Window Name', image)
cv2.waitKey(5000)  # Wait 5 seconds
cv2.destroyAllWindows()
```
**What it does:** Opens window showing the image

**Why use it:**
- Quick preview during development
- Works for debugging

**Problem:** 
- Can crash on macOS
- Not ideal for Jupyter notebooks

---

### 2.2 Display with Matplotlib (Better for Notebooks)
```python
plt.imshow(image_rgb)
plt.axis('off')
plt.show()
```
**What it does:** Displays image in matplotlib figure

**Why use it:**
- Works reliably in Jupyter notebooks
- Better control over layout/subplots
- Needs RGB format (OpenCV loads BGR!)

---

### 2.3 Display Individual Color Channels
```python
blue_channel = image[:, :, 0]
green_channel = image[:, :, 1]
red_channel = image[:, :, 2]
```
**What it does:** Extracts individual color channels from BGR image

**Why use it:**
- Analyze color distribution
- Debug color issues
- Color-based segmentation

**Key insight:**
- OpenCV uses **BGR** order: `[0]=Blue, [1]=Green, [2]=Red`
- Each channel is 2D grayscale array (height × width)

---

## 3. Color Space Conversion

### 3.1 BGR → RGB
```python
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```
**What it does:** Converts Blue-Green-Red to Red-Green-Blue order

**Why use it:**
- Display correctly in matplotlib
- Prepare for libraries expecting RGB
- Machine learning models often need RGB

---

### 3.2 BGR → Grayscale
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
```
**What it does:** Converts color image to single-channel grayscale

**Why use it:**
- Many algorithms work better on grayscale (faster, simpler)
- Face detection, edge detection, OCR
- Reduces data by 3x (1 channel vs 3)

**How it works:** Weighted average of R, G, B channels

---

### 3.3 BGR → HSV (Hue-Saturation-Value)
```python
image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
```
**What it does:** Converts to HSV color space separating color from brightness

**Why use it:**
- **Better for color detection** (lighting-independent)
- Easier to isolate specific colors
- Robust segmentation

**HSV Channels:**
- **H (Hue):** Color type (0-179 in OpenCV)
  - 0-10: Red
  - 35-85: Green
  - 100-130: Blue
- **S (Saturation):** Color intensity (0-255)
  - 0 = gray, 255 = vivid
- **V (Value):** Brightness (0-255)
  - 0 = black, 255 = bright

---

### 3.4 Color-Based Segmentation (HSV)
```python
lower_bound = np.array([35, 100, 100])  # Green lower
upper_bound = np.array([85, 255, 255])  # Green upper
mask = cv2.inRange(image_hsv, lower_bound, upper_bound)
segmented = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)
```
**What it does:** Isolates pixels within specific color range

**Why use it:**
- Detect colored objects (red ball, green shirt, etc.)
- Color-based tracking
- Remove backgrounds

**Process:**
1. Convert to HSV
2. Define color range bounds
3. Create binary mask (white=match, black=no match)
4. Apply mask to original image

**Red color special case:**
Red wraps around in HSV (0-10 AND 170-180), so need TWO ranges:
```python
mask1 = cv2.inRange(hsv, [0, 120, 70], [10, 255, 255])
mask2 = cv2.inRange(hsv, [170, 120, 70], [180, 255, 255])
red_mask = cv2.bitwise_or(mask1, mask2)
```

---

## 4. Brightness & Contrast (Point Operations)

### Adjust Brightness and Contrast
```python
alpha = 1.5   # Contrast multiplier
beta = 50     # Brightness offset
adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
```
**What it does:** Applies linear transformation to pixel values

**Formula:** `new_pixel = alpha × old_pixel + beta`

**Why use it:**
- Fix under/over-exposed images
- Enhance visibility
- Preprocessing for analysis

**Parameters:**
- **alpha (contrast):**
  - `> 1.0` → increase contrast (wider range)
  - `< 1.0` → decrease contrast (narrower range)
  - `= 1.0` → no change
- **beta (brightness):**
  - `> 0` → brighten image
  - `< 0` → darken image
  - `= 0` → no change

**Key point:** `convertScaleAbs()` automatically clips to [0, 255] and converts to uint8

---

## 5. Save Images to Disk

```python
cv2.imwrite('assets/output.jpg', image)
```
**What it does:** Saves image array to file

**Why use it:**
- Store processed results
- Export for sharing
- Save intermediate steps

**Important notes:**
- Input must be in **BGR format** (OpenCV's format)
- If you have RGB, convert first: `cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)`
- Create directory first if needed: `os.makedirs("folder", exist_ok=True)`
- Supported formats: `.jpg`, `.png`, `.bmp`, `.tiff`, etc.

**Cannot save directly:**
- HSV images → Convert to BGR first
- RGB images → Convert to BGR first
- Images outside [0, 255] → Clip/normalize first

---

## 6. Image Manipulations

### 6.1 Crop (Extract Region)
```python
y1, y2 = 50, 200   # Row range
x1, x2 = 100, 300  # Column range
cropped = image[y1:y2, x1:x2]
```
**What it does:** Extracts rectangular region using NumPy slicing

**Why use it:**
- Focus on region of interest (ROI)
- Remove unwanted borders
- Extract detected objects

**Syntax:** `image[rows, columns]` or `image[y1:y2, x1:x2]`

**Key points:**
- First index = rows (Y-axis, top to bottom)
- Second index = columns (X-axis, left to right)
- No copying - creates a view (fast!)

---

### 6.2 Draw Rectangle
```python
img_copy = image.copy()  # Work on copy!
cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
```
**What it does:** Draws rectangle on image

**Why use it:**
- Visualize detected regions
- Mark bounding boxes
- Annotate images

**Parameters:**
- `(x1, y1)` = top-left corner
- `(x2, y2)` = bottom-right corner
- `(B, G, R)` = color in BGR
- `thickness` = line width (-1 = filled)

**Important:** Always work on a copy: `image.copy()` to preserve original!

---

### 6.3 Draw Circle
```python
cv2.circle(image, (center_x, center_y), radius, (255, 0, 0), 2)
```
**What it does:** Draws circle on image

**Why use it:**
- Mark detected points
- Highlight features
- Draw attention to specific locations

---

### 6.4 Draw Line
```python
cv2.line(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
```
**What it does:** Draws line between two points

**Why use it:**
- Connect features
- Show trajectories
- Visualize relationships

---

### 6.5 Add Text
```python
cv2.putText(image, "Hello", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 
            1, (255, 255, 255), 2)
```
**What it does:** Renders text on image

**Why use it:**
- Label detected objects
- Display information
- Add timestamps/metadata

---

## Common Patterns & Best Practices

### 1. Always Check if Image Loaded
```python
if image is None:
    print("Error: Could not load image.")
else:
    # Process image
```

### 2. BGR ↔ RGB Conversion for Display
```python
# OpenCV loads as BGR
image = cv2.imread('file.jpg')
# Convert to RGB for matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
```

### 3. Work on Copies When Drawing
```python
img_copy = image.copy()  # Preserve original
cv2.rectangle(img_copy, ...)
```

### 4. Release Resources
```python
cap.release()
cv2.destroyAllWindows()
```

---

## Quick Color Space Cheat Sheet

| Task | Best Color Space | Why |
|------|-----------------|-----|
| Display in matplotlib | RGB | Matplotlib expects RGB |
| Save with OpenCV | BGR | OpenCV saves as BGR |
| Color detection | HSV | Lighting-independent |
| Edge detection | Grayscale | Simpler, faster |
| Face detection | Grayscale | Standard for Haar/HOG |
| Machine learning | RGB (usually) | Most models trained on RGB |
| Skin detection | HSV or YCrCb | Better color clustering |

---

## HSV Color Ranges (Quick Reference)

```python
# RED (requires two ranges - wraps around)
lower_red1 = [0, 120, 70]      upper_red1 = [10, 255, 255]
lower_red2 = [170, 120, 70]    upper_red2 = [180, 255, 255]

# GREEN
lower_green = [35, 50, 50]     upper_green = [85, 255, 255]

# BLUE
lower_blue = [100, 50, 50]     upper_blue = [130, 255, 255]

# YELLOW
lower_yellow = [20, 50, 50]    upper_yellow = [30, 255, 255]

# CYAN
lower_cyan = [85, 50, 50]      upper_cyan = [100, 255, 255]

# MAGENTA/PINK
lower_magenta = [140, 50, 50]  upper_magenta = [170, 255, 255]
```

**Note:** Adjust Saturation (2nd value) and Value (3rd value) based on lighting conditions

---

## Troubleshooting

**Q: Colors look wrong when displaying?**
- Check if you converted BGR → RGB for matplotlib
- OpenCV uses BGR, matplotlib uses RGB

**Q: `cv2.imshow()` crashes on Mac?**
- Use matplotlib instead: `plt.imshow()`
- Or add proper exception handling and cleanup

**Q: Can't detect colored object?**
- Print HSV values to find correct range
- Try adjusting Saturation/Value thresholds
- Check lighting conditions

**Q: Image too dark/bright?**
- Use `cv2.convertScaleAbs()` to adjust
- Or histogram equalization (Lab 2)

**Q: Saved image has wrong colors?**
- Convert RGB → BGR before saving with `cv2.imwrite()`

---

## Key Takeaways

1. **OpenCV uses BGR**, most others use RGB - always convert for display/ML
2. **Grayscale** simplifies and speeds up many algorithms
3. **HSV** is superior for color-based detection and segmentation
4. **Always check** if image loaded: `if image is None:`
5. **Work on copies** when drawing to preserve original
6. **Release resources** after webcam/video capture
7. **Color detection** needs proper HSV range tuning
8. **Point operations** (brightness/contrast) use: `new = alpha × old + beta`
