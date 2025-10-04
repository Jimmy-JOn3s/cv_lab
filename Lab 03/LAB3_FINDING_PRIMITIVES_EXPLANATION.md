# Lab 3: Finding Primitives - Quick Reference

## Overview
Detects fundamental geometric features (corners, edges, lines, circles) in images - building blocks for object detection, tracking, and image stitching.

---

## 1. Canny Edge Detection

### What it does:
Detects edges by finding rapid changes in pixel intensity.

### How it works:
1. **Gaussian blur** → Remove noise
2. **Gradient calculation** → Find intensity changes (Sobel operators)
3. **Non-maximum suppression** → Thin edges to 1 pixel wide
4. **Double thresholding** → Strong edges (above `threshold2`), weak edges (between `threshold1` and `threshold2`)
5. **Edge tracking by hysteresis** → Keep weak edges only if connected to strong edges

### Code:
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, threshold1=50, threshold2=150)
```

### Parameters:
- **threshold1** (lower): Weak edges (50-100 typical)
- **threshold2** (upper): Strong edges (150-200 typical)
- **Rule of thumb**: `threshold2 ≈ 2-3 × threshold1`

### Why use it:
- Edge detection for shape analysis
- Preprocessing for line/circle detection
- Object boundary detection
- Feature extraction

### Tips:
- Lower thresholds → more edges (noisier)
- Higher thresholds → fewer edges (cleaner)
- Automatic thresholding based on median:
```python
v = np.median(gray)
lower = int(max(0, 0.66 * v))
upper = int(min(255, 1.33 * v))
edges = cv2.Canny(gray, lower, upper)
```

---

## 2. Harris Corner Detection

### What it does:
Detects corners (points where intensity changes significantly in multiple directions).

### How it works:
1. Compute image gradients `Ix`, `Iy`
2. Calculate gradient products: `Ix²`, `Iy²`, `Ix·Iy`
3. Build Harris matrix for each pixel
4. Compute corner response: `R = det(M) - k·trace(M)²`
5. Threshold to find corners

### Code:
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
harris_response = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)

# Threshold and mark corners
threshold = 0.1 * harris_response.max()
corners = np.argwhere(harris_response > threshold)
```

### Parameters:
- **blockSize**: Neighborhood size for corner detection (2-5 typical)
  - Larger → detects larger-scale corners
- **ksize**: Sobel aperture size (3, 5, 7)
  - Larger → smoother gradients
- **k**: Harris free parameter (0.04-0.06)
  - Lower k → more sensitive (more corners)

### Why dilate?
```python
kernel = np.ones((5, 5), np.uint8)
harris_dilated = cv2.dilate(harris_response, kernel)
```
- Makes corner responses **bigger/more visible**
- Doesn't detect more corners - just visualization
- Helps when marking corners on images

### Why use it:
- Feature matching (image stitching, panoramas)
- Object tracking
- 3D reconstruction
- Motion estimation

### Pros/Cons:
- ✅ Rotation invariant
- ✅ Fast computation
- ❌ NOT scale invariant (corners disappear when scaled)
- ❌ Sensitive to noise

---

## 3. Hough Line Transform

### What it does:
Detects straight lines in edge-detected images by voting in parameter space.

### How it works:
1. Start with edge map (from Canny)
2. For each edge point, compute all possible lines passing through it
3. Lines represented as `ρ = x·cos(θ) + y·sin(θ)`
   - **ρ**: Distance from origin
   - **θ**: Angle of perpendicular
4. Accumulate votes in (ρ, θ) space
5. Find peaks → these are detected lines

### Code:
```python
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLines(edges, rho=1, theta=np.pi/180, threshold=200)

# Draw lines
if lines is not None:
    for rho, theta in lines[:, 0]:
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        # Extend line to image boundaries
        x1 = int(x0 + 1000 * (-b))
        y1 = int(y0 + 1000 * a)
        x2 = int(x0 - 1000 * (-b))
        y2 = int(y0 - 1000 * a)
        cv2.line(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
```

### Parameters:
- **rho**: Distance resolution (1 pixel typical)
- **theta**: Angle resolution (`np.pi/180` = 1 degree)
- **threshold**: Minimum votes to detect line (100-300)
  - Higher → fewer, stronger lines
  - Lower → more, weaker lines

### Why use it:
- Lane detection (self-driving cars)
- Document alignment
- Architectural analysis
- Detecting straight edges in objects

### Tips:
- Always apply Canny edge detection first
- Adjust threshold based on image complexity
- Use Probabilistic Hough Transform (`HoughLinesP`) for line segments instead of infinite lines

---

## 4. Hough Circle Transform

### What it does:
Detects circles in grayscale images using gradient-based voting.

### How it works:
1. Detect edge gradients
2. For each edge point, vote for possible circle centers
3. For each potential center, find optimal radius
4. Return circles with sufficient votes

### Code:
```python
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
                           param1=50, param2=30, 
                           minRadius=0, maxRadius=0)

# Draw detected circles
if circles is not None:
    circles = np.uint16(np.around(circles))
    for x, y, r in circles[0, :]:
        cv2.circle(image, (x, y), r, (0, 255, 0), 2)      # Outer circle
        cv2.circle(image, (x, y), 2, (0, 0, 255), 3)      # Center
```

### Parameters:
- **dp**: Inverse ratio of accumulator resolution (1 = same as image)
- **minDist**: Minimum distance between circle centers
- **param1**: Upper threshold for Canny (lower = param1/2)
- **param2**: Accumulator threshold (lower = more circles)
- **minRadius, maxRadius**: Circle size constraints (0 = any size)

### Why use it:
- Object detection (coins, balls, wheels)
- Iris detection
- Quality control (circular part inspection)
- Traffic sign detection

### Tips:
- Blur image first for better results
- Tune `param2` to control sensitivity
- Set minDist to avoid duplicate detections
- Constrain radius range if you know object size

---

## Comparison Table

| Feature | Detects | Output | Best For |
|---------|---------|--------|----------|
| **Canny** | Edges | Binary edge map | Preprocessing, boundaries |
| **Harris** | Corners | (x, y) coordinates | Feature matching, tracking |
| **Hough Lines** | Lines | (ρ, θ) or segments | Lane detection, alignment |
| **Hough Circles** | Circles | (x, y, radius) | Circular object detection |

---

## Typical Pipeline

### 1. **Edge Detection → Line Detection**
```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
lines = cv2.HoughLines(edges, 1, np.pi/180, 200)
```

### 2. **Corner Detection for Matching**
```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
corners = cv2.cornerHarris(gray, 2, 3, 0.04)
keypoints = np.argwhere(corners > 0.1 * corners.max())
```

### 3. **Circle Detection for Objects**
```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (9, 9), 2)
circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1, 50,
                          param1=50, param2=30, minRadius=10, maxRadius=100)
```

---

## Common Issues & Solutions

### Canny not detecting edges
- Lower thresholds
- Blur image first: `cv2.GaussianBlur(gray, (5, 5), 1.4)`
- Check if image is too dark/bright

### Harris detecting too many/few corners
- Adjust threshold: `0.01 * max` (more corners) vs `0.5 * max` (fewer)
- Change `blockSize` or `k` parameter
- Apply non-maximum suppression

### Hough Lines detecting noise
- Increase threshold parameter
- Apply stronger Gaussian blur before Canny
- Filter lines by length/angle

### Hough Circles not working
- Blur image more: `cv2.GaussianBlur(gray, (9, 9), 2)`
- Adjust `param2` (lower = more sensitive)
- Set realistic `minRadius` and `maxRadius`
- Increase `minDist` to avoid duplicates

---

## Key Takeaways

1. **Canny** = Foundation for line/circle detection
2. **Harris** = Invariant to rotation, NOT scale
3. **Hough** = Works in parameter space (voting mechanism)
4. Always **preprocess** (grayscale, blur) before detection
5. **Tune parameters** based on your specific image/use case
6. Combine methods: Canny → Hough Lines, Harris → Feature Matching
