# Computer Vision Mid-Term Study Guide
## Core Principles of Image Processing and Pipelines

---

# 📚 **OVERVIEW OF IMAGE PROCESSING PIPELINE**

## **Image Processing Hierarchy**
```
Raw Image Input
     ↓
Preprocessing (Enhancement, Noise Reduction)
     ↓
Feature Extraction (Edges, Corners, Descriptors)
     ↓
Feature Matching/Analysis
     ↓
High-Level Tasks (Recognition, Tracking, etc.)
```

---

# 🎯 **LAB 1: FUNDAMENTALS - Image I/O & Color Spaces**

## **Core Concepts**

### **1. Image Representation**
- **Image = 3D NumPy array**: `(height, width, channels)`
- **Data type**: `uint8` (0-255 pixel values)
- **Color channel order**: BGR (OpenCV) vs RGB (Matplotlib)

### **2. Color Space Conversions**
| From BGR to... | Use Case | When to Use |
|---|---|---|
| **RGB** | `cv2.COLOR_BGR2RGB` | Matplotlib display, ML models |
| **Grayscale** | `cv2.COLOR_BGR2GRAY` | Faster processing, edge detection |
| **HSV** | `cv2.COLOR_BGR2HSV` | Color-based object detection |

### **3. HSV Color Detection Pipeline**
```python
# Standard color detection workflow
1. Convert to HSV: cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
2. Define color range: lower_bound = [H_min, S_min, V_min]
3. Create mask: cv2.inRange(hsv, lower_bound, upper_bound)  
4. Apply mask: cv2.bitwise_and(image, image, mask=mask)
```

### **4. Point Operations**
**Formula**: `new_pixel = alpha × old_pixel + beta`
- **Alpha (contrast)**: `>1` increases, `<1` decreases
- **Beta (brightness)**: `>0` brightens, `<0` darkens

### **5. Key HSV Ranges**
- **Red**: [0-10, 120-255, 70-255] + [170-180, 120-255, 70-255]
- **Green**: [35-85, 50-255, 50-255]
- **Blue**: [100-130, 50-255, 50-255]

---

# 🎨 **LAB 2: IMAGE ENHANCEMENT - Histograms & Filtering**

## **Histogram-Based Enhancement**

### **1. Histogram Analysis**
- **Left-skewed** → Underexposed (dark image)
- **Right-skewed** → Overexposed (bright image)
- **Narrow distribution** → Low contrast
- **Wide distribution** → High contrast

### **2. Enhancement Methods**
| Method | Use Case | Pros/Cons |
|---|---|---|
| **Global Equalization** | Low contrast images | ✅ Simple, ❌ Amplifies noise |
| **CLAHE** | Non-uniform lighting | ✅ Adaptive, ❌ Slower |

**CLAHE Parameters**:
- `clipLimit=1.0`: Conservative, natural
- `clipLimit=2.0`: Balanced (recommended)
- `clipLimit=8.0`: Aggressive, artifacts

## **Filtering for Noise Removal**

### **3. Noise Types & Solutions**
| Noise Type | Best Filter | Function | Why |
|---|---|---|---|
| **Gaussian** | Gaussian Blur | `cv2.GaussianBlur()` | Low-pass removes high-freq noise |
| **Salt & Pepper** | Median Filter | `cv2.medianBlur()` | Non-linear, replaces outliers |
| **General** | Bilateral Filter | `cv2.bilateralFilter()` | Edge-preserving smoothing |

### **4. Convolution Kernels**
```python
# Box Filter (Averaging)
[[1/9, 1/9, 1/9],
 [1/9, 1/9, 1/9], 
 [1/9, 1/9, 1/9]]  # Blurs image

# Sharpening
[[ 0, -1,  0],
 [-1,  5, -1],
 [ 0, -1,  0]]     # Enhances edges

# Sobel X (Vertical edges)
[[-1, 0, 1],
 [-2, 0, 2],
 [-1, 0, 1]]       # Detects vertical edges
```

---

# 🔍 **LAB 3: FEATURE DETECTION - Primitives & Morphology**

## **Primitive Detection Pipeline**

### **1. Edge Detection (Canny)**
```python
edges = cv2.Canny(gray, threshold1, threshold2)
```
**Process**: Gaussian Blur → Gradient → Non-max Suppression → Hysteresis
**Parameters**: `threshold2 ≈ 2-3 × threshold1`

### **2. Corner Detection (Harris)**
```python
corners = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=0.04)
```
**Properties**: 
- ✅ Rotation invariant
- ❌ NOT scale invariant
- **Use**: Feature matching, tracking

### **3. Line Detection (Hough)**
```python
lines = cv2.HoughLines(edges, rho=1, theta=np.pi/180, threshold=200)
```
**Representation**: `ρ = x·cos(θ) + y·sin(θ)`
**Use**: Lane detection, document alignment

### **4. Circle Detection (Hough)**
```python
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50)
```
**Parameters**: Tune `param2` for sensitivity, set radius constraints

## **Morphological Operations**

### **5. Basic Operations**
| Operation | Effect | Formula | Use Case |
|---|---|---|---|
| **Erosion** | Shrinks white regions | - | Remove noise, separate objects |
| **Dilation** | Expands white regions | - | Fill holes, connect objects |
| **Opening** | Clean small noise | Erosion + Dilation | Remove salt noise |
| **Closing** | Fill small holes | Dilation + Erosion | Remove pepper noise |

### **6. Advanced Operations**
| Operation | Formula | Purpose |
|---|---|---|
| **Gradient** | Dilation - Erosion | Extract boundaries |
| **Top Hat** | Original - Opening | Find small bright features |
| **Black Hat** | Closing - Original | Find small dark features |

---

# 🔗 **LAB 4: FEATURE MATCHING - Descriptors & Homography**

## **Feature Matching Pipeline**

### **1. SIFT Features**
```python
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)
```
**Properties**: Scale + Rotation invariant
**Output**: 128-dimensional descriptors

### **2. Feature Matching**
```python
bf = cv2.BFMatcher()
matches = bf.knnMatch(desc1, desc2, k=2)
```

### **3. Lowe's Ratio Test**
```python
good_matches = []
for m, n in matches:
    if m.distance < 0.50 * n.distance:  # Strict threshold
        good_matches.append(m)
```
**Purpose**: Remove ambiguous matches

### **4. Homography Estimation**
```python
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)
```
**RANSAC**: Robust estimation, removes outliers
**Minimum**: 4 point correspondences needed

### **5. Image Warping**
```python
warped = cv2.warpPerspective(src_img, H, (width, height))
```

## **Applications**
- **Panorama stitching**
- **Document perspective correction**  
- **Augmented reality overlay**
- **Image registration**

---

# 📷 **LAB 5: CAMERA CALIBRATION - Geometry & Transformations**

## **Geometric Transformations**

### **1. Transformation Hierarchy** (Increasing complexity)
```
Rigid (3 DOF) → Translation + Rotation
    ↓
Similarity (4 DOF) → + Uniform Scaling  
    ↓
Affine (6 DOF) → + Shearing
    ↓
Projective (8 DOF) → + Perspective
```

### **2. 2D Transformation Matrix**
```python
# Similarity transformation
T = [s*cos(θ)  -s*sin(θ)  tx]
    [s*sin(θ)   s*cos(θ)  ty]
    [   0          0       1]
```

## **Camera Calibration**

### **3. Pinhole Camera Model**
```
[u]   [fx  0  cx] [X]
[v] = [0  fy cy] [Y]  + distortion
[1]   [0   0  1] [Z]
```

### **4. Calibration Parameters**
- **Intrinsic Matrix**: `fx, fy` (focal length), `cx, cy` (principal point)
- **Distortion**: Radial (`k1, k2, k3`) + Tangential (`p1, p2`)

### **5. Calibration Process**
1. **Generate chessboard pattern**
2. **Capture 20+ images** from different angles
3. **Detect chessboard corners**
4. **Solve for camera parameters**
5. **Assess quality** (re-projection error < 1.0 pixel)

### **6. Undistortion**
```python
undistorted = cv2.undistort(image, mtx, dist, None, mtx)
```

## **AR Application Pipeline**
1. **Detect ArUco markers**
2. **Estimate 3D pose**
3. **Project 3D objects to 2D**
4. **Render augmented scene**

---

# 🤖 **LAB 6: MACHINE LEARNING FOUNDATIONS**

## **K-Nearest Neighbors (KNN)**

### **1. Algorithm**
```python
1. Calculate distance to all training points
2. Find K nearest neighbors  
3. Count their labels
4. Predict majority class
```

### **2. Distance Metrics**
- **Euclidean**: `√[(x₁-x₂)² + (y₁-y₂)²]`
- **Manhattan**: `|x₁-x₂| + |y₁-y₂|`

### **3. Choosing K**
- **K=1**: Sensitive to noise
- **K=3,5**: Good balance
- **K=large**: Smoother, less sensitive

## **Linear Classifier (Perceptron)**

### **4. Decision Function**
```python
output = w₁*x₁ + w₂*x₂ + bias
prediction = 1 if output > 0 else 0
```

### **5. Learning Rule**
```python
if prediction != true_label:
    weights += learning_rate * true_label * features
    bias += learning_rate * true_label
```

### **6. Comparison**
| Aspect | KNN | Linear Classifier |
|---|---|---|
| **Learning** | Lazy (no training) | Eager (learns weights) |
| **Decision Boundary** | Complex, flexible | Straight line only |
| **Memory** | Stores all data | Just weights |
| **Speed** | Slow prediction | Fast prediction |

---

# 🚀 **COMMON PIPELINES & APPLICATIONS**

## **1. Object Detection Pipeline**
```
Input Image → Preprocessing → Feature Extraction → Classification/Detection
```

## **2. Document Scanning Pipeline**
```
Camera Input → SIFT Features → Feature Matching → Homography → Perspective Correction
```

## **3. Color-Based Tracking Pipeline**
```
Video Frame → BGR to HSV → Color Masking → Morphological Cleaning → Object Tracking
```

## **4. Quality Control Pipeline**
```
Industrial Image → Histogram Equalization → Edge Detection → Shape Analysis → Pass/Fail
```

## **5. Augmented Reality Pipeline**
```
Camera Feed → Marker Detection → Pose Estimation → 3D Projection → Rendering
```

---

# ⚡ **QUICK DECISION GUIDE**

## **When to Use Each Technique**

### **Preprocessing**
- **Low contrast** → CLAHE or Histogram Equalization
- **Noise** → Gaussian blur (Gaussian noise), Median (salt & pepper)
- **Need edge preservation** → Bilateral filter

### **Feature Detection**
- **Need edges** → Canny
- **Need corners** → Harris  
- **Need lines** → Hough Lines (after Canny)
- **Need circles** → Hough Circles

### **Object Detection**
- **Known color** → HSV thresholding
- **Complex objects** → SIFT + matching
- **Template matching** → Feature descriptors

### **Geometric Correction**
- **Document scanning** → Homography
- **Camera calibration** → Chessboard pattern
- **AR applications** → Pose estimation

### **Machine Learning**
- **Small dataset** → KNN
- **Simple linear problem** → Perceptron
- **Complex patterns** → Deep learning (later courses)

---

# 🎯 **EXAM TIPS**

## **Key Formulas to Remember**
1. **Point operations**: `new = alpha × old + beta`
2. **Canny thresholds**: `upper ≈ 2-3 × lower`
3. **HSV ranges**: Red=[0-10,170-180], Green=[35-85], Blue=[100-130]
4. **CLAHE clipLimit**: 1.0=conservative, 2.0=balanced, 8.0=aggressive
5. **Lowe's ratio**: `best.distance < 0.5 × second_best.distance`

## **Common Mistakes to Avoid**
- ❌ Forgetting BGR→RGB conversion for matplotlib
- ❌ Not preprocessing (blur, normalize) before feature detection  
- ❌ Using wrong color space for task (HSV for color detection)
- ❌ Forgetting to release camera: `cap.release()`
- ❌ Wrong order in morphological operations (Opening ≠ Closing)

## **Problem-Solving Strategy**
1. **Identify the goal** (enhancement, detection, matching, etc.)
2. **Choose appropriate preprocessing** (color space, filtering)
3. **Select feature extraction method** (edges, corners, descriptors)
4. **Apply post-processing** (morphology, filtering results)
5. **Validate results** (visualization, metrics)

---

# 📊 **SUMMARY TABLE**

| Lab | Core Technique | Key Function | Primary Use |
|---|---|---|---|
| **Lab 1** | Color spaces, I/O | `cv2.cvtColor()` | Image loading, display, color detection |
| **Lab 2** | Histograms, filtering | `cv2.equalizeHist()`, `cv2.GaussianBlur()` | Image enhancement, noise reduction |
| **Lab 3** | Feature detection | `cv2.Canny()`, `cv2.HoughLines()` | Edge/corner/shape detection |
| **Lab 3** | Morphology | `cv2.morphologyEx()` | Binary image cleaning |
| **Lab 4** | Feature matching | `cv2.SIFT_create()`, `cv2.findHomography()` | Image alignment, stitching |
| **Lab 5** | Camera geometry | `cv2.calibrateCamera()`, `cv2.undistort()` | Calibration, AR applications |
| **Lab 6** | Machine learning | KNN, Perceptron | Classification, recognition |

**Remember**: Computer vision is about building pipelines - each technique serves a specific purpose in the overall workflow! 🎯
