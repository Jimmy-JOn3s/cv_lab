# Lab 05: Camera Calibration - Complete Documentation

## Overview
Lab 05 focuses on **Camera Calibration**, **Geometric Transformations**, and **Augmented Reality (AR)**. This lab teaches fundamental concepts in computer vision including pinhole camera models, intrinsic/extrinsic parameters, lens distortion correction, and real-time AR applications.

## Learning Objectives
- Understand camera calibration theory and practice
- Learn geometric transformations (rigid, similarity, affine)
- Implement interactive transformation visualization
- Apply camera calibration to AR applications
- Work with chessboard patterns for calibration
- Correct lens distortion in real images

---

## Lab Components

### 1. **lab5.0_gen_chessboard.py** - Chessboard Pattern Generator

**Purpose**: Generates a precise 9×6 chessboard pattern for camera calibration.

**Key Features**:
- **A4-sized output** at 300 DPI for printing
- **9×6 internal corners** (10×7 squares total)
- **200px square size** for optimal detection
- **Centered layout** on A4 canvas
- **High-quality PNG output**

**Technical Details**:
```python
# Configuration
A4_WIDTH_PX = 2480      # 8.27 inches * 300 DPI
A4_HEIGHT_PX = 3508     # 11.69 inches * 300 DPI
BOARD_COLS = 10         # Number of squares horizontally
BOARD_ROWS = 7          # Number of squares vertically
SQUARE_SIZE_PX = 200    # Size of each square in pixels
```

**Usage**:
1. Run the script to generate `A4_Chessboard_9x6.png`
2. Print the image on A4 paper
3. Mount on a flat, rigid surface for calibration

---

### 2. **lab5.1_geometric_transformation_student_copy.ipynb** - Transformation Theory

**Purpose**: Interactive notebook exploring geometric transformations in computer vision.

**Topics Covered**:
- **Rigid Transformations**: Rotation + Translation (preserves distances and angles)
- **Similarity Transformations**: Rotation + Translation + Uniform Scaling
- **Affine Transformations**: Linear transformations + Translation
- **Projective Transformations**: Homography mappings

**Key Learning Points**:
- Transformation matrix construction
- Order of operations importance
- Visual effects of different transformations
- Mathematical foundations of computer vision

**Transformation Hierarchy**:
```
Projective (8 DOF)
    ↑
Affine (6 DOF)
    ↑
Similarity (4 DOF)
    ↑
Rigid (3 DOF)
```

---

### 3. **lab5.2_trf_interactive_student_copy.py** - Interactive Transformation Visualizer

**Purpose**: Real-time interactive tool for understanding geometric transformations.

#### **Architecture Overview**

**Main Components**:
1. **Image Loading System**: Downloads/creates sample images
2. **UI Setup**: Creates OpenCV window with trackbars
3. **Transformation Engine**: Real-time matrix computation
4. **Mode Switching**: Rigid vs Similarity transformations

#### **Trackbar Logic Deep Dive**

**Configuration Structure**:
```python
TRACKBARS_CONFIG = {
    'Angle': ('Angle', -180, 180, 180),           # Range: -180° to +180°
    'Translate X': ('Translate X', -150, 150, 150), # Range: -150px to +150px  
    'Translate Y': ('Translate Y', -100, 100, 100), # Range: -100px to +100px
    'Scale': ('Scale', 20, 200, 100),             # Range: 0.2x to 2.0x
}
```

**Format**: `(display_name, min_value, max_value, default_position)`

**Position-to-Value Conversion**:
```python
# OpenCV trackbars only support 0 to max_range
# To support negative values, we use offset calculation
angle = trackbar_position + min_value
# Example: position=180, min_value=-180 → angle=0°
# Example: position=0, min_value=-180 → angle=-180°
# Example: position=360, min_value=-180 → angle=180°
```

**Trackbar Range Calculation**:
```python
range_max = max_val if min_val == 0 else max_val - min_val
# For angle: range_max = 180 - (-180) = 360
# For scale: range_max = 200 - 20 = 180
```

#### **Transformation Modes**

**Rigid Mode (mode=0)**:
- **Degrees of Freedom**: 3 (rotation, tx, ty)
- **Scale**: Fixed at 1.0
- **Preserves**: Distances and angles
- **Use Cases**: Object tracking, registration

**Similarity Mode (mode=1)**:
- **Degrees of Freedom**: 4 (rotation, tx, ty, scale)
- **Scale**: Variable (0.2x to 2.0x)
- **Preserves**: Angles only
- **Use Cases**: Image resizing, template matching

#### **Transformation Matrix Construction**

```python
# Step 1: Create rotation + scale matrix around center
transform_matrix = cv2.getRotationMatrix2D(center, angle, scale)
# Result: 2x3 matrix [R|t_rotation]

# Step 2: Add user translation
transform_matrix[0, 2] += tx  # Add translation in x
transform_matrix[1, 2] += ty  # Add translation in y

# Final matrix:
# [cos(θ)*s  -sin(θ)*s   tx_total]
# [sin(θ)*s   cos(θ)*s   ty_total]
```

#### **Interactive Controls**

- **ESC**: Exit application
- **'m'**: Toggle between Rigid/Similarity modes
- **Trackbars**: Real-time parameter adjustment
- **Visual Feedback**: Mode indicator and scale display

---

### 4. **lab5.3_calibrate_camera.py** - Camera Calibration System

**Purpose**: Automated camera calibration using chessboard detection.

#### **Calibration Theory**

**Camera Model**:
```
[u]   [fx  0  cx] [X]
[v] = [0  fy cy] [Y]  + distortion correction
[1]   [0   0  1] [Z]
```

**Parameters to Estimate**:
- **Intrinsic Matrix (mtx)**: `fx, fy` (focal lengths), `cx, cy` (principal point)
- **Distortion Coefficients (dist)**: `k1, k2, k3` (radial), `p1, p2` (tangential)

#### **Calibration Process**

**Step 1: Object Point Generation**
```python
# Create 3D grid of chessboard corners
objp = np.zeros((9 * 6, 3), np.float32)
objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2)
objp = objp * SQUARE_SIZE_MM  # Scale to real-world size
```

**Step 2: Corner Detection**
```python
# Find chessboard corners in image
ret, corners = cv2.findChessboardCorners(gray, (9, 6), None)
# Refine to sub-pixel accuracy
corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
```

**Step 3: Calibration Computation**
```python
# Solve for camera parameters
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints,      # 3D world points
    imgpoints,      # Corresponding 2D image points
    image_size,     # Image dimensions
    None, None      # Initial camera matrix (auto-computed)
)
```

#### **Quality Assessment**

**Re-projection Error**:
```python
# Project 3D points back to 2D using calibrated parameters
imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
# Calculate difference from detected corners
error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
```

**Quality Metrics**:
- **Good calibration**: < 1.0 pixel error
- **Acceptable**: 1.0-2.0 pixel error
- **Poor**: > 2.0 pixel error

---

### 5. **lab5.4_undistortion.ipynb** - Lens Distortion Correction

**Purpose**: Apply calibration results to correct lens distortion in images.

**Distortion Types**:
- **Radial Distortion**: Barrel/pincushion effects
- **Tangential Distortion**: Lens misalignment effects

**Correction Process**:
```python
# Load calibration data
with np.load('calibration.npz') as data:
    mtx, dist = data['mtx'], data['dist']

# Undistort image
undistorted = cv2.undistort(image, mtx, dist, None, mtx)
```

**Applications**:
- Photography correction
- Measurement accuracy
- AR/VR applications
- Scientific imaging

---

### 6. **lab5.5_main_ar.py** - Augmented Reality Application

**Purpose**: Real-time AR application using camera calibration results.

#### **AR Pipeline**

**Step 1: Marker Detection**
```python
# Detect ArUco markers
corners, ids, _ = aruco_detector.detectMarkers(gray)
```

**Step 2: Pose Estimation**
```python
# Estimate marker pose in 3D space
rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
    corners, marker_size, camera_matrix, dist_coeffs
)
```

**Step 3: 3D Object Projection**
```python
# Define 3D cube vertices
obj_pts = np.float32([
    [0,0,0], [axis_len,0,0], [axis_len,axis_len,0], [0,axis_len,0],
    [0,0,-axis_len], [axis_len,0,-axis_len], 
    [axis_len,axis_len,-axis_len], [0,axis_len,-axis_len]
])

# Project to 2D image coordinates
img_pts, _ = cv2.projectPoints(obj_pts, rvecs[0], tvecs[0], mtx, dist)
```

**Step 4: 3D Rendering**
```python
# Draw filled cube faces with different colors
for idx, face in enumerate(faces):
    cv2.fillConvexPoly(frame, img_pts[face], face_colors[idx])
    
# Draw wireframe edges
for face in faces:
    cv2.polylines(frame, [img_pts[face]], True, (0,0,0), 2)
```

#### **AR Features**

- **Real-time marker tracking**
- **3D cube rendering**
- **Color-coded faces**
- **Wireframe overlay**
- **Calibration-based accuracy**

---

## File Dependencies

```
Lab 05 Workflow:
1. lab5.0_gen_chessboard.py → A4_Chessboard_9x6.png
2. Print chessboard → Physical calibration target
3. lab5.3_calibrate_camera.py → calibration.npz
4. lab5.4_undistortion.ipynb ← calibration.npz
5. lab5.5_main_ar.py ← calibration.npz
```

**Generated Files**:
- `A4_Chessboard_9x6.png`: Calibration pattern
- `calibration.npz`: Camera parameters
- `transformation_sample.jpg`: Downloaded sample image

---

## Mathematical Foundations

### Camera Calibration Mathematics

**Pinhole Camera Equation**:
```
s * [u v 1]^T = K * [R|t] * [X Y Z 1]^T
```

Where:
- `K`: Intrinsic matrix (3×3)
- `[R|t]`: Extrinsic matrix (3×4)
- `(X,Y,Z)`: 3D world coordinates
- `(u,v)`: 2D image coordinates
- `s`: Scale factor

**Intrinsic Matrix**:
```
K = [fx  0  cx]
    [0  fy cy]
    [0   0  1]
```

**Distortion Model**:
```
x_corrected = x * (1 + k1*r² + k2*r⁴ + k3*r⁶) + 2*p1*x*y + p2*(r² + 2*x²)
y_corrected = y * (1 + k1*r² + k2*r⁴ + k3*r⁶) + p1*(r² + 2*y²) + 2*p2*x*y
```

### Transformation Mathematics

**2D Transformation Matrix (Affine)**:
```
[x']   [a  b  tx] [x]
[y'] = [c  d  ty] [y]
[1 ]   [0  0  1 ] [1]
```

**Rotation Matrix**:
```
R = [cos(θ)  -sin(θ)]
    [sin(θ)   cos(θ)]
```

**Similarity Transformation**:
```
T = [s*cos(θ)  -s*sin(θ)  tx]
    [s*sin(θ)   s*cos(θ)  ty]
```

---

## Common Issues & Solutions

### Calibration Problems

**Issue**: High re-projection error
**Solutions**:
- Ensure chessboard is perfectly flat
- Capture images from various angles/distances
- Use better lighting conditions
- Check chessboard corner detection accuracy

**Issue**: "Calibration failed" error
**Solutions**:
- Capture more images (20+ recommended)
- Ensure chessboard corners are detected in all images
- Vary chessboard positions significantly
- Check camera focus

### AR Application Issues

**Issue**: No markers detected
**Solutions**:
- Ensure proper lighting
- Use high-contrast markers
- Check marker size configuration
- Verify camera calibration quality

**Issue**: Jittery 3D objects
**Solutions**:
- Improve calibration accuracy
- Use marker size filtering
- Implement pose smoothing
- Increase marker size

### Transformation Visualizer Issues

**Issue**: Trackbar values don't match expected ranges
**Solutions**:
- Check offset calculations in value conversion
- Verify trackbar range computation
- Ensure default positions are correct

---

## Extended Applications

### Real-World Uses

1. **Robotics**: Camera-based navigation and manipulation
2. **Autonomous Vehicles**: Lane detection and obstacle avoidance
3. **Medical Imaging**: Surgical navigation and measurement
4. **Industrial Inspection**: Quality control and metrology
5. **Entertainment**: AR games and virtual try-on applications
6. **Architecture**: 3D modeling and visualization

### Advanced Topics

1. **Stereo Calibration**: Multi-camera systems
2. **Fisheye Cameras**: Specialized distortion models
3. **Camera-Projector Systems**: Structured light applications
4. **Online Calibration**: Real-time parameter estimation
5. **Bundle Adjustment**: Global optimization techniques

---

## Conclusion

Lab 05 provides a comprehensive introduction to camera calibration and its applications in computer vision. The combination of theoretical understanding, hands-on implementation, and real-time applications gives students practical experience with fundamental CV concepts that form the basis for advanced topics like SLAM, 3D reconstruction, and augmented reality systems.

The lab's progressive structure - from basic transformations to full AR applications - ensures students develop both mathematical understanding and practical implementation skills essential for computer vision development.
