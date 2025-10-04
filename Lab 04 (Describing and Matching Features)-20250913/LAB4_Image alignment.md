# Lab 4: Image Alignment with SIFT - Quick Reference

## Overview
Align and register images using SIFT feature detection, matching, and homography estimation.

---

## What This Lab Does
Takes two images (reference + distorted/scanned) and aligns them using feature matching.

### What is SIFT?
**Scale-Invariant Feature Transform** - Detects and describes distinctive keypoints that are:
- ✅ Scale invariant (works at different zoom levels)
- ✅ Rotation invariant (works at any angle)
- ✅ Partially illumination invariant
- ✅ Robust to viewpoint changes

### How SIFT Works:
1. **Scale-space extrema detection** → Find potential keypoints at different scales
2. **Keypoint localization** → Refine positions, eliminate weak points
3. **Orientation assignment** → Assign dominant direction to each keypoint
4. **Descriptor generation** → Create 128-dimensional feature vector

---

## 1. Detect Keypoints

### Code:
```python
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
sift = cv2.SIFT_create()
keypoints, descriptors = sift.detectAndCompute(gray, None)
```

### What it does:
- Finds distinctive points (corners, blobs, edges)
- Each keypoint has:
  - **Position**: `(x, y)` coordinates
  - **Scale**: `size` (diameter of feature)
  - **Orientation**: `angle` (dominant direction)
  - **Descriptor**: 128-dim vector describing local appearance

### Keypoint Properties:
```python
keypoint.pt          # (x, y) position
keypoint.size        # Scale/diameter
keypoint.angle       # Orientation in degrees
keypoint.response    # Strength of detection
```

### Descriptor:
- 128-dimensional feature vector
- Histogram of gradient orientations
- Captures local image structure
- Used for matching between images

---

## 2. Match Features Between Images

### BFMatcher (Brute Force Matcher)

**What it does:**
Compares every descriptor in image 1 with every descriptor in image 2 to find best matches.

### Code:
```python
bf = cv2.BFMatcher()
matches = bf.knnMatch(descriptors1, descriptors2, k=2)
```

### Parameters:
- **k=2**: Returns 2 best matches for each descriptor
- Used for Lowe's ratio test

---

## 3. Lowe's Ratio Test

### What it does:
Filters out ambiguous/unreliable matches.

### Code:
```python
good_matches = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:  # Ratio threshold
        good_matches.append([m])
```

### How it works:
- `m` = best match (smallest distance)
- `n` = second-best match
- If best match is **significantly better** than second-best → reliable match
- Typical threshold: **0.5-0.8** (lower = stricter)

### Why it helps:
- Removes false matches
- Keeps only distinctive matches
- Improves robustness

---

## 4. Homography Estimation

### What is Homography?
A **3×3 matrix** that describes perspective transformation between two planes.

**Formula:**
```
p2 = H × p1

where:
p1 = point in image 1 (homogeneous coordinates)
p2 = corresponding point in image 2
H = homography matrix
```

### Code:
```python
# Extract matched point coordinates
points1 = np.array([kp1[m.queryIdx].pt for m in good_matches])
points2 = np.array([kp2[m.trainIdx].pt for m in good_matches])

# Find homography using RANSAC
H, mask = cv2.findHomography(points2, points1, cv2.RANSAC)
```

### RANSAC (RANdom SAmple Consensus):
- Iteratively fits homography to random subsets
- Identifies **inliers** (good matches) vs **outliers** (bad matches)
- Returns best fit homography
- **Robust** to noise and outliers

### Homogeneous Coordinates:
```python
# Convert 2D point to homogeneous (add 1)
p_homo = np.append([x, y], 1)  # [x, y, 1]

# Transform using homography
p_transformed = H @ p_homo

# Convert back to 2D (divide by last component)
p_2d = p_transformed[:2] / p_transformed[2]
```

---

## 5. Image Warping

### warpPerspective

**What it does:**
Applies perspective transformation to align one image to another.

### Code:
```python
height, width = reference_image.shape[:2]
warped = cv2.warpPerspective(source_image, H, (width, height))
```

### Parameters:
- **source_image**: Image to transform
- **H**: Homography matrix (3×3)
- **(width, height)**: Output image size

### Use cases:
- Document scanning (correct perspective distortion)
- Image alignment
- Panorama stitching
- Augmented reality overlays

---

## Complete Pipeline

```python
# 1. Load images
img1 = cv2.imread('reference.jpg')
img2 = cv2.imread('scanned.jpg')

# 2. Convert to grayscale
gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

# 3. Detect SIFT features
sift = cv2.SIFT_create()
kp1, desc1 = sift.detectAndCompute(gray1, None)
kp2, desc2 = sift.detectAndCompute(gray2, None)

# 4. Match features
bf = cv2.BFMatcher()
matches = bf.knnMatch(desc1, desc2, k=2)

# 5. Apply ratio test
good = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good.append(m)

# 6. Extract point coordinates
pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

# 7. Find homography with RANSAC
H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC)

# 8. Warp image to align
h, w = img1.shape[:2]
aligned = cv2.warpPerspective(img2, H, (w, h))
```

---

## Key Terms

- **Keypoint**: Distinctive location (corner, blob)
- **Descriptor**: 128-dim vector describing keypoint
- **Match**: Pair of similar descriptors
- **queryIdx**: Index in first image
- **trainIdx**: Index in second image
- **Homography**: 3×3 transformation matrix
- **Inliers**: Good matches that fit model
- **Outliers**: Bad matches rejected by RANSAC

---

## Quick Tips

✅ Always convert to grayscale first  
✅ Use ratio test threshold 0.75 (typical)  
✅ Need minimum 4 matches for homography  
✅ More matches = better robustness  
✅ Always use RANSAC with real data  
✅ Check inlier ratio for quality  

---

## Key Takeaways

1. **SIFT** = robust feature detector (scale + rotation invariant)
2. **Descriptors** = 128-dim vectors describing local appearance
3. **Ratio test** = filters ambiguous matches (0.75 typical)
4. **Homography** = 3×3 matrix for perspective transformation
5. **RANSAC** = robust estimation rejecting outliers
6. **warpPerspective** = applies transformation to align images
7. **Minimum 4 points** needed for perspective transform
8. **Order matters** when defining corner coordinates
9. Always use **grayscale** for feature detection
10. More **good matches** → more robust alignment
