# Lab 4: Image Alignment - Step-by-Step Explanation

## Overview
This lab teaches you how to align two images using **feature matching** and **homography**. Perfect for correcting scanned documents or aligning photos taken from different angles.

---

## Step 1: Load Images and Libraries

```python
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# Load images
im1 = cv.imread('reference.jpg')  # Reference image
im2 = cv.imread('scanned.jpg')    # Image to align
```

**What's happening:**
- Load the reference image (perfect/ideal version)
- Load the scanned/distorted image that needs alignment
- Convert from BGR to RGB for proper display

---

## Step 2: Find Keypoints with SIFT

```python
# Convert to grayscale
gray1 = cv.cvtColor(im1, cv.COLOR_RGB2GRAY)
gray2 = cv.cvtColor(im2, cv.COLOR_RGB2GRAY)

# Create SIFT detector
sift = cv.SIFT_create()

# Find keypoints and descriptors
keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
```

**What SIFT does:**
- **S**cale-**I**nvariant **F**eature **T**ransform
- Finds distinctive points (corners, edges, blobs) in images
- Works even if image is rotated, scaled, or slightly changed in lighting
- Each keypoint has:
  - **Location**: (x, y) coordinates
  - **Size**: How big the feature is
  - **Angle**: Dominant orientation
  - **Descriptor**: 128 numbers describing the local area

**Why grayscale?** SIFT works on intensity patterns, not colors.

---

## Step 3: Match Features Between Images

```python
# Create matcher
bf = cv.BFMatcher()

# Find 2 best matches for each descriptor
matches = bf.knnMatch(descriptors1, descriptors2, k=2)

# Apply Lowe's ratio test
good_matches = []
for m, n in matches:
    if m.distance < 0.50 * n.distance:  # Only keep distinctive matches
        good_matches.append([m])
```

**Brute Force Matcher:**
- Compares every feature in image 1 with every feature in image 2
- Finds the best match based on descriptor similarity

**Lowe's Ratio Test:**
- `m` = best match, `n` = second best match
- If best match is **much better** than second best → it's reliable
- Threshold 0.50 = strict, 0.75 = lenient
- **Purpose**: Remove ambiguous/false matches

---

## Step 4: Find Homography

```python
# Extract coordinates of good matches
points1 = np.zeros((len(good), 2), dtype=np.float32)
points2 = np.zeros((len(good), 2), dtype=np.float32)

for i, match in enumerate(good):
    points1[i, :] = keypoints1[match[0].queryIdx].pt  # Reference image
    points2[i, :] = keypoints2[match[0].trainIdx].pt  # Scanned image

# Find homography using RANSAC
h, mask = cv.findHomography(points2, points1, cv.RANSAC)
```

**Homography (H):**
- A 3×3 matrix that describes how to transform one image to match another
- Maps points from scanned image to reference image coordinates
- **Formula**: `point_ref = H × point_scan`

**RANSAC:**
- **RAN**dom **SA**mple **C**onsensus
- Tries different combinations of matches to find the best transformation
- Automatically removes bad matches (outliers)
- More robust than using all matches

---

## Step 5: Warp Image

```python
# Get dimensions of reference image
height, width, channels = im1.shape

# Apply transformation
im2_warped = cv.warpPerspective(im2, h, (width, height))
```

**warpPerspective:**
- Takes the scanned image and "stretches" it to match the reference
- Uses the homography matrix H to do the transformation
- Result: Aligned image that should match the reference perspective

---

## Key Concepts Simplified

### 🔍 **SIFT Features**
Think of them as "landmarks" in your image - distinctive points that can be reliably found even if the image is rotated or scaled.

### 🔗 **Feature Matching**
Like matching puzzle pieces - finding which landmarks in image 1 correspond to landmarks in image 2.

### 📐 **Homography**
A mathematical recipe that says "if you see point A in the scanned image, it should be at point B in the aligned version."

### 🎯 **RANSAC**
A smart way to ignore bad matches and focus only on the reliable ones when calculating the transformation.

---

## Real-World Applications

- **Document Scanning**: Fix perspective distortion in phone-scanned documents
- **Photo Alignment**: Align photos taken from slightly different angles
- **Augmented Reality**: Overlay digital content on real-world surfaces
- **Panorama Stitching**: Combine multiple photos into one wide image

---

## Common Issues & Tips

❌ **Too few matches**: Use lower ratio test threshold (0.75 instead of 0.50)  
❌ **Poor alignment**: Check if images have enough overlapping content  
❌ **Distorted result**: Ensure reference image is the "good" one  
✅ **Best results**: Use images with rich textures and distinctive features  
✅ **Minimum requirement**: Need at least 4 good matches for homography