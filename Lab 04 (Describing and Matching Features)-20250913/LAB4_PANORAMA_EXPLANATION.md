# Lab 4: Panorama Stitching - Quick Reference

## Overview
Combine multiple images into seamless panoramas using feature matching and sequential warping.

---

## What This Lab Does
- Detect features across multiple images
- Match features between overlapping images
- Compute homographies for alignment
- Warp and blend images sequentially
- Create wide-angle panoramic views

---

## 1. Panorama Stitching Workflow

### Sequential Approach:
```
Image 1 → Match → Image 2 → Compute Homography → Warp Image 2 to Image 1
Combined → Match → Image 3 → Compute Homography → Warp Image 3 to Combined
...continue for all images
```

### Key Idea:
Build panorama **incrementally** - add one image at a time to growing canvas.

---

## 2. Feature Detection & Matching

### Code:
```python
import cv2
import numpy as np

# Initialize SIFT detector
sift = cv2.SIFT_create()

# Detect keypoints and compute descriptors
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

# Match features using BFMatcher
bf = cv2.BFMatcher()
matches = bf.knnMatch(des1, des2, k=2)

# Apply Lowe's ratio test
good_matches = []
for m, n in matches:
    if m.distance < 0.75 * n.distance:
        good_matches.append(m)

print(f"Good matches: {len(good_matches)}")
```

---

## 3. Homography Estimation

### What it does:
Finds transformation to align one image with another.

### Code:
```python
# Extract matching point coordinates
src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

# Compute homography with RANSAC
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# Count inliers
inliers = mask.sum()
print(f"Inliers: {inliers}/{len(good_matches)}")
```

### RANSAC Parameters:
- **Method**: `cv2.RANSAC` - robust to outliers
- **Threshold**: `5.0` pixels - max reprojection error for inliers
- **Confidence**: Default 0.999 - probability of finding good model

---

## 4. Sequential Warping

### Approach 1: Warp New Image to Canvas

```python
def stitch_images(img1, img2):
    # Detect and match features
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)
    
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)
    
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    
    # Get homography
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    
    # Warp img2 to align with img1
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    
    # Calculate output size
    corners = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32)
    corners_transformed = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), H)
    
    # Find bounding box
    all_corners = np.concatenate([corners_transformed, 
                                  np.array([[[0, 0]], [[w1, 0]], 
                                           [[w1, h1]], [[0, h1]]], dtype=np.float32)])
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)
    
    # Adjust homography for translation
    translation = np.array([[1, 0, -x_min],
                            [0, 1, -y_min],
                            [0, 0, 1]])
    H_adjusted = translation @ H
    
    # Warp and blend
    output_size = (x_max - x_min, y_max - y_min)
    warped = cv2.warpPerspective(img2, H_adjusted, output_size)
    warped[-y_min:-y_min+h1, -x_min:-x_min+w1] = img1
    
    return warped

# Stitch multiple images
result = images[0]
for img in images[1:]:
    result = stitch_images(result, img)
```

---

## 5. Using OpenCV Stitcher (Easy Mode)

### Code:
```python
import cv2
import glob

# Load images
image_paths = sorted(glob.glob('assets/panorama/*.jpg'))
images = [cv2.imread(path) for path in image_paths]

# Create stitcher object
stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)

# Stitch images
status, panorama = stitcher.stitch(images)

if status == cv2.Stitcher_OK:
    cv2.imwrite('panorama_result.jpg', panorama)
    print("Panorama created successfully!")
else:
    print(f"Stitching failed with error code: {status}")
```

### Status Codes:
- `cv2.Stitcher_OK` (0) - Success
- `cv2.Stitcher_ERR_NEED_MORE_IMGS` (1) - Not enough images
- `cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL` (2) - Homography computation failed
- `cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL` (3) - Camera parameter adjustment failed

---

## 6. Complete Manual Pipeline

```python
import cv2
import numpy as np
from matplotlib import pyplot as plt

# Load images
img1 = cv2.imread('assets/panorama/scene1.jpg')
img2 = cv2.imread('assets/panorama/scene2.jpg')
img3 = cv2.imread('assets/panorama/scene3.jpg')

# Convert to grayscale for feature detection
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
gray3 = cv2.cvtColor(img3, cv2.COLOR_BGR2GRAY)

# Detect features
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)
kp3, des3 = sift.detectAndCompute(gray3, None)

# Match img1 and img2
bf = cv2.BFMatcher()
matches_12 = bf.knnMatch(des1, des2, k=2)
good_12 = [m for m, n in matches_12 if m.distance < 0.75 * n.distance]

# Compute homography img2 -> img1
src_pts = np.float32([kp1[m.queryIdx].pt for m in good_12]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_12]).reshape(-1, 1, 2)
H_12, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

# Warp img2 to img1's coordinate system
h1, w1 = img1.shape[:2]
h2, w2 = img2.shape[:2]

# Calculate output size
corners2 = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32).reshape(-1, 1, 2)
corners2_warped = cv2.perspectiveTransform(corners2, H_12)

all_corners = np.concatenate([corners2_warped,
                              np.array([[[0, 0]], [[w1, 0]], [[w1, h1]], [[0, h1]]], 
                                      dtype=np.float32)])
[x_min, y_min] = np.int32(all_corners.min(axis=0).ravel())
[x_max, y_max] = np.int32(all_corners.max(axis=0).ravel())

# Translation matrix
translation = np.array([[1, 0, -x_min],
                        [0, 1, -y_min],
                        [0, 0, 1]])
H_adjusted = translation @ H_12

# Warp and blend
output_size = (x_max - x_min, y_max - y_min)
panorama_12 = cv2.warpPerspective(img2, H_adjusted, output_size)
panorama_12[-y_min:-y_min+h1, -x_min:-x_min+w1] = img1

# Repeat for img3
# (match panorama_12 with img3, compute new homography, warp img3, blend)

# Display
plt.figure(figsize=(20, 10))
plt.imshow(cv2.cvtColor(panorama_12, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title('Panorama Result')
plt.show()
```

---

## Key Concepts

- **Feature Matching**: Find corresponding points across images
- **Homography**: 3×3 transformation matrix for planar surfaces
- **RANSAC**: Robust method that ignores outlier matches
- **Sequential Stitching**: Build panorama one image at a time
- **Bounding Box**: Calculate output size to fit all warped images
- **Translation Adjustment**: Shift coordinates to positive space
- **Blending**: Combine overlapping regions seamlessly

---

## Best Practices

✅ **Image order matters** - stitch adjacent images first  
✅ **Overlap required** - 30-50% overlap between images  
✅ **Consistent lighting** - avoid drastic exposure changes  
✅ **Fixed focal length** - don't zoom between shots  
✅ **Level horizon** - keep camera rotation minimal  
✅ **Feature-rich scenes** - plain walls fail to stitch  
✅ **Center reference** - start from middle image outward  
✅ **Test with 2 images** - verify pipeline before adding more  

---

## Common Issues

**Stitching fails?**
- Not enough feature matches (< 10-20 good matches)
- Insufficient overlap between images
- Extreme lighting or color differences
- Moving objects in scene
- Too much perspective change

**Visible seams?**
- Use multi-band blending (OpenCV Stitcher does this)
- Ensure overlap region is consistent
- Avoid parallax (keep camera at same position)

**Distorted results?**
- Images not planar (panorama assumes flat projection)
- Large focal length changes between shots
- Excessive rotation or translation

**Memory errors?**
- Output canvas too large - resize images first
- Too many high-res images - reduce resolution

---

## Quick Tips

💡 Take panorama photos by **rotating** camera (not translating)  
💡 Keep camera **level** - tilting causes distortion  
💡 Use **tripod** for best results  
💡 **Overlap 30-50%** between consecutive images  
💡 Shoot in **manual mode** - consistent exposure/white balance  
💡 **Avoid moving objects** - they create ghosting  
💡 Start with **OpenCV Stitcher** - only go manual if needed  
💡 **Resize large images** before stitching to save memory  

---

## File Paths in This Lab

```python
# Panorama images location
image_paths = sorted(glob.glob('assets/panorama/*.jpg'))

# Individual files
'assets/panorama/scene1.jpg'
'assets/panorama/scene2.jpg'
'assets/panorama/scene3.jpg'
# ... up to scene8.jpg
```

**Note**: Original code had `./panorama/`, corrected to `./assets/panorama/`

---

## Key Takeaways

1. **SIFT + BFMatcher** for robust feature matching
2. **Lowe's ratio test** (0.75) filters good matches
3. **RANSAC** handles outliers during homography estimation
4. **Sequential stitching** builds panorama incrementally
5. **Bounding box calculation** ensures all content fits
6. **Translation adjustment** shifts coordinates to positive space
7. **OpenCV Stitcher** handles blending and exposure compensation automatically
8. **Overlap requirement**: 30-50% between adjacent images
9. **Best for**: Planar scenes, consistent lighting, no moving objects
10. Manual pipeline gives control; Stitcher is easier and often better

---

## When to Use Manual vs Stitcher

### Use Manual Pipeline:
- Educational purposes (understand algorithm)
- Need precise control over parameters
- Custom blending strategies
- Debugging stitching failures

### Use OpenCV Stitcher:
- Quick results needed
- Automatic exposure compensation desired
- Multi-band blending required
- Production applications
- Limited time/expertise

**Recommendation**: Start with Stitcher, go manual only if necessary.
