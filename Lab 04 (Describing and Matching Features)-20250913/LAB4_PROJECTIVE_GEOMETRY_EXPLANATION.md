# Lab 4: Projective Geometry & Homography - Quick Reference

## Overview
Correct perspective distortion using corner-based transformations and image overlay techniques.

---

## What This Lab Does
- Click 4 corners on distorted images
- Transform to rectangular view (document rectification)
- Overlay warped images onto perspective scenes

---

## 1. Perspective Transform (4-Point Method)

### What it does:
Maps 4 corner points from distorted view to rectangular output.

### Code:
```python
# Define 4 corners in source (clicked from distorted image)
src_corners = np.float32([[x1, y1], [x2, y2], [x3, y3], [x4, y4]])

# Define desired output corners (rectangle)
dst_corners = np.float32([[0, 0], [width, 0], [0, height], [width, height]])

# Compute transformation matrix
M = cv2.getPerspectiveTransform(src_corners, dst_corners)

# Apply transformation
warped = cv2.warpPerspective(image, M, (width, height))
```

### Corner Order:
Usually: **Top-left, Top-right, Bottom-left, Bottom-right**  
OR: **Top-left, Top-right, Bottom-right, Bottom-left**

**Important**: Order must match between source and destination!

---

## 2. Interactive Corner Selection

### What it does:
Click on image to get coordinates for transformation.

### Code:
```python
import matplotlib
matplotlib.use('tkagg')  # Enable clickable window

def onclick(event):
    ix, iy = event.xdata, event.ydata
    if ix is not None and iy is not None:
        print(f"Clicked at: ({int(ix)}, {int(iy)})")

fig, ax = plt.subplots()
ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
cid = fig.canvas.mpl_connect('button_press_event', onclick)
plt.show(block=True)

# Disconnect when done
fig.canvas.mpl_disconnect(cid)

# Back to inline plotting
%matplotlib inline
```

### Workflow:
1. Run clicking cell
2. Click 4 corners in order
3. Copy printed coordinates
4. Paste into corner arrays
5. Run transformation

---

## 3. Horizontal Concatenation

### What it does:
Combines multiple images side-by-side with uniform height.

### Code:
```python
def hconcat_resize(img_list, interpolation=cv2.INTER_CUBIC):
    # Find minimum height
    h_min = min(img.shape[0] for img in img_list)
    
    # Resize maintaining aspect ratio
    im_list_resize = [
        cv2.resize(img, 
                   (int(img.shape[1] * h_min / img.shape[0]), h_min),
                   interpolation=interpolation)
        for img in img_list
    ]
    
    # Concatenate horizontally
    return cv2.hconcat(im_list_resize)

# Usage
combined = hconcat_resize([img1, img2, img3])
```

### Formula:
```
new_width = old_width × (new_height / old_height)
```

---

## 4. Image Overlay with Homography

### What it does:
Warp one image to fit perspective of another, then blend.

### Code:
```python
# Step 1: Define where to place warped image
corners_perspective = np.array([[150, 200], [450, 180], 
                                [480, 420], [120, 450]], dtype=np.float32)

# Step 2: Define source image corners
h, w = norm_img.shape[:2]
corners_normal = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

# Step 3: Compute homography
H, _ = cv2.findHomography(corners_normal, corners_perspective)

# Step 4: Warp image
warped = cv2.warpPerspective(norm_img, H, 
                              (persp_img.shape[1], persp_img.shape[0]))
```

---

## 5. Masking for Selective Overlay

### What it does:
Controls which pixels to replace during overlay.

### Code:
```python
# Step 1: Create white mask (all pixels visible)
overlay_mask = np.ones_like(persp_img, dtype=np.uint8) * 255

# Step 2: Fill polygon region with black (where overlay goes)
cv2.fillConvexPoly(overlay_mask, corners_perspective.astype(np.int32), 
                   (0, 0, 0))

# Step 3: Overlay warped image where mask is black
result = persp_img.copy()
result[overlay_mask == 0] = warped[overlay_mask == 0]
```

### How it works:
- **White pixels (255)** → Keep original image
- **Black pixels (0)** → Replace with warped image
- **Boolean indexing** selects specific pixels

---

## Complete Example: Document Rectification

```python
# 1. Load distorted document image
image = cv2.imread('document.jpg')

# 2. Click 4 corners (use interactive cell)
# Get coordinates from clicking

# 3. Define source corners (from clicks)
src = np.float32([[120, 150], [480, 130], [100, 540], [500, 520]])

# 4. Define destination (rectangular output)
dst = np.float32([[0, 0], [480, 0], [0, 640], [480, 640]])

# 5. Compute transformation
M = cv2.getPerspectiveTransform(src, dst)

# 6. Warp to rectangle
rectified = cv2.warpPerspective(image, M, (480, 640))

# 7. Display
plt.imshow(cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB))
plt.show()
```

---

## Complete Example: AR Overlay

```python
# 1. Load perspective scene and overlay image
persp_img = cv2.imread('desk-perspective.png')
norm_img = cv2.imread('overlay.png')

# 2. Click 4 corners on perspective image
# (where you want overlay to appear)

# 3. Define transformation
corners_persp = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], 
                         dtype=np.float32)
h, w = norm_img.shape[:2]
corners_norm = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)

H, _ = cv2.findHomography(corners_norm, corners_persp)

# 4. Warp overlay image
warped = cv2.warpPerspective(norm_img, H, 
                              (persp_img.shape[1], persp_img.shape[0]))

# 5. Create mask and blend
mask = np.ones_like(persp_img, dtype=np.uint8) * 255
cv2.fillConvexPoly(mask, corners_persp.astype(np.int32), (0, 0, 0))

result = persp_img.copy()
result[mask == 0] = warped[mask == 0]

# 6. Display
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.show()
```

---

## Key Differences

### getPerspectiveTransform vs findHomography

| Method | Input | Output | Use Case |
|--------|-------|--------|----------|
| `getPerspectiveTransform` | Exactly 4 points | 3×3 matrix | Document rectification, manual corners |
| `findHomography` | 4+ points + RANSAC | 3×3 matrix + inliers | Feature matching, noisy data |

**Rule:** Use `getPerspectiveTransform` when you manually select 4 corners.

---

## Key Terms

- **Perspective distortion**: Objects appear smaller when farther away
- **Homography**: 3×3 matrix mapping one plane to another
- **Rectification**: Correcting perspective to rectangular view
- **Warping**: Applying geometric transformation to image
- **Masking**: Controlling which pixels to modify

---

## Common Use Cases

1. **Document scanning** - Correct perspective on photos of documents
2. **Whiteboard capture** - Straighten angled whiteboard photos
3. **AR overlays** - Place virtual objects in perspective scenes
4. **Image compositing** - Blend images with correct perspective
5. **Billboard replacement** - Replace ads in perspective views

---

## Tips & Best Practices

✅ Click corners **carefully** - accuracy matters  
✅ Zoom in on image before clicking for precision  
✅ Keep **consistent corner order** (TL, TR, BR, BL)  
✅ Use `matplotlib.use('tkagg')` for clickable windows  
✅ Switch back with `%matplotlib inline` after clicking  
✅ Test with known rectangles first (chessboard, paper)  
✅ Output size should match content proportions  

---

## Troubleshooting

**Clicks not registering?**
- Check `matplotlib.use('tkagg')` is set
- Use `plt.show(block=True)`
- Try `%matplotlib widget` instead

**Distorted output?**
- Verify corner order matches
- Check destination dimensions are realistic
- Ensure source corners form proper quadrilateral

**Wrong perspective?**
- Swap corner order between source/dest
- Check if image needs rotation first
- Verify clicked points are accurate

**Overlay not aligned?**
- Reclick corners more carefully
- Check mask visualization before overlay
- Ensure homography corners match mask corners

---

## Key Takeaways

1. **4 points** minimum needed for perspective transform
2. **Corner order** must match between source and destination
3. **Click carefully** - transformation quality depends on accuracy
4. `getPerspectiveTransform` for manual corners, `findHomography` for features
5. **Masking** enables selective image blending
6. **Homography** works for planar surfaces only
7. Test with simple rectangles before complex scenes
