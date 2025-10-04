# Lab 2: Image Sculpting - Quick Reference

## Overview
This lab covers histogram-based image enhancement and filtering techniques to improve image quality and extract features.

---

## Part A: Histogram Analysis & Equalization

### 1. **Histogram Visualization**
**What it does:** Plots the distribution of pixel intensities (0-255) in an image.

**Why use it:** 
- Diagnose exposure problems (under/over-exposed)
- Assess contrast quality
- Understand intensity distribution

**Key insights:**
- Left-skewed → underexposed/dark
- Right-skewed → overexposed/bright  
- Narrow spike → low contrast
- Wide spread → high contrast

---

### 2. **Global Histogram Equalization**
**What it does:** Redistributes pixel intensities to use the full 0-255 range uniformly.

**Why use it:**
- Enhance contrast in low-contrast images
- Reveal hidden details in dark/dim scenes
- Improve visibility of features

**When it helps:**
✅ Low contrast images
✅ Underexposed photos
✅ Dim lighting conditions

**When it hurts:**
❌ Amplifies noise in flat regions
❌ Creates unnatural artifacts/halos
❌ Over-enhances already good images
❌ Produces harsh, unrealistic textures

---

### 3. **CLAHE (Contrast Limited Adaptive Histogram Equalization)**
**What it does:** Applies histogram equalization locally to small tiles, limiting contrast enhancement to avoid noise amplification.

**Why use it:**
- Better than global equalization for non-uniform lighting
- Reduces noise amplification
- Preserves local details while enhancing contrast

**Key parameter - clipLimit:**
- **clipLimit = 1.0:** Conservative, minimal artifacts, natural appearance
- **clipLimit = 2.0:** Good balance, moderate enhancement (recommended default)
- **clipLimit = 8.0:** Aggressive enhancement, visible artifacts, possible "patchy" look

**Trade-off:** Higher clipLimit → stronger contrast BUT more artifacts

---

## Part B: Convolution from Scratch

### **2D Convolution**
**What it does:** Slides a kernel (small matrix) over an image, computing weighted sums at each position.

**Why use it:**
- Foundation of most image filtering operations
- Enables custom filter design
- Understanding of how filters work internally

**Process:**
1. Pad image to maintain size
2. Flip kernel (for true convolution)
3. Slide kernel over image
4. Multiply & sum at each position
5. Clip values to [0, 255]

---

### **Common Kernels**

#### 1. **Box Filter (Averaging/Blurring)**
```
[1/9  1/9  1/9]
[1/9  1/9  1/9]
[1/9  1/9  1/9]
```
- **Type:** Low-pass filter
- **Effect:** Smooths image, reduces noise, blurs edges
- **Use case:** Noise reduction, preprocessing

#### 2. **Sharpening Filter**
```
[ 0  -1   0]
[-1   5  -1]
[ 0  -1   0]
```
- **Type:** High-boost filter
- **Effect:** Emphasizes edges and fine details
- **Use case:** Enhance blurry images, improve clarity

#### 3. **Sobel Filter (Edge Detection)**
**Vertical edges (Sobel X):**
```
[-1  0  1]
[-2  0  2]
[-1  0  1]
```
**Horizontal edges (Sobel Y):**
```
[-1 -2 -1]
[ 0  0  0]
[ 1  2  1]
```
- **Type:** Derivative filter (gradient)
- **Effect:** Detects edges by finding intensity changes
- **Use case:** Edge detection, feature extraction

---

## Part C: OpenCV Filtering Functions

### **1. Averaging Filter**
**Function:** `cv2.blur(image, (ksize, ksize))`

**What it does:** Simple mean of all pixels in kernel area

**Why use it:** 
- Fast, simple noise reduction
- Uniform smoothing

**Downside:** Blurs edges significantly

---

### **2. Gaussian Blur**
**Function:** `cv2.GaussianBlur(image, (ksize, ksize), sigmaX)`

**What it does:** Weighted average using Gaussian distribution (center pixels weighted more)

**Why use it:**
- Better edge preservation than averaging
- Natural-looking blur
- Separable (efficient computation)
- Remove Gaussian noise effectively

**Parameters:**
- `ksize`: Spatial extent (must be odd)
- `sigmaX`: Controls blur strength (larger σ = more blur)

**Best for:** Gaussian noise removal, pre-processing

---

### **3. Median Filter**
**Function:** `cv2.medianBlur(image, ksize)`

**What it does:** Replaces center pixel with median of all pixels in kernel

**Why use it:**
- **Excellent for salt-and-pepper noise**
- Preserves edges better than averaging
- Non-linear (can't be decomposed)

**Key advantage:** Output is always an actual pixel value (not averaged)

**Best for:** Salt-and-pepper noise removal

---

### **4. Bilateral Filter**
**Function:** `cv2.bilateralFilter(image, d, sigmaColor, sigmaSpace)`

**What it does:** Edge-preserving smoothing - considers both spatial proximity AND intensity similarity

**Why use it:**
- Reduces noise while preserving sharp edges
- Best quality but slower
- Considers both location and color/intensity

**Parameters:**
- `d`: Neighborhood diameter
- `sigmaColor`: Filter in color space
- `sigmaSpace`: Filter in coordinate space

**Best for:** High-quality denoising with edge preservation

---

## Noise Types & Best Filters

### **Gaussian Noise** (random high-frequency variations)
**Best filter:** Gaussian blur
- Low-pass filters reduce high-frequency noise
- Bilateral also works well with edge preservation

### **Salt-and-Pepper Noise** (random black/white pixels)
**Best filter:** Median filter
- Replaces outliers with median value
- Non-linear property handles extreme values

---

## Key Takeaways

1. **Histograms** diagnose exposure/contrast problems
2. **Global equalization** enhances contrast but can amplify noise
3. **CLAHE** provides adaptive enhancement with noise control
4. **Convolution** is the foundation of filtering operations
5. **Different filters** solve different problems:
   - Gaussian → Gaussian noise
   - Median → Salt-and-pepper noise
   - Bilateral → Quality denoising + edge preservation
6. **Trade-offs exist:** Smoothing vs. detail, speed vs. quality

---

## Quick Decision Tree

**Need to enhance contrast?**
- Low contrast → Global equalization or CLAHE
- Non-uniform lighting → CLAHE (clipLimit ≈ 2.0)

**Need to remove noise?**
- Gaussian noise → Gaussian blur or bilateral
- Salt-and-pepper → Median filter
- Want edge preservation → Bilateral filter

**Need to detect features?**
- Edges → Sobel/Gradient filters
- Enhance details → Sharpening filter
- Smooth before processing → Gaussian blur
