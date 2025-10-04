# Lab 6: KNN and Linear Classifier - Easy Explanation

## Overview
This lab introduces two fundamental machine learning algorithms:
1. **K-Nearest Neighbors (KNN)** - A simple "lazy learning" algorithm
2. **Linear Classifier (Perceptron)** - A basic neural network building block

Perfect for understanding how machines can learn to classify data!

---

## Part 1: Understanding the Data

### Synthetic Data
```python
X_syn, y_syn = make_classification(n_samples=200, n_features=2, n_classes=2)
```

**What this does:**
- Creates 200 fake data points with 2 features (x, y coordinates)
- Each point belongs to one of 2 classes (red or blue dots)
- Perfect for visualizing how algorithms work!

### CIFAR-10 Data
```python
cifar_train = datasets.CIFAR10('./data', train=True, download=True)
```

**What this is:**
- Real-world dataset with 60,000 tiny images (32×32 pixels)
- 10 categories: plane, car, bird, cat, deer, dog, frog, horse, ship, truck
- Much harder than synthetic data!

---

## Part 2: K-Nearest Neighbors (KNN)

### 🤔 What is KNN?
Imagine you're new in town and want to know if a neighborhood is safe. You ask the **K closest neighbors** and go with the majority opinion.

KNN does the same thing:
1. **Find the K closest training examples** to your new data point
2. **Count their labels** (what class they belong to)
3. **Predict the most common label** among those neighbors

### 🔍 How Distance Works
```python
distances = [distance.euclidean(x, x_train) for x_train in self.X_train]
```

**Euclidean Distance** = straight-line distance between two points
- Like measuring with a ruler on a map
- Formula: √[(x₁-x₂)² + (y₁-y₂)²]

### 📊 The Algorithm Step-by-Step

```python
class CustomKNNClassifierCPU():
    def __init__(self, k=3):
        self.k = k  # How many neighbors to ask
    
    def fit(self, X_train, y_train):
        # Just store the training data (lazy learning!)
        self.X_train = X_train
        self.y_train = y_train
    
    def predict(self, X_test):
        for each test point:
            1. Calculate distance to all training points
            2. Find K closest neighbors
            3. Count their labels
            4. Predict most common label
```

### 🎯 Choosing K
- **K=1**: Very sensitive to noise, can be jumpy
- **K=3**: Good balance for small datasets
- **K=large**: Smoother but might miss local patterns
- **Rule of thumb**: Try odd numbers to avoid ties

### 🚀 GPU vs CPU Implementation
```python
# CPU: Loops through each test point (slow)
for x in X_test:
    distances = [euclidean(x, x_train) for x_train in X_train]

# GPU: Processes all at once (fast!)
dists = torch.cdist(X_test, X_train)  # All distances at once!
```

---

## Part 3: Linear Classifier (Perceptron)

### 🧠 What is a Perceptron?
Think of it as a simple decision-maker that draws a **straight line** to separate classes.

**Real-world analogy:** A bouncer at a club who decides "let in" or "don't let in" based on a simple rule:
- If `(age × 0.5) + (dress_code × 0.3) + bias > threshold` → Let in
- Otherwise → Don't let in

### 📐 The Math Behind It

**Step 1: Linear Combination**
```
output = (feature1 × weight1) + (feature2 × weight2) + bias
```

**Step 2: Decision**
```
if output > 0: predict class 1
if output ≤ 0: predict class 0
```

### 🎯 How It Learns

```python
# When prediction is wrong, adjust weights:
if prediction != true_label:
    weights += learning_rate × true_label × features
    bias += learning_rate × true_label
```

**What this means:**
- If we predicted too low → increase weights for positive features
- If we predicted too high → decrease weights for positive features
- **Learning rate** controls how big steps we take

### 🔄 Training Process

```python
for epoch in range(1000):  # Repeat many times
    for each training example:
        1. Make prediction
        2. Check if correct
        3. If wrong, update weights
        4. Move to next example
```

### 🎨 Decision Boundary
The perceptron learns a **straight line** that best separates the classes:
- Everything on one side = Class 0
- Everything on other side = Class 1
- Works great when data is **linearly separable**

---

## Part 4: Key Differences

| Aspect | KNN | Linear Classifier |
|--------|-----|------------------|
| **Learning** | Lazy (no training) | Eager (learns weights) |
| **Decision Boundary** | Complex, flexible | Simple straight line |
| **Memory** | Stores all training data | Just stores weights |
| **Prediction Speed** | Slow (calculates all distances) | Fast (just one calculation) |
| **Works Best For** | Complex, non-linear patterns | Linearly separable data |

---

## Part 5: Real-World Applications

### KNN Applications:
- **Recommendation systems** (find similar users/products)
- **Image recognition** (find similar images)
- **Medical diagnosis** (find patients with similar symptoms)

### Linear Classifier Applications:
- **Email spam detection** (spam vs not spam)
- **Sentiment analysis** (positive vs negative reviews)
- **Building block** for neural networks

---

## Part 6: Common Pitfalls & Tips

### KNN Pitfalls:
❌ **Curse of dimensionality**: KNN struggles with too many features  
❌ **Sensitive to scale**: Always normalize your features!  
❌ **Slow on large datasets**: Consider using approximate methods  

### KNN Tips:
✅ **Start with K=3 or K=5**  
✅ **Use cross-validation** to find best K  
✅ **Normalize features** (StandardScaler)  

### Linear Classifier Pitfalls:
❌ **Only works for linearly separable data**  
❌ **Sensitive to learning rate**: Too high = overshooting, too low = slow  
❌ **Can get stuck** if data isn't linearly separable  

### Linear Classifier Tips:
✅ **Standardize your data** first  
✅ **Try different learning rates** (0.001, 0.01, 0.1)  
✅ **Plot decision boundary** to visualize  

---

## Part 7: Take-Home Experiments

### 1. Learning Rate Experiment
```python
learning_rates = [0.001, 0.01, 0.1, 1.0]
for lr in learning_rates:
    perceptron = CustomPerceptron(learning_rate=lr)
    # Train and compare accuracies
```

### 2. K Value Experiment
```python
k_values = [1, 3, 5, 7, 9, 15]
for k in k_values:
    knn = CustomKNNClassifier(k=k)
    # Train and compare accuracies
```

### 3. Feature Scaling Impact
```python
# Try with and without StandardScaler
# See how much difference it makes!
```

---

## Key Takeaways

1. **KNN** = Ask your neighbors, go with majority vote
2. **Perceptron** = Draw a straight line to separate classes
3. **Distance matters** in KNN → always normalize features
4. **Learning rate matters** in Perceptron → experiment to find best value
5. **Visualization helps** → always plot your results when possible
6. **Real data is harder** than synthetic data
7. **GPU speeds up** large datasets significantly
8. **scikit-learn is optimized** → much faster than our implementations

Remember: These are building blocks for more complex algorithms! 🚀
