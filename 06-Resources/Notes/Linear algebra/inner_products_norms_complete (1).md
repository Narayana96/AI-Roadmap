# Inner Products & Norms: Complete Guide
**From Mathematical Foundations to AI/ML Applications**

---

# 🔗 CONNECTION TO SECTION 1.1 (Vectors & Operations)

## Recap: What We Built in Section 1.1

In Section 1.1, we learned:
- **Vectors as ordered lists**: v = [v₁, v₂, ..., vₙ]ᵀ
- **Vector addition**: (a + b)ᵢ = aᵢ + bᵢ (component-wise)
- **Scalar multiplication**: (cv)ᵢ = c·vᵢ
- **Linear combinations**: c₁v₁ + c₂v₂ + ... + cₙvₙ

**Section 1.2 adds**: How to measure and compare vectors!

## The Natural Questions

After learning basic operations, we ask:
1. **How long is a vector?** → Norm (||v||)
2. **How similar are two vectors?** → Dot product (a·b)
3. **What angle between them?** → Derived from dot product
4. **How far apart?** → Distance (||a - b||)

**Section 1.2 answers all of these!**

---

# PART 1: DOT PRODUCT (INNER PRODUCT)

## 1.1 Definition & Intuition

### Algebraic Definition
**For vectors a, b ∈ ℝⁿ**:
```
a · b = a₁b₁ + a₂b₂ + ... + aₙbₙ = Σᵢ₌₁ⁿ aᵢbᵢ
```

**Matrix notation**:
```
a · b = aᵀb = [a₁ a₂ ... aₙ] [b₁]
                              [b₂]
                              [...]
                              [bₙ]
```

### Intuition: "How much do vectors align?"

Think of dot product as:
- **Measure of alignment**: Large positive → same direction
- **Projection × length**: How much of b is in direction of a (and vice versa)
- **Correlation**: How much vectors "agree"

### Simple Example (2D)

```
a = [3, 4]ᵀ
b = [1, 2]ᵀ

a · b = (3)(1) + (4)(2) = 3 + 8 = 11
```

**What does 11 mean?** We'll see in geometric interpretation!

---

## 1.2 Geometric Interpretation (The Key Insight!)

### The Fundamental Formula

```
a · b = ||a|| ||b|| cos(θ)

Where:
- ||a|| = length (magnitude) of vector a
- ||b|| = length of vector b
- θ = angle between vectors
- cos(θ) ∈ [-1, 1]
```

**This connects algebra to geometry!**

### Why This Formula Works

**Proof sketch** (using law of cosines):
```
Consider triangle formed by a, b, and (a-b)

||a - b||² = ||a||² + ||b||² - 2||a|| ||b|| cos(θ)  (law of cosines)

Expand left side:
||a - b||² = (a-b)·(a-b) = a·a - 2a·b + b·b

Substitute:
a·a - 2a·b + b·b = a·a + b·b - 2||a|| ||b|| cos(θ)

Therefore:
-2a·b = -2||a|| ||b|| cos(θ)
a·b = ||a|| ||b|| cos(θ) ✓
```

### Visual Understanding

```
For a = [3, 4], b = [1, 2]:

||a|| = √(3² + 4²) = √25 = 5
||b|| = √(1² + 2²) = √5 ≈ 2.236

cos(θ) = (a·b)/(||a|| ||b||) = 11/(5 × 2.236) = 11/11.18 ≈ 0.984

θ = arccos(0.984) ≈ 10.3°

Interpretation: Vectors are nearly parallel (small angle)!
```

---

## 1.3 Properties of Dot Product

### 1. Commutativity
```
a · b = b · a

Proof:
a · b = Σᵢ aᵢbᵢ = Σᵢ bᵢaᵢ = b · a ✓
```

### 2. Distributivity
```
a · (b + c) = a · b + a · c

Proof:
a · (b + c) = Σᵢ aᵢ(bᵢ + cᵢ)
            = Σᵢ (aᵢbᵢ + aᵢcᵢ)
            = Σᵢ aᵢbᵢ + Σᵢ aᵢcᵢ
            = a · b + a · c ✓
```

**Connection to Section 1.1**: Uses vector addition definition!

### 3. Scalar Multiplication
```
(ca) · b = c(a · b) = a · (cb)

Proof:
(ca) · b = Σᵢ (caᵢ)bᵢ = c Σᵢ aᵢbᵢ = c(a · b) ✓
```

**Connection to Section 1.1**: Uses scalar multiplication definition!

### 4. Positive Definite
```
a · a ≥ 0
a · a = 0 ⟺ a = 0

Proof:
a · a = Σᵢ aᵢ² ≥ 0  (sum of squares always non-negative)
a · a = 0 ⟺ all aᵢ² = 0 ⟺ all aᵢ = 0 ⟺ a = 0 ✓
```

---

## 1.4 Special Cases (CRITICAL for ML!)

### Case 1: Orthogonal Vectors (Perpendicular)

**Definition**: a ⊥ b ⟺ a · b = 0

**Why?**
```
a · b = ||a|| ||b|| cos(θ)
If θ = 90°, then cos(90°) = 0
Therefore: a · b = 0
```

**Example**:
```
a = [1, 0]    (x-axis)
b = [0, 1]    (y-axis)

a · b = (1)(0) + (0)(1) = 0 ✓

These are perpendicular (orthogonal)!
```

**ML Application**: Orthogonal features are uncorrelated (no redundancy)

### Case 2: Parallel Vectors (Same/Opposite Direction)

**Same direction** (θ = 0°):
```
a · b = ||a|| ||b|| cos(0°) = ||a|| ||b|| (maximum positive)

Example:
a = [1, 2], b = [2, 4] = 2a
a · b = 1(2) + 2(4) = 10
||a|| ||b|| = √5 · √20 = √100 = 10 ✓
```

**Opposite direction** (θ = 180°):
```
a · b = ||a|| ||b|| cos(180°) = -||a|| ||b|| (maximum negative)

Example:
a = [1, 2], b = [-1, -2] = -a
a · b = 1(-1) + 2(-2) = -5
||a|| ||b|| = √5 · √5 = 5, and -5 ✓
```

### Case 3: Unit Vectors

**If a and b are unit vectors** (||a|| = ||b|| = 1):
```
a · b = cos(θ)

The dot product IS the cosine of the angle!
```

**Example**:
```
a = [1/√2, 1/√2]  (45° from x-axis)
b = [1, 0]         (x-axis)

a · b = (1/√2)(1) + (1/√2)(0) = 1/√2 ≈ 0.707
θ = arccos(0.707) = 45° ✓
```

**ML Application**: Normalized embeddings make dot product = cosine similarity directly!

---

## 1.5 Connection to Projection

### Projection of b onto a

**Formula**:
```
proj_a(b) = ((b · a)/(a · a)) a = ((b · a)/||a||²) a
```

**Scalar projection** (length of projection):
```
comp_a(b) = (b · a)/||a|| = ||b|| cos(θ)
```

**Example**:
```
a = [3, 0]  (along x-axis)
b = [2, 2]

Scalar projection: comp_a(b) = (2·3 + 2·0)/√9 = 6/3 = 2
Vector projection: proj_a(b) = (6/9)[3,0] = [2,0]

Geometric: Drop perpendicular from b to line through a
Result: Point [2, 0] on x-axis
```

**Connection to dot product**:
```
b · a = ||a|| · comp_a(b)
      = ||a|| · ||b|| cos(θ)
```

**ML Application**: 
- Projecting data onto principal components (PCA)
- Attention mechanism projects queries onto keys

---

## 1.6 Computational Examples

### Example 1: Basic Calculation
```
a = [1, 2, 3, 4]
b = [2, 1, 0, 1]

a · b = (1)(2) + (2)(1) + (3)(0) + (4)(1)
      = 2 + 2 + 0 + 4
      = 8
```

### Example 2: Angle Between Vectors
```
a = [1, 1, 0]
b = [1, 0, 1]

Step 1: Compute dot product
a · b = (1)(1) + (1)(0) + (0)(1) = 1

Step 2: Compute magnitudes
||a|| = √(1² + 1² + 0²) = √2
||b|| = √(1² + 0² + 1²) = √2

Step 3: Compute angle
cos(θ) = 1/(√2 · √2) = 1/2
θ = arccos(1/2) = 60°
```

### Example 3: Checking Orthogonality
```
a = [3, -4]
b = [4, 3]

a · b = (3)(4) + (-4)(3) = 12 - 12 = 0

Conclusion: Vectors are orthogonal (perpendicular)!
```

---

## 1.7 Implementation

```python
import numpy as np
import math

def dot_product(a, b):
    """
    Compute dot product of two vectors
    
    Args:
        a, b: vectors (lists or numpy arrays)
    Returns:
        scalar: a · b
    """
    # Method 1: Manual computation
    result = sum(ai * bi for ai, bi in zip(a, b))
    
    # Method 2: Using numpy (vectorized, faster)
    # result = np.dot(a, b)
    
    return result

def angle_between_vectors(a, b):
    """
    Compute angle (in degrees) between two vectors
    
    Returns:
        angle in degrees [0, 180]
    """
    dot_prod = dot_product(a, b)
    norm_a = math.sqrt(sum(ai**2 for ai in a))
    norm_b = math.sqrt(sum(bi**2 for bi in b))
    
    cos_theta = dot_prod / (norm_a * norm_b)
    
    # Clamp to [-1, 1] to handle numerical errors
    cos_theta = max(-1, min(1, cos_theta))
    
    theta_rad = math.acos(cos_theta)
    theta_deg = math.degrees(theta_rad)
    
    return theta_deg

def are_orthogonal(a, b, tolerance=1e-10):
    """Check if vectors are orthogonal"""
    return abs(dot_product(a, b)) < tolerance

def project_onto(v, u):
    """
    Project vector v onto vector u
    
    Formula: proj_u(v) = ((v·u)/(u·u)) * u
    """
    dot_vu = dot_product(v, u)
    dot_uu = dot_product(u, u)
    
    scalar = dot_vu / dot_uu
    projection = [scalar * ui for ui in u]
    
    return projection

# Test examples
if __name__ == "__main__":
    # Example 1: Basic dot product
    a = [3, 4]
    b = [1, 2]
    print(f"a · b = {dot_product(a, b)}")  # Output: 11
    
    # Example 2: Angle
    a = [1, 1, 0]
    b = [1, 0, 1]
    angle = angle_between_vectors(a, b)
    print(f"Angle: {angle:.2f}°")  # Output: 60.00°
    
    # Example 3: Orthogonality
    a = [1, 0]
    b = [0, 1]
    print(f"Orthogonal: {are_orthogonal(a, b)}")  # Output: True
    
    # Example 4: Projection
    v = [2, 2]
    u = [3, 0]
    proj = project_onto(v, u)
    print(f"Projection: {proj}")  # Output: [2.0, 0.0]
```

---

# PART 2: VECTOR NORMS

## 2.1 What is a Norm?

**Definition**: A norm is a function that measures the "size" or "length" of a vector.

**Formal**: A norm ||·|| must satisfy:
1. **Non-negativity**: ||v|| ≥ 0
2. **Positive definiteness**: ||v|| = 0 ⟺ v = 0
3. **Homogeneity**: ||cv|| = |c| ||v||
4. **Triangle inequality**: ||a + b|| ≤ ||a|| + ||b||

**Connection to Section 1.1**: Norm generalizes the concept of "magnitude"

---

## 2.2 L2 Norm (Euclidean Norm)

### Definition
```
||v||₂ = √(v₁² + v₂² + ... + vₙ²) = √(Σᵢ vᵢ²)
```

**Alternative notation**: ||v||₂ = √(v · v)

### Geometric Meaning
**Length of vector in Euclidean space** (Pythagorean theorem in n dimensions)

### Examples

**2D**:
```
v = [3, 4]
||v||₂ = √(3² + 4²) = √(9 + 16) = √25 = 5

This is the length of vector from origin to point (3,4)
```

**3D**:
```
v = [1, 2, 2]
||v||₂ = √(1² + 2² + 2²) = √(1 + 4 + 4) = √9 = 3
```

**High-dimensional** (word embedding):
```
v = [0.2, -0.1, 0.3, 0.5, -0.2, ...]  (300 dimensions)
||v||₂ = √(0.2² + 0.1² + 0.3² + 0.5² + 0.2² + ...)
```

### Properties

1. **Connection to dot product**:
```
||v||₂ = √(v · v)
||v||₂² = v · v  (squared norm)
```

2. **Euclidean distance**:
```
d(a, b) = ||a - b||₂ = √(Σᵢ (aᵢ - bᵢ)²)
```

3. **Satisfies triangle inequality**:
```
||a + b||₂ ≤ ||a||₂ + ||b||₂
```

### ML Applications
- **Most common norm** in machine learning
- Regularization: L2 penalty = ||w||₂²
- Distance metric: k-NN, k-means clustering
- Gradient clipping: if ||∇||₂ > threshold, scale down
- Loss functions: Mean Squared Error (MSE)

---

## 2.3 L1 Norm (Manhattan/Taxicab Norm)

### Definition
```
||v||₁ = |v₁| + |v₂| + ... + |vₙ| = Σᵢ |vᵢ|
```

### Geometric Meaning
**Distance traveled along axes** (like walking city blocks)

### Examples

**2D**:
```
v = [3, 4]
||v||₁ = |3| + |4| = 3 + 4 = 7

Compare with L2: ||v||₂ = 5

L1 > L2 always (unless all components zero)
```

**With negative values**:
```
v = [3, -4, 2]
||v||₁ = |3| + |-4| + |2| = 3 + 4 + 2 = 9
```

### Why "Manhattan"?

```
From point A(0,0) to B(3,4):

L2 distance: √(3² + 4²) = 5 (straight line, "as the crow flies")
L1 distance: 3 + 4 = 7 (walking along grid, "city blocks")

      B(3,4)
       *
       |
       |
       |
   ----+
A(0,0)
```

### ML Applications
- **Lasso regression**: L1 regularization produces sparse solutions
- **Feature selection**: L1 penalty drives some weights to exactly zero
- **Robust to outliers**: Less sensitive than L2
- **Sparsity**: Encourages zero weights

**Example**: Lasso vs Ridge
```
Ridge (L2): min ||Xw - y||₂² + λ||w||₂²
            Shrinks all weights proportionally

Lasso (L1): min ||Xw - y||₂² + λ||w||₁
            Some weights become exactly zero (feature selection!)
```

---

## 2.4 L∞ Norm (Maximum/Chebyshev Norm)

### Definition
```
||v||∞ = max(|v₁|, |v₂|, ..., |vₙ|)
```

### Geometric Meaning
**Largest component** (maximum deviation along any axis)

### Examples
```
v = [3, -7, 2, 4]
||v||∞ = max(|3|, |-7|, |2|, |4|) = max(3, 7, 2, 4) = 7
```

### Comparison
```
v = [3, 4]

||v||₁ = 7
||v||₂ = 5
||v||∞ = 4

Order: ||v||∞ ≤ ||v||₂ ≤ ||v||₁
```

### ML Applications
- **Adversarial robustness**: L∞ perturbations (max pixel change)
- **Gradient clipping**: Max component threshold
- **Infinity norm ball**: Constraint sets in optimization

---

## 2.5 General p-Norm

### Definition
```
||v||ₚ = (|v₁|ᵖ + |v₂|ᵖ + ... + |vₙ|ᵖ)^(1/p) = (Σᵢ |vᵢ|ᵖ)^(1/p)

For p ≥ 1
```

### Special Cases
- p = 1: L1 norm (Manhattan)
- p = 2: L2 norm (Euclidean)
- p = ∞: L∞ norm (Maximum)

### Relationship
```
As p increases:
||v||∞ ≤ ... ≤ ||v||₂ ≤ ||v||₁

Example v = [3, 4]:
||v||₁ = 7
||v||₂ = 5
||v||₃ = ∛(27 + 64) = ∛91 ≈ 4.498
||v||₄ = ⁴√(81 + 256) = ⁴√337 ≈ 4.279
||v||∞ = 4
```

### Visualization
```
Unit balls for different p-norms in 2D:

||v||₁ = 1:  Diamond shape
||v||₂ = 1:  Circle
||v||∞ = 1:  Square

     |
  ---+---  ← ||v||∞ = 1
  /  |  \
 |   |   | ← ||v||₂ = 1
  \  |  /
   \-|-/   ← ||v||₁ = 1
     |
```

---

## 2.6 Norm Properties (Detailed Proofs)

### Property 1: Non-Negativity
```
||v|| ≥ 0 for all v

Proof (for L2):
||v||₂ = √(Σᵢ vᵢ²) ≥ 0  (square root of non-negative) ✓
```

### Property 2: Positive Definiteness
```
||v|| = 0 ⟺ v = 0

Proof (for L2):
||v||₂ = 0 ⟺ √(Σᵢ vᵢ²) = 0
          ⟺ Σᵢ vᵢ² = 0
          ⟺ all vᵢ² = 0
          ⟺ all vᵢ = 0
          ⟺ v = 0 ✓
```

### Property 3: Homogeneity (Scaling)
```
||cv|| = |c| ||v||

Proof (for L2):
||cv||₂ = √(Σᵢ (cvᵢ)²)
        = √(Σᵢ c²vᵢ²)
        = √(c² Σᵢ vᵢ²)
        = |c| √(Σᵢ vᵢ²)
        = |c| ||v||₂ ✓
```

**Example**:
```
v = [3, 4], ||v||₂ = 5
2v = [6, 8], ||2v||₂ = 10 = 2 × 5 ✓
-3v = [-9, -12], ||-3v||₂ = 15 = 3 × 5 ✓
```

### Property 4: Triangle Inequality
```
||a + b|| ≤ ||a|| + ||b||

Intuition: "Shortcut is never longer than going around"

Proof (for L2, using Cauchy-Schwarz):
||a + b||₂² = (a + b) · (a + b)
            = a·a + 2a·b + b·b
            ≤ ||a||₂² + 2||a||₂||b||₂ + ||b||₂²  (using a·b ≤ ||a|| ||b||)
            = (||a||₂ + ||b||₂)²

Therefore: ||a + b||₂ ≤ ||a||₂ + ||b||₂ ✓
```

**Example**:
```
a = [1, 0], ||a||₂ = 1
b = [0, 1], ||b||₂ = 1
a + b = [1, 1], ||a+b||₂ = √2 ≈ 1.414

Check: 1.414 ≤ 1 + 1 = 2 ✓
```

---

## 2.7 Normalization (Creating Unit Vectors)

### Definition
```
Normalized vector: v̂ = v / ||v||

Property: ||v̂|| = 1 (unit length)
Direction: Same as v
```

### Why Normalize?

1. **Remove magnitude, keep direction**
2. **Standardize scale** across different vectors
3. **Simplify computations** (dot product = cosine)

### Example
```
v = [3, 4]
||v||₂ = 5

v̂ = [3/5, 4/5] = [0.6, 0.8]

Verify: ||v̂||₂ = √(0.6² + 0.8²) = √(0.36 + 0.64) = √1 = 1 ✓
```

### ML Applications

**1. Cosine Similarity** (text/embeddings):
```
If a, b are normalized (||a|| = ||b|| = 1):

cos_sim(a, b) = a · b  (dot product IS cosine similarity!)

Otherwise:
cos_sim(a, b) = (a · b) / (||a|| ||b||)
```

**2. Gradient Normalization** (training stability):
```
∇_normalized = ∇ / ||∇||₂

Use normalized gradient with fixed step size
```

**3. Weight Normalization** (neural networks):
```
w_normalized = w / ||w||₂

Separate magnitude from direction in weights
```

**4. Batch/Layer Normalization**:
```
x̂ = (x - μ) / σ  (normalize to mean=0, std=1)
```

### Implementation
```python
def normalize(v, norm_type='l2'):
    """
    Normalize vector to unit length
    
    Args:
        v: vector
        norm_type: 'l1', 'l2', or 'linf'
    Returns:
        normalized vector
    """
    if norm_type == 'l2':
        norm = math.sqrt(sum(vi**2 for vi in v))
    elif norm_type == 'l1':
        norm = sum(abs(vi) for vi in v)
    elif norm_type == 'linf':
        norm = max(abs(vi) for vi in v)
    
    if norm == 0:
        return v  # Can't normalize zero vector
    
    return [vi / norm for vi in v]

# Example
v = [3, 4]
v_norm = normalize(v)
print(v_norm)  # [0.6, 0.8]
print(sum(vi**2 for vi in v_norm)**0.5)  # 1.0
```

---

# PART 3: DISTANCE METRICS

## 3.1 Euclidean Distance (L2 Distance)

### Definition
```
d(a, b) = ||a - b||₂ = √(Σᵢ (aᵢ - bᵢ)²)
```

### Example
```
a = [1, 2, 3]
b = [4, 6, 8]

a - b = [1-4, 2-6, 3-8] = [-3, -4, -5]

d(a,b) = ||[-3, -4, -5]||₂
       = √(9 + 16 + 25)
       = √50
       ≈ 7.07
```

### Properties
- **Symmetric**: d(a,b) = d(b,a)
- **Non-negative**: d(a,b) ≥ 0
- **Identity**: d(a,b) = 0 ⟺ a = b
- **Triangle inequality**: d(a,c) ≤ d(a,b) + d(b,c)

### ML Applications
- **k-Nearest Neighbors (k-NN)**: Find k closest training examples
- **k-Means Clustering**: Assign points to nearest centroid
- **Metric learning**: Learn distance function for classification

---

## 3.2 Manhattan Distance (L1 Distance)

### Definition
```
d(a, b) = ||a - b||₁ = Σᵢ |aᵢ - bᵢ|
```

### Example
```
a = [1, 2, 3]
b = [4, 6, 8]

d(a,b) = |1-4| + |2-6| + |3-8|
       = 3 + 4 + 5
       = 12

Compare with Euclidean: 7.07
Manhattan is always ≥ Euclidean
```

### When to Use
- **Sparse data**: High-dimensional with many zeros
- **Robust**: Less sensitive to outliers than L2
- **Grid-based problems**: City block distances

---

## 3.3 Cosine Similarity & Distance

### Cosine Similarity
```
cos_sim(a, b) = (a · b) / (||a|| ||b||) = cos(θ)

Range: [-1, 1]
  +1: Same direction (parallel)
   0: Perpendicular (orthogonal)
  -1: Opposite direction
```

### Cosine Distance
```
cos_dist(a, b) = 1 - cos_sim(a, b)

Range: [0, 2]
  0: Identical direction
  1: Orthogonal
  2: Opposite direction
```

### Why Use Cosine?

**Magnitude-invariant**: Only cares about direction, not length

**Example**:
```
a = [1, 1]
b = [10, 10] = 10a  (same direction, different magnitude)

Euclidean distance:
d(a,b) = ||[1-10, 1-10]||₂ = ||[-9, -9]||₂ ≈ 12.73 (LARGE!)

Cosine similarity:
cos_sim(a,b) = (a·b)/(||a|| ||b||)
             = (1·10 + 1·10)/(√2 · √200)
             = 20/20
             = 1  (IDENTICAL!)
```

### ML Applications (CRITICAL!)

**1. Text Similarity** (TF-IDF, word embeddings):
```
doc1 = [0.1, 0.2, 0.0, 0.5, ...]  (word frequencies)
doc2 = [0.2, 0.4, 0.0, 1.0, ...]  (2× doc1 frequencies)

Cosine similarity = 1 (same topic, different lengths)
Euclidean distance = large (different magnitudes)
```

**2. Recommendation Systems**:
```
user1_ratings = [5, 3, 0, 4, 2]
user2_ratings = [4, 2, 0, 3, 1]  (similar taste, rates lower)

Cosine similarity captures similar preferences!
```

**3. Word Embeddings**:
```
king = [0.5, 0.8, 0.2]
queen = [0.4, 0.7, 0.3]

cos_sim(king, queen) ≈ 0.98  (very similar!)
```

**4. Face Recognition**:
```
Compare normalized face embeddings using cosine similarity
Same person: cos_sim ≈ 0.9
Different person: cos_sim ≈ 0.3
```

---

## 3.4 Implementation of Distance Metrics

```python
import math

def euclidean_distance(a, b):
    """L2 distance: ||a - b||₂"""
    return math.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))

def manhattan_distance(a, b):
    """L1 distance: ||a - b||₁"""
    return sum(abs(ai - bi) for ai, bi in zip(a, b))

def cosine_similarity(a, b):
    """
    Cosine similarity: (a·b)/(||a|| ||b||)
    Returns value in [-1, 1]
    """
    dot_prod = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai**2 for ai in a))
    norm_b = math.sqrt(sum(bi**2 for bi in b))
    
    if norm_a == 0 or norm_b == 0:
        return 0  # Handle zero vectors
    
    return dot_prod / (norm_a * norm_b)

def cosine_distance(a, b):
    """Cosine distance: 1 - cosine_similarity"""
    return 1 - cosine_similarity(a, b)

# Example usage
if __name__ == "__main__":
    a = [1, 2, 3]
    b = [4, 5, 6]
    
    print(f"Euclidean: {euclidean_distance(a, b):.3f}")  # 5.196
    print(f"Manhattan: {manhattan_distance(a, b):.3f}")  # 9.000
    print(f"Cosine sim: {cosine_similarity(a, b):.3f}")  # 0.975
    print(f"Cosine dist: {cosine_distance(a, b):.3f}")   # 0.025
```

---

# PART 4: REAL AI/ML APPLICATIONS

## 4.1 Neural Network Forward Pass

### Single Neuron (Perceptron)

**Mathematical model**:
```
Input: x = [x₁, x₂, ..., xₙ]ᵀ ∈ ℝⁿ
Weights: w = [w₁, w₂, ..., wₙ]ᵀ ∈ ℝⁿ
Bias: b ∈ ℝ

Pre-activation: z = w·x + b = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
                            = ||w|| ||x|| cos(θ) + b
Activation: a = σ(z)  (e.g., ReLU, sigmoid)
```

**The dot product is the neuron computation!**

### Example: Binary Classification

```
Input: x = [2, 3]  (2 features)
Weights: w = [0.5, -0.3]
Bias: b = 0.1

z = w·x + b = (0.5)(2) + (-0.3)(3) + 0.1
            = 1.0 - 0.9 + 0.1
            = 0.2

a = sigmoid(0.2) = 1/(1 + e^(-0.2)) ≈ 0.55

Prediction: Class 1 (probability 55%)
```

### Geometric Interpretation

**Decision boundary**: w·x + b = 0

```
w = [0.5, -0.3] is normal vector to decision boundary
Points where w·x + b > 0: Class 1
Points where w·x + b < 0: Class 0

The neuron is computing: "Which side of hyperplane is x?"
```

### Fully Connected Layer (Matrix Form)

**Batch of samples**:
```
X ∈ ℝᴺˣⁿ = [x₁ᵀ]   N samples, n features
            [x₂ᵀ]
            [...]
            [xₙᵀ]

W ∈ ℝᵐˣⁿ = [w₁ᵀ]   m neurons, n inputs per neuron
            [w₂ᵀ]
            [...]
            [wₘᵀ]

Z = XWᵀ + b ∈ ℝᴺˣᵐ

Each element Zᵢⱼ = xᵢ · wⱼ + bⱼ  (dot product!)
```

**Connection**: Every element is a dot product between input and weight vector!

---

## 4.2 Attention Mechanism (Transformers)

### Scaled Dot-Product Attention

**Core operation**: Compute similarity between queries and keys

```
Q ∈ ℝˢˣᵈᵏ  (queries: s tokens, dₖ dimensions)
K ∈ ℝˢˣᵈᵏ  (keys)
V ∈ ℝˢˣᵈᵛ  (values)

Step 1: Compute attention scores (similarity matrix)
        S = QKᵀ / √dₖ ∈ ℝˢˣˢ
        
        Sᵢⱼ = (qᵢ · kⱼ) / √dₖ  ← DOT PRODUCT!

Step 2: Softmax (convert to probabilities)
        A = softmax(S)  (along rows)

Step 3: Weighted sum (aggregate values)
        Z = AV
```

### Why Dot Product for Attention?

**Measures similarity/alignment between query and key**:
- High dot product → high similarity → high attention weight
- Low dot product → low similarity → low attention weight

### Example (2D for simplicity)

```
Query token 1: q₁ = [0.8, 0.6]  (normalized)
Key token 1:   k₁ = [0.7, 0.7]  (normalized)
Key token 2:   k₂ = [0.2, 0.9]  (normalized)

Attention scores:
s₁₁ = q₁ · k₁ = (0.8)(0.7) + (0.6)(0.7) = 0.56 + 0.42 = 0.98
s₁₂ = q₁ · k₂ = (0.8)(0.2) + (0.6)(0.9) = 0.16 + 0.54 = 0.70

After softmax:
a₁₁ = exp(0.98) / (exp(0.98) + exp(0.70)) ≈ 0.57
a₁₂ = exp(0.70) / (exp(0.98) + exp(0.70)) ≈ 0.43

Interpretation: Token 1 attends 57% to itself, 43% to token 2
```

### Why Scale by √dₖ?

**Problem without scaling**:
```
For large dₖ, dot products become very large
Example: dₖ = 512, random unit vectors
Expected dot product ≈ √512 ≈ 22.6 (HUGE!)

After softmax, gradient vanishes
```

**Solution**: Divide by √dₖ
```
s = (q · k) / √dₖ

Now expected value ≈ 1, softmax gradients stable
```

---

## 4.3 Word Embeddings & Cosine Similarity

### Word2Vec Similarity

**Words as vectors**:
```
king = [0.5, 0.8, 0.2, -0.1, ...]  ∈ ℝ³⁰⁰
queen = [0.4, 0.7, 0.3, -0.2, ...]
man = [0.6, -0.2, 0.1, 0.3, ...]
woman = [0.5, -0.3, 0.2, 0.4, ...]
```

### Computing Similarity

```python
def most_similar(word_vec, all_word_vecs, top_k=5):
    """
    Find most similar words using cosine similarity
    
    Args:
        word_vec: Target word vector
        all_word_vecs: Dictionary {word: vector}
        top_k: Return top k similar words
    """
    similarities = {}
    
    for word, vec in all_word_vecs.items():
        sim = cosine_similarity(word_vec, vec)
        similarities[word] = sim
    
    # Sort by similarity (descending)
    sorted_words = sorted(similarities.items(), 
                         key=lambda x: x[1], 
                         reverse=True)
    
    return sorted_words[:top_k]

# Example
# most_similar(king, word_vecs)
# Output: [('queen', 0.85), ('monarch', 0.78), ('prince', 0.75), ...]
```

### Vector Arithmetic (The Famous Example)

```
king - man + woman ≈ queen

Step by step:
1. v_king = [0.5, 0.8, 0.2]
2. v_man = [0.6, -0.2, 0.1]
3. v_woman = [0.5, -0.3, 0.2]

4. result = v_king - v_man + v_woman
          = [0.5, 0.8, 0.2] - [0.6, -0.2, 0.1] + [0.5, -0.3, 0.2]
          = [0.5-0.6+0.5, 0.8-(-0.2)+(-0.3), 0.2-0.1+0.2]
          = [0.4, 0.7, 0.3]
          
5. Find nearest word to [0.4, 0.7, 0.3]
   → "queen" with vector [0.4, 0.7, 0.3]!
```

**Why it works**: 
- Embeddings capture semantic relationships
- Linear structure in embedding space
- "Royalty" + "female" = "queen"

---

## 4.4 Regularization (L1 & L2)

### L2 Regularization (Ridge)

**Objective**:
```
min L(w) = Loss(y, ŷ) + λ||w||₂²
         = Loss(y, ŷ) + λ(w₁² + w₂² + ... + wₙ²)

Where λ > 0 is regularization strength
```

**Effect**: Penalizes large weights, shrinks all weights toward zero

**Gradient**:
```
∂/∂wᵢ [λ||w||₂²] = 2λwᵢ

Update: wᵢ ← wᵢ - η(∂Loss/∂wᵢ + 2λwᵢ)
```

**Example**:
```
Weights: w = [10, 5, 3, 1]
||w||₂² = 100 + 25 + 9 + 1 = 135

With λ = 0.01:
Penalty = 0.01 × 135 = 1.35 added to loss

Gradient pushes all weights toward zero proportionally
```

### L1 Regularization (Lasso)

**Objective**:
```
min L(w) = Loss(y, ŷ) + λ||w||₁
         = Loss(y, ŷ) + λ(|w₁| + |w₂| + ... + |wₙ|)
```

**Effect**: Produces sparse solutions (many weights = 0)

**Why sparse?**
```
Subgradient of |wᵢ|:
∂|wᵢ|/∂wᵢ = { +1  if wᵢ > 0
            { -1  if wᵢ < 0
            { [-1, 1] if wᵢ = 0

Updates push weights to exactly zero (not just close)
```

**Example**:
```
Initial: w = [0.5, 0.1, 0.05, 0.02]

After Lasso with λ = 0.1:
Final: w = [0.4, 0.0, 0.0, 0.0]

Features 2, 3, 4 removed (feature selection!)
```

### Comparison Visualization

```
L2 penalty: Circle (||w||₂ = c)
L1 penalty: Diamond (||w||₁ = c)

w₂ |
   |    /|\      ○
   |   / | \    / \
   |  /  |  \  /   \
   | /   |   \/     \
   |/    |   /|\     \
---+---|-/-|--+-------w₁
   |   |/  |   \     /
   |   /\  |    \   /
   |  /  \ |     \ /
   | /    \|      ○
   |/      *

Diamond corners touch axes → sparse solutions
Circle doesn't prefer axes → non-sparse
```

---

## 4.5 Clustering (k-Means)

### Algorithm

**Goal**: Partition n data points into k clusters

**Uses Euclidean distance** (L2 norm):

```
Step 1: Initialize k centroids randomly
        μ₁, μ₂, ..., μₖ

Step 2: Assign each point to nearest centroid
        For each xᵢ:
            cᵢ = argmin_j ||xᵢ - μⱼ||₂  ← L2 distance!
            
Step 3: Update centroids (mean of assigned points)
        μⱼ = (1/|Cⱼ|) Σ_{xᵢ ∈ Cⱼ} xᵢ
        
Step 4: Repeat 2-3 until convergence
```

### Example (2D)

```
Data points:
x₁ = [1, 1], x₂ = [1.5, 2], x₃ = [3, 4], x₄ = [5, 7], x₅ = [3.5, 5]

Initialize k=2 centroids:
μ₁ = [1, 1], μ₂ = [5, 7]

Iteration 1 - Assign:
d(x₁, μ₁) = ||[0, 0]||₂ = 0 → Cluster 1
d(x₂, μ₁) = ||[0.5, 1]||₂ = 1.12 → Cluster 1
d(x₃, μ₁) = ||[2, 3]||₂ = 3.61
d(x₃, μ₂) = ||[-2, -3]||₂ = 3.61 → Cluster 1 (tie, choose 1)
d(x₄, μ₂) = ||[0, 0]||₂ = 0 → Cluster 2
d(x₅, μ₂) = ||[-1.5, -2]||₂ = 2.5 → Cluster 2

Iteration 1 - Update:
μ₁ = mean([1,1], [1.5,2], [3,4]) = [1.83, 2.33]
μ₂ = mean([5,7], [3.5,5]) = [4.25, 6]

Repeat until centroids don't change...
```

### Objective Function (Uses Norms!)

```
Minimize within-cluster sum of squares:

J = Σⱼ Σ_{xᵢ ∈ Cⱼ} ||xᵢ - μⱼ||₂²

Each term is squared L2 distance!
```

---

## 4.6 Gradient Clipping

### Problem: Exploding Gradients

**In deep networks**, gradients can become very large:
```
||∇L|| = ||[∂L/∂w₁, ∂L/∂w₂, ..., ∂L/∂wₙ]|| → ∞

Causes:
- Updates too large: w ← w - η∇L
- Training instability
- NaN values
```

### Solution: Clip Gradient Norm

**Clip by norm** (most common):
```
If ||∇L||₂ > threshold:
    ∇_clipped = (threshold / ||∇L||₂) × ∇L

Else:
    ∇_clipped = ∇L
```

**Properties**:
- Preserves gradient direction
- Limits magnitude
- Prevents instability

### Example

```
∇L = [5, 10, 15]  (large gradient!)
||∇L||₂ = √(25 + 100 + 225) = √350 ≈ 18.7

threshold = 5

Since 18.7 > 5:
∇_clipped = (5 / 18.7) × [5, 10, 15]
          = 0.267 × [5, 10, 15]
          = [1.34, 2.67, 4.01]

Verify: ||∇_clipped||₂ = √(1.34² + 2.67² + 4.01²) ≈ 5 ✓
```

### Implementation

```python
def clip_gradient(grad, max_norm):
    """
    Clip gradient by norm
    
    Args:
        grad: Gradient vector
        max_norm: Maximum allowed norm
    Returns:
        Clipped gradient
    """
    grad_norm = math.sqrt(sum(g**2 for g in grad))
    
    if grad_norm > max_norm:
        # Scale down to max_norm
        scale = max_norm / grad_norm
        grad_clipped = [g * scale for g in grad]
        return grad_clipped
    else:
        return grad
```

---

## 4.7 Loss Functions Using Norms

### Mean Squared Error (MSE)

**Definition**:
```
MSE = (1/n) Σᵢ (yᵢ - ŷᵢ)²
    = (1/n) ||y - ŷ||₂²

This is the squared L2 norm!
```

**Why L2?**
- Differentiable everywhere
- Penalizes large errors more (squared term)
- Geometric: Minimize sum of squared distances

### Mean Absolute Error (MAE)

**Definition**:
```
MAE = (1/n) Σᵢ |yᵢ - ŷᵢ|
    = (1/n) ||y - ŷ||₁

This is the L1 norm!
```

**Why L1?**
- More robust to outliers than L2
- All errors weighted equally
- Not differentiable at zero (use subgradient)

### Comparison

```
True: y = [1, 2, 3, 4, 5]
Pred: ŷ = [1.1, 2.5, 2.8, 4.2, 5.1]

Error: e = y - ŷ = [-0.1, -0.5, 0.2, -0.2, -0.1]

MSE = (1/5)||e||₂²
    = (1/5)(0.01 + 0.25 + 0.04 + 0.04 + 0.01)
    = 0.07

MAE = (1/5)||e||₁
    = (1/5)(0.1 + 0.5 + 0.2 + 0.2 + 0.1)
    = 0.22

With outlier: y = [1, 2, 3, 4, 100], ŷ = [1.1, 2.5, 2.8, 4.2, 5.1]
MSE jumps to 1798.87 (outlier dominates!)
MAE increases to 19.14 (less affected)
```

---

# PART 5: CONNECTIONS & SUMMARY

## 5.1 How Everything Connects

### From Section 1.1 to 1.2

**Section 1.1 gave us**:
- Vector representation: v = [v₁, v₂, ..., vₙ]
- Operations: addition, scalar multiplication, linear combinations

**Section 1.2 adds**:
- Measurement: How to quantify vectors
- Comparison: How to relate vectors
- Geometry: Connect algebra to geometric intuition

### The Bridge: Dot Product

**Dot product unifies everything**:
```
a · b = Σᵢ aᵢbᵢ              (algebraic definition)
     = ||a|| ||b|| cos(θ)   (geometric interpretation)
     = ||a||₂ ||projₐ(b)||  (projection interpretation)
```

**From dot product we get**:
- Norms: ||v||₂ = √(v · v)
- Angles: θ = arccos((a·b)/(||a|| ||b||))
- Distances: d(a,b) = ||a - b||₂
- Orthogonality: a · b = 0
- Projections: projₐ(b) = ((a·b)/(a·a))a

### The ML Connection

**Every ML operation uses these concepts**:

| ML Operation | Linear Algebra Concept |
|--------------|----------------------|
| Neuron computation | Dot product: w·x + b |
| Layer forward pass | Matrix-vector product (many dot products) |
| Attention scores | Batch dot products: QKᵀ |
| Similarity | Cosine similarity: (a·b)/(||a|| ||b||) |
| Regularization | L1 or L2 norm penalty |
| Loss function | Norm of error: ||y - ŷ|| |
| Gradient clipping | Limit gradient norm |
| Distance metric | Euclidean, Manhattan, cosine |
| Clustering | Minimize ||x - μ||₂² |
| Normalization | v̂ = v/||v|| |

---

## 5.2 Key Formulas Summary

### Dot Product
```
a · b = Σᵢ aᵢbᵢ = aᵀb = ||a|| ||b|| cos(θ)

Orthogonal: a · b = 0 ⟺ θ = 90°
Parallel: a · b = ±||a|| ||b|| ⟺ θ = 0° or 180°
```

### Norms
```
L1 norm: ||v||₁ = Σᵢ |vᵢ|
L2 norm: ||v||₂ = √(Σᵢ vᵢ²) = √(v · v)
L∞ norm: ||v||∞ = max_i |vᵢ|
p-norm: ||v||ₚ = (Σᵢ |vᵢ|ᵖ)^(1/p)
```

### Normalization
```
Unit vector: v̂ = v / ||v||
Property: ||v̂|| = 1
```

### Distances
```
Euclidean: d(a,b) = ||a - b||₂
Manhattan: d(a,b) = ||a - b||₁
Cosine similarity: cos_sim(a,b) = (a·b)/(||a|| ||b||)
Cosine distance: cos_dist(a,b) = 1 - cos_sim(a,b)
```

### Angles & Projections
```
Angle: θ = arccos((a·b)/(||a|| ||b||))
Projection: projₐ(b) = ((b·a)/(a·a))a
Scalar projection: compₐ(b) = (b·a)/||a||
```

---

## 5.3 Practical Tips

### When to Use Which Norm?

**L2 (Euclidean)**:
- Default choice for most problems
- Penalizes large errors more
- Smooth (differentiable everywhere)
- Examples: MSE loss, ridge regression, gradient magnitude

**L1 (Manhattan)**:
- Want sparse solutions
- Robust to outliers
- Feature selection
- Examples: Lasso regression, MAE loss

**L∞ (Maximum)**:
- Adversarial robustness
- Worst-case analysis
- Constraint sets

**Cosine (Similarity)**:
- Magnitude-invariant comparison
- High-dimensional sparse data
- Text/embeddings
- Direction matters more than magnitude

### Computational Efficiency

**Dot product**: O(n) time
```python
# Vectorized (fast)
result = np.dot(a, b)

# Loop (slow)
result = sum(ai * bi for ai, bi in zip(a, b))
```

**Norm computation**: O(n) time
```python
# L2 norm
norm = np.linalg.norm(v)  # Fast
norm = math.sqrt(sum(vi**2 for vi in v))  # Slower
```

**Batch operations**: Use matrices!
```python
# Compute dot products for all pairs
# X: (N, d), Y: (M, d)
similarities = X @ Y.T  # (N, M) in one go!
# Much faster than N×M individual dot products
```

---

## 5.4 Common Pitfalls & Debugging

### Pitfall 1: Forgetting to Normalize

**Problem**:
```python
a = [1, 1]
b = [100, 100]

# Without normalization
cosine_sim = dot(a, b) / (norm(a) * norm(b))
          = 200 / (1.41 * 141.4)
          = 1.0  ✓ Correct

# Wrong: using dot product directly
dot(a, b) = 200  ✗ Not comparable!
```

**Solution**: Always normalize when comparing similarity

### Pitfall 2: Division by Zero

**Problem**:
```python
v = [0, 0, 0]
v_normalized = v / norm(v)  # Division by zero!
```

**Solution**: Check for zero vectors
```python
def safe_normalize(v):
    n = norm(v)
    if n < 1e-10:  # Nearly zero
        return v  # or return zero vector
    return v / n
```

### Pitfall 3: Numerical Precision

**Problem**:
```python
a = [1.0, 1.0]
b = [-1.0, -1.0]

cos_theta = dot(a, b) / (norm(a) * norm(b))
          = -2.0 / 2.0
          = -1.000000001  # Floating point error!

theta = arccos(-1.000000001)  # Error! arccos domain is [-1, 1]
```

**Solution**: Clamp values
```python
cos_theta = max(-1.0, min(1.0, cos_theta))
```

### Pitfall 4: Wrong Norm for Task

**Problem**: Using L2 distance for high-dimensional sparse vectors
```python
# Document vectors (mostly zeros)
doc1 = [1, 0, 0, 0, ..., 0, 1]  # 10,000 dims, 2 non-zero
doc2 = [2, 0, 0, 0, ..., 0, 2]  # Same direction, scaled

euclidean_dist(doc1, doc2) = large  # Misleading!
cosine_sim(doc1, doc2) = 1.0  # Correct: same direction
```

**Solution**: Use cosine similarity for sparse high-dimensional data

---

## 5.5 Practice Problems

### Problem 1: Basic Computations
```
Given: a = [3, 4], b = [5, 12]

Compute:
a) a · b
b) ||a||₂ and ||b||₂
c) angle between a and b
d) projₐ(b)
e) Are they orthogonal?

Solutions:
a) 3(5) + 4(12) = 15 + 48 = 63
b) ||a||₂ = 5, ||b||₂ = 13
c) cos(θ) = 63/(5×13) = 63/65 ≈ 0.969, θ ≈ 14.04°
d) projₐ(b) = (63/25)[3,4] = [7.56, 10.08]
e) No, a·b = 63 ≠ 0
```

### Problem 2: Find Orthogonal Vector
```
Given: v = [2, 3]
Find: w such that v · w = 0

Solution:
Let w = [a, b]
v · w = 2a + 3b = 0
Therefore: a = -3b/2

One solution: w = [3, -2]
Verify: 2(3) + 3(-2) = 6 - 6 = 0 ✓

General solution: w = t[3, -2] for any t ≠ 0
```

### Problem 3: Normalize Vector
```
Given: v = [3, 4, 0]

Normalize to unit length.

Solution:
||v||₂ = √(9 + 16 + 0) = √25 = 5
v̂ = [3/5, 4/5, 0] = [0.6, 0.8, 0]

Verify: ||v̂||₂ = √(0.36 + 0.64 + 0) = √1 = 1 ✓
```

### Problem 4: ML Application
```
Two user rating vectors:
user1 = [5, 3, 0, 4, 2]  (rated 4 movies)
user2 = [4, 2, 0, 3, 1]  (similar taste, rates lower)

Should we use Euclidean distance or cosine similarity?

Solution:
Euclidean: ||user1 - user2||₂ = √(1² + 1² + 0² + 1² + 1²) = 2

Cosine similarity:
user1 · user2 = 20 + 6 + 0 + 12 + 2 = 40
||user1||₂ = √(25 + 9 + 0 + 16 + 4) = √54 ≈ 7.35
||user2||₂ = √(16 + 4 + 0 + 9 + 1) = √30 ≈ 5.48

cos_sim = 40 / (7.35 × 5.48) ≈ 0.993
