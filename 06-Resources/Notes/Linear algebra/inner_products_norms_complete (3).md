**These concepts are THE foundation for:**
- Matrix operations (next section!)
- Eigenvalue decomposition
- SVD and PCA
- Every neural network operation
- Transformers and attention
- And everything else in machine learning!

---

# PART 9: QUICK REFERENCE CARD

## 9.1 Formula Cheat Sheet

### Dot Product
```
a · b = Σᵢ aᵢbᵢ = aᵀb = ||a|| ||b|| cos(θ)

Properties:
• Commutative: a · b = b · a
• Distributive: a · (b + c) = a · b + a · c
• Scalar: (ca) · b = c(a · b)
• Positive definite: a · a ≥ 0
```

### Norms
```
L1:  ||v||₁ = Σᵢ |vᵢ|
L2:  ||v||₂ = √(Σᵢ vᵢ²)
L∞:  ||v||∞ = max_i |vᵢ|
p:   ||v||ₚ = (Σᵢ |vᵢ|ᵖ)^(1/p)

Properties:
• ||v|| ≥ 0
• ||v|| = 0 ⟺ v = 0
• ||cv|| = |c| ||v||
• ||a + b|| ≤ ||a|| + ||b|| (triangle inequality)
```

### Angles & Orthogonality
```
θ = arccos((a·b)/(||a|| ||b||))

Orthogonal: a · b = 0
Parallel: a · b = ±||a|| ||b||
```

### Projections
```
Vector projection: proj_u(v) = ((v·u)/(u·u))u
Scalar projection: comp_u(v) = (v·u)/||u||
```

### Distances & Similarities
```
Euclidean: d(a,b) = ||a - b||₂
Manhattan: d(a,b) = ||a - b||₁

Cosine similarity: cos_sim(a,b) = (a·b)/(||a|| ||b||)
Cosine distance: cos_dist(a,b) = 1 - cos_sim(a,b)
```

### Normalization
```
Unit vector: v̂ = v/||v||
Property: ||v̂|| = 1
```

---

## 9.2 Quick Decision Guide

### Which Norm to Use?

**Use L2 (Euclidean) when:**
- Default choice
- Want to penalize large errors more
- Need smooth gradients
- Examples: MSE loss, ridge regression, gradient magnitude

**Use L1 (Manhattan) when:**
- Need sparse solutions
- Robust to outliers
- Feature selection needed
- Examples: Lasso regression, MAE loss

**Use L∞ (Maximum) when:**
- Worst-case analysis
- Adversarial robustness
- Uniform constraints

**Use Cosine Similarity when:**
- Direction matters more than magnitude
- High-dimensional sparse data
- Text/document similarity
- Normalized embeddings
- Examples: word2vec, recommendation systems

### Which Distance Metric?

| Data Type | Best Metric | Reason |
|-----------|-------------|---------|
| Dense, low-dimensional | Euclidean | Standard choice |
| Sparse, high-dimensional | Cosine | Magnitude-invariant |
| Categorical/binary | Hamming | Count differences |
| Ordinal | Manhattan | Preserves order |
| Embeddings (normalized) | Dot product | = Cosine similarity |

---

## 9.3 Common Mistakes & Solutions

### Mistake 1: Not Normalizing for Cosine Similarity
```python
# ❌ Wrong
sim = dot(a, b)  # Depends on magnitude!

# ✅ Correct
sim = dot(a, b) / (norm(a) * norm(b))

# ✅ Better (if doing many comparisons)
a_norm = normalize(a)
b_norm = normalize(b)
sim = dot(a_norm, b_norm)  # Faster!
```

### Mistake 2: Zero Vector Edge Cases
```python
# ❌ Wrong
def normalize(v):
    return v / norm(v)  # Division by zero!

# ✅ Correct
def normalize(v):
    n = norm(v)
    if n < 1e-10:
        return v  # or raise error
    return v / n
```

### Mistake 3: Numerical Precision in arccos
```python
# ❌ Wrong
cos_theta = dot(a, b) / (norm(a) * norm(b))
theta = math.acos(cos_theta)  # Error if |cos_theta| > 1

# ✅ Correct
cos_theta = dot(a, b) / (norm(a) * norm(b))
cos_theta = max(-1.0, min(1.0, cos_theta))  # Clamp
theta = math.acos(cos_theta)
```

### Mistake 4: Wrong Norm for Task
```python
# ❌ Suboptimal for text similarity
dist = euclidean_distance(doc1_vec, doc2_vec)

# ✅ Better
sim = cosine_similarity(doc1_vec, doc2_vec)
```

### Mistake 5: Inefficient Batch Operations
```python
# ❌ Slow (loop over pairs)
for i in range(n):
    for j in range(m):
        sims[i][j] = cosine_similarity(X[i], Y[j])

# ✅ Fast (vectorized)
X_norm = X / norm(X, axis=1, keepdims=True)
Y_norm = Y / norm(Y, axis=1, keepdims=True)
sims = X_norm @ Y_norm.T  # Matrix multiplication
```

---

## 9.4 Debugging Checklist

When your code doesn't work, check:

**Dimensions:**
- [ ] Vectors have same length for dot product?
- [ ] Broadcasting correct for batch operations?

**Numerical Issues:**
- [ ] Checked for division by zero?
- [ ] Handled zero vectors in normalization?
- [ ] Clamped values before arccos?
- [ ] Used appropriate tolerance for comparisons?

**Correctness:**
- [ ] Used correct formula (L1 vs L2)?
- [ ] Applied norm correctly (absolute values)?
- [ ] Normalized when needed for cosine similarity?

**Performance:**
- [ ] Vectorized operations instead of loops?
- [ ] Cached repeated computations (norms)?
- [ ] Used appropriate data structures?

**Edge Cases:**
- [ ] Tested with zero vectors?
- [ ] Tested with identical vectors?
- [ ] Tested with orthogonal vectors?
- [ ] Tested with opposite direction vectors?

---

## 9.5 Interview Prep: Key Questions & Answers

### Q1: "What is the geometric interpretation of dot product?"
**Answer**: The dot product a·b measures how much the vectors align. Geometrically, it equals ||a|| ||b|| cos(θ), where θ is the angle between them. It's the length of a times the length of b's projection onto a (or vice versa).

### Q2: "Why use cosine similarity instead of Euclidean distance?"
**Answer**: Cosine similarity is magnitude-invariant—it only cares about direction. This is crucial for:
- Text data where document length varies
- Sparse high-dimensional data
- When we want to compare patterns regardless of scale

Example: Documents with same topics but different lengths are similar by cosine but far by Euclidean distance.

### Q3: "Explain how a neural network neuron uses dot product."
**Answer**: A neuron computes z = w·x + b, where w is the weight vector and x is the input. The dot product w·x measures how much the input aligns with the learned weight pattern. If high, the weighted sum is large (before activation). The bias b shifts the decision boundary.

### Q4: "What's the difference between L1 and L2 regularization?"
**Answer**: 
- **L2 (Ridge)**: Penalty = λ||w||₂². Shrinks all weights proportionally toward zero. Smooth gradients. Doesn't produce exact zeros.
- **L1 (Lasso)**: Penalty = λ||w||₁. Produces sparse solutions—many weights become exactly zero. Enables feature selection. Subgradient at zero.

### Q5: "How does attention mechanism use dot product?"
**Answer**: Attention computes QK^T, which is a matrix of all pairwise dot products between query and key vectors. Each dot product measures similarity—high dot product means high attention weight. After softmax, these become probabilities for weighting the value vectors.

### Q6: "Why scale attention by √d_k?"
**Answer**: For large dimensions d_k, dot products of random vectors grow as √d_k. Without scaling, softmax gets values like exp(20), causing vanishing gradients. Dividing by √d_k keeps dot products around magnitude 1, maintaining stable gradients.

### Q7: "Prove the Cauchy-Schwarz inequality."
**Answer**: Consider ||a - tb||² ≥ 0 for any t. Expanding gives a quadratic in t that's always non-negative, so discriminant ≤ 0. This yields (a·b)² ≤ ||a||²||b||², thus |a·b| ≤ ||a|| ||b||.

### Q8: "When are two vectors orthogonal?"
**Answer**: When a·b = 0. Geometrically, θ = 90°. Orthogonal vectors are independent—knowing one tells you nothing about the other. In ML, orthogonal features are uncorrelated.

---

## 9.6 Python One-Liners

```python
import numpy as np

# Dot product
dot = np.dot(a, b)  # or a @ b

# Norms
l1_norm = np.linalg.norm(v, ord=1)
l2_norm = np.linalg.norm(v, ord=2)  # or just np.linalg.norm(v)
linf_norm = np.linalg.norm(v, ord=np.inf)

# Normalize
v_normalized = v / np.linalg.norm(v)

# Cosine similarity
cosine_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Angle
angle = np.arccos(np.clip(cosine_sim, -1, 1))

# Projection
projection = (np.dot(v, u) / np.dot(u, u)) * u

# Distance
euclidean_dist = np.linalg.norm(a - b)

# Batch cosine similarity (matrix X rows, Y rows)
X_norm = X / np.linalg.norm(X, axis=1, keepdims=True)
Y_norm = Y / np.linalg.norm(Y, axis=1, keepdims=True)
similarities = X_norm @ Y_norm.T
```

---

## 9.7 Visualization Code Snippets

```python
import matplotlib.pyplot as plt
import numpy as np

def plot_vectors_2d(vectors, labels=None, colors=None):
    """Visualize 2D vectors"""
    plt.figure(figsize=(8, 8))
    plt.axhline(y=0, color='k', linewidth=0.5)
    plt.axvline(x=0, color='k', linewidth=0.5)
    plt.grid(True, alpha=0.3)
    
    for i, v in enumerate(vectors):
        color = colors[i] if colors else f'C{i}'
        label = labels[i] if labels else f'v{i+1}'
        plt.arrow(0, 0, v[0], v[1], head_width=0.3, head_length=0.2,
                 fc=color, ec=color, label=label, linewidth=2)
    
    plt.legend()
    plt.axis('equal')
    plt.title('Vector Visualization')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()

def plot_dot_product_interpretation(a, b):
    """Visualize dot product as projection"""
    plt.figure(figsize=(10, 6))
    
    # Plot vectors
    plt.arrow(0, 0, a[0], a[1], head_width=0.3, head_length=0.2,
             fc='blue', ec='blue', label='a', linewidth=2)
    plt.arrow(0, 0, b[0], b[1], head_width=0.3, head_length=0.2,
             fc='red', ec='red', label='b', linewidth=2)
    
    # Plot projection
    proj = (np.dot(b, a) / np.dot(a, a)) * a
    plt.arrow(0, 0, proj[0], proj[1], head_width=0.2, head_length=0.15,
             fc='green', ec='green', label='proj_a(b)', linewidth=2, 
             linestyle='--')
    
    # Perpendicular line
    plt.plot([b[0], proj[0]], [b[1], proj[1]], 'g--', alpha=0.5)
    
    # Compute angle
    cos_theta = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    angle = np.degrees(np.arccos(np.clip(cos_theta, -1, 1)))
    
    plt.axhline(y=0, color='k', linewidth=0.5)
    plt.axvline(x=0, color='k', linewidth=0.5)
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    plt.legend()
    plt.title(f'Dot Product: a·b = {np.dot(a,b):.2f}, Angle = {angle:.1f}°')
    plt.show()

def plot_norm_comparison(v):
    """Visualize different norms"""
    norms = {
        'L1': np.linalg.norm(v, ord=1),
        'L2': np.linalg.norm(v, ord=2),
        'L∞': np.linalg.norm(v, ord=np.inf)
    }
    
    plt.figure(figsize=(10, 6))
    plt.bar(norms.keys(), norms.values(), color=['red', 'blue', 'green'])
    plt.title(f'Norm Comparison for v = {v}')
    plt.ylabel('Norm Value')
    plt.grid(True, alpha=0.3, axis='y')
    
    for i, (name, value) in enumerate(norms.items()):
        plt.text(i, value + 0.1, f'{value:.2f}', ha='center')
    
    plt.show()

# Example usage
a = np.array([3, 4])
b = np.array([1, 2])
plot_vectors_2d([a, b], labels=['a', 'b'])
plot_dot_product_interpretation(a, b)
plot_norm_comparison(a)
```

---

## 9.8 Performance Tips

### Tip 1: Precompute Norms
```python
# ❌ Slow (recomputes norms)
for i in range(n):
    for j in range(m):
        sim = dot(X[i], Y[j]) / (norm(X[i]) * norm(Y[j]))

# ✅ Fast (precompute)
X_norms = [norm(x) for x in X]
Y_norms = [norm(y) for y in Y]
for i in range(n):
    for j in range(m):
        sim = dot(X[i], Y[j]) / (X_norms[i] * Y_norms[j])
```

### Tip 2: Use Matrix Operations
```python
# ❌ Slow (Python loops)
result = [dot(a, b) for a, b in zip(X, Y)]

# ✅ Fast (NumPy vectorized)
result = np.sum(X * Y, axis=1)  # Element-wise then sum

# ✅ Even faster (BLAS)
result = np.einsum('ij,ij->i', X, Y)
```

### Tip 3: Normalize Once
```python
# ❌ Repeatedly normalizing
for query in queries:
    query_norm = normalize(query)
    for doc in documents:
        doc_norm = normalize(doc)
        sim = dot(query_norm, doc_norm)

# ✅ Normalize all once
queries_norm = [normalize(q) for q in queries]
docs_norm = [normalize(d) for d in documents]
for q_norm in queries_norm:
    for d_norm in docs_norm:
        sim = dot(q_norm, d_norm)
```

### Tip 4: Use Appropriate Data Types
```python
# For large datasets
X = np.array(data, dtype=np.float32)  # Half memory vs float64

# For very sparse data
from scipy.sparse import csr_matrix
X_sparse = csr_matrix(X)  # Efficient for mostly zeros
```

---

## 9.9 Testing Your Implementation

```python
import numpy as np

def test_vector_ops():
    """Unit tests for vector operations"""
    
    # Test 1: Dot product
    a = [1, 2, 3]
    b = [4, 5, 6]
    expected = 1*4 + 2*5 + 3*6  # 32
    result = VectorOps.dot(a, b)
    assert abs(result - expected) < 1e-10, f"Dot product failed: {result} != {expected}"
    
    # Test 2: Orthogonality
    a = [1, 0]
    b = [0, 1]
    assert VectorOps.are_orthogonal(a, b), "Orthogonality check failed"
    
    # Test 3: Normalization
    a = [3, 4]
    a_norm = VectorOps.normalize(a)
    result_norm = VectorOps.norm(a_norm, p=2)
    assert abs(result_norm - 1.0) < 1e-10, f"Normalization failed: norm = {result_norm}"
    
    # Test 4: Projection
    v = [2, 2]
    u = [1, 0]
    proj = VectorOps.project_onto(v, u)
    expected = [2, 0]
    assert np.allclose(proj, expected), f"Projection failed: {proj} != {expected}"
    
    # Test 5: Cosine similarity
    a = [1, 0]
    b = [0, 1]
    sim = VectorOps.cosine_similarity(a, b)
    assert abs(sim) < 1e-10, f"Cosine similarity failed: {sim} != 0"
    
    # Test 6: Angle
    a = [1, 1]
    b = [1, 0]
    angle = VectorOps.angle_between(a, b, degrees=True)
    assert abs(angle - 45) < 1e-6, f"Angle failed: {angle} != 45"
    
    print("✅ All tests passed!")

# Run tests
test_vector_ops()
```

---

## 9.10 Where to Go From Here

### Immediate Next Steps (This Week)
1. ✅ Complete all practice problems in this document
2. ✅ Implement vector operations library from scratch
3. ✅ Apply to real dataset (MNIST, word embeddings)
4. ✅ Visualize concepts in 2D/3D

### Short Term (Next 2 Weeks)
1. Master **matrices** (Section 2.1-2.2)
2. Learn **Gaussian elimination** 
3. Understand **matrix decompositions** (LU, QR)
4. Connect back to vectors and inner products

### Medium Term (Next Month)
1. Study **eigenvalues and eigenvectors**
2. Master **SVD** (Singular Value Decomposition)
3. Implement **PCA** from scratch
4. Apply to real ML projects

### Long Term (Next 3 Months)
1. Advanced topics: **spectral theory**, **tensor operations**
2. Study **numerical linear algebra**
3. Implement **neural networks** using only linear algebra
4. Contribute to **open-source ML libraries**

---

# 🎓 FINAL WORDS

You've just completed one of the **most important** sections in your AI/ML journey!

## What Makes This Section Special?

**Inner products and norms aren't just math**—they are:
- The foundation of neural networks (every neuron uses dot product)
- The core of attention mechanisms (Q·K^T)
- The basis of similarity comparisons (cosine similarity)
- The measure of model complexity (regularization)
- The guide for optimization (gradient norms)

## Your Achievement

You now understand these concepts at **three levels**:
1. **Mathematical**: Rigorous definitions and proofs
2. **Computational**: Efficient implementations
3. **Applied**: Real ML applications and intuition

This is **rare** and **valuable**!

## Moving Forward

Remember:
- **Practice daily**: 15-20 minutes keeps skills sharp
- **Connect concepts**: Link new topics back to this foundation
- **Build projects**: Apply to real problems
- **Teach others**: Best way to solidify understanding

## The Big Picture

```
Section 1.1: Vectors & Operations
    ↓
Section 1.2: Inner Products & Norms ← YOU ARE HERE ✓
    ↓
Section 1.3-1.4: Span, Independence, Basis
    ↓
Section 2: Matrices & Transformations
    ↓
Section 3: Eigenvalues & SVD
    ↓
Everything in Machine Learning!
```

Every concept builds on what you learned here.

---

## 🚀 You're Ready!

**Next up**: Linear Independence, Span, and Basis

These will use **everything** you learned about inner products:
- Testing independence: Check if dot products form dependent sets
- Orthogonal bases: Vectors with dot product = 0
- Gram-Schmidt: Uses projections to orthonormalize

**Stay curious. Keep coding. Build amazing AI!**

---

*End of Section 1.2: Inner Products & Norms*

**Total concepts mastered**: 40+  
**Formulas learned**: 25+  
**Code implementations**: 15+  
**ML applications**: 10+  

**You're doing great! Keep going! 🌟**||user1||₂ = √(25 + 9 + 0 + 16 + 4) = √54 ≈ 7.35
||user2||₂ = √(16 + 4 + 0 + 9 + 1) = √30 ≈ 5.48

cos_sim = 40 / (7.35 × 5.48) ≈ 0.993

Answer: Use COSINE SIMILARITY
- Captures similar preferences (0.993 ≈ 1)
- Euclidean distance misleading (magnitudes differ)
- Cosine is magnitude-invariant (user rates consistently lower)
```

---

# PART 6: ADVANCED TOPICS & EXTENSIONS

## 6.1 Cauchy-Schwarz Inequality

### The Inequality

**Statement**:
```
|a · b| ≤ ||a|| ||b||

Equality holds ⟺ a and b are parallel (a = cb)
```

### Proof Sketch

```
Consider: ||a - tb||² ≥ 0 for any scalar t

Expand:
||a - tb||² = (a - tb) · (a - tb)
            = a·a - 2t(a·b) + t²(b·b)
            = ||a||² - 2t(a·b) + t²||b||²

This is quadratic in t, always ≥ 0
Therefore discriminant ≤ 0:

[2(a·b)]² - 4||a||²||b||² ≤ 0
4(a·b)² ≤ 4||a||²||b||²
(a·b)² ≤ ||a||²||b||²
|a·b| ≤ ||a|| ||b|| ✓
```

### Why It Matters

**1. Validates geometric interpretation**:
```
a · b = ||a|| ||b|| cos(θ)

Since |cos(θ)| ≤ 1:
|a · b| = ||a|| ||b|| |cos(θ)| ≤ ||a|| ||b|| ✓
```

**2. Proves triangle inequality**:
```
||a + b||² = (a+b)·(a+b)
           = ||a||² + 2(a·b) + ||b||²
           ≤ ||a||² + 2||a|| ||b|| + ||b||²  (by C-S)
           = (||a|| + ||b||)²

Therefore: ||a + b|| ≤ ||a|| + ||b||
```

**3. Bounds for optimization**:
```
In ML, ensures dot products are bounded
Important for numerical stability
```

---

## 6.2 Inner Product Spaces (Generalization)

### General Inner Product

**Definition**: An inner product ⟨·,·⟩ must satisfy:
1. **Linearity**: ⟨au + bv, w⟩ = a⟨u,w⟩ + b⟨v,w⟩
2. **Symmetry**: ⟨u, v⟩ = ⟨v, u⟩
3. **Positive definite**: ⟨v, v⟩ ≥ 0, equals 0 only if v = 0

Standard dot product is one example!

### Other Inner Products

**1. Weighted Inner Product**:
```
⟨a, b⟩_W = aᵀWb where W is positive definite matrix

Example: W = [2  0]
             [0  3]

⟨[1,2], [3,4]⟩_W = [1 2][2 0][3] = [1 2][6 ] = 6 + 24 = 30
                         [0 3][4]       [12]
```

**2. Function Inner Product**:
```
⟨f, g⟩ = ∫ₐᵇ f(x)g(x) dx

Example: f(x) = x, g(x) = x² on [0,1]
⟨f, g⟩ = ∫₀¹ x · x² dx = ∫₀¹ x³ dx = [x⁴/4]₀¹ = 1/4
```

**3. Matrix Inner Product (Frobenius)**:
```
⟨A, B⟩_F = trace(AᵀB) = Σᵢⱼ AᵢⱼBᵢⱼ

Example: A = [1 2], B = [5 6]
             [3 4]      [7 8]

⟨A, B⟩_F = 1(5) + 2(6) + 3(7) + 4(8) = 70
```

### Induced Norm

**Any inner product induces a norm**:
```
||v|| = √⟨v, v⟩

For standard inner product: ||v||₂ = √(v · v)
For weighted: ||v||_W = √(vᵀWv)
```

---

## 6.3 Orthogonal Projections (Preview)

### Projection onto Subspace

**Given**: Subspace W spanned by orthonormal vectors {u₁, u₂, ..., uₖ}

**Projection of v onto W**:
```
proj_W(v) = ⟨v, u₁⟩u₁ + ⟨v, u₂⟩u₂ + ... + ⟨v, uₖ⟩uₖ
          = Σᵢ (v · uᵢ)uᵢ
```

**Example** (2D plane in 3D):
```
W spanned by: u₁ = [1, 0, 0], u₂ = [0, 1, 0]  (xy-plane)
v = [2, 3, 5]

proj_W(v) = (v·u₁)u₁ + (v·u₂)u₂
          = 2[1,0,0] + 3[0,1,0]
          = [2, 3, 0]

This is the "shadow" of v on the xy-plane!
```

**Connection to PCA**: Principal components are orthogonal projection directions

---

## 6.4 Gram-Schmidt Process (Preview)

### Goal: Orthonormalize Basis

**Given**: Linearly independent vectors {v₁, v₂, ..., vₖ}

**Output**: Orthonormal vectors {u₁, u₂, ..., uₖ}

**Algorithm**:
```
u₁ = v₁ / ||v₁||

For i = 2 to k:
    w_i = v_i - Σⱼ₌₁ⁱ⁻¹ (v_i · u_j)u_j  (remove components along previous u's)
    u_i = w_i / ||w_i||  (normalize)
```

### Example (2D)

```
v₁ = [3, 4]
v₂ = [1, 7]

Step 1: Normalize v₁
u₁ = v₁/||v₁|| = [3,4]/5 = [0.6, 0.8]

Step 2: Remove u₁ component from v₂
v₂ · u₁ = (1)(0.6) + (7)(0.8) = 0.6 + 5.6 = 6.2
w₂ = v₂ - 6.2u₁
   = [1, 7] - 6.2[0.6, 0.8]
   = [1, 7] - [3.72, 4.96]
   = [-2.72, 2.04]

Step 3: Normalize w₂
||w₂|| = √(2.72² + 2.04²) ≈ 3.4
u₂ = [-2.72, 2.04]/3.4 ≈ [-0.8, 0.6]

Verify orthogonality:
u₁ · u₂ = (0.6)(-0.8) + (0.8)(0.6) = -0.48 + 0.48 = 0 ✓
```

**Connection to ML**: QR decomposition, orthogonal initialization in neural networks

---

## 6.5 Kernel Trick (Advanced)

### Implicit High-Dimensional Inner Products

**Idea**: Compute inner products in high-dimensional space without explicit transformation

**Polynomial Kernel**:
```
K(x, y) = (x · y + 1)²

This computes inner product in transformed space without transformation!

Example: x = [x₁, x₂], y = [y₁, y₂]

Explicit transformation: φ(x) = [x₁², √2x₁x₂, x₂², √2x₁, √2x₂, 1]
⟨φ(x), φ(y)⟩ = x₁²y₁² + 2x₁x₂y₁y₂ + x₂²y₂² + 2x₁y₁ + 2x₂y₂ + 1

Kernel trick: K(x,y) = (x₁y₁ + x₂y₂ + 1)²
                     = (x·y + 1)²
                     = same result!

Computation: O(d) instead of O(d²)
```

**RBF (Gaussian) Kernel**:
```
K(x, y) = exp(-γ||x - y||₂²)

Implicitly maps to infinite-dimensional space!
```

**Connection to ML**: SVMs, kernel methods, Gaussian processes

---

# PART 7: COMPLETE CODE LIBRARY

## 7.1 Comprehensive Implementation

```python
import math
import numpy as np
from typing import List, Union, Tuple

class VectorOps:
    """Complete vector operations library"""
    
    # ========== DOT PRODUCT ==========
    
    @staticmethod
    def dot(a: List[float], b: List[float]) -> float:
        """Compute dot product a · b"""
        if len(a) != len(b):
            raise ValueError("Vectors must have same length")
        return sum(ai * bi for ai, bi in zip(a, b))
    
    @staticmethod
    def angle_between(a: List[float], b: List[float], 
                      degrees: bool = True) -> float:
        """Compute angle between vectors"""
        dot_prod = VectorOps.dot(a, b)
        norm_a = VectorOps.norm(a, p=2)
        norm_b = VectorOps.norm(b, p=2)
        
        if norm_a == 0 or norm_b == 0:
            raise ValueError("Cannot compute angle with zero vector")
        
        cos_theta = dot_prod / (norm_a * norm_b)
        cos_theta = max(-1.0, min(1.0, cos_theta))  # Clamp for numerical stability
        
        theta_rad = math.acos(cos_theta)
        return math.degrees(theta_rad) if degrees else theta_rad
    
    @staticmethod
    def are_orthogonal(a: List[float], b: List[float], 
                       tol: float = 1e-10) -> bool:
        """Check if vectors are orthogonal (perpendicular)"""
        return abs(VectorOps.dot(a, b)) < tol
    
    @staticmethod
    def are_parallel(a: List[float], b: List[float], 
                     tol: float = 1e-10) -> bool:
        """Check if vectors are parallel"""
        angle = VectorOps.angle_between(a, b, degrees=False)
        return angle < tol or abs(angle - math.pi) < tol
    
    # ========== PROJECTIONS ==========
    
    @staticmethod
    def project_onto(v: List[float], u: List[float]) -> List[float]:
        """Project vector v onto vector u"""
        dot_vu = VectorOps.dot(v, u)
        dot_uu = VectorOps.dot(u, u)
        
        if dot_uu < 1e-10:
            raise ValueError("Cannot project onto zero vector")
        
        scalar = dot_vu / dot_uu
        return [scalar * ui for ui in u]
    
    @staticmethod
    def scalar_projection(v: List[float], u: List[float]) -> float:
        """Scalar projection of v onto u (length of projection)"""
        dot_vu = VectorOps.dot(v, u)
        norm_u = VectorOps.norm(u, p=2)
        
        if norm_u < 1e-10:
            raise ValueError("Cannot project onto zero vector")
        
        return dot_vu / norm_u
    
    # ========== NORMS ==========
    
    @staticmethod
    def norm(v: List[float], p: Union[int, float, str] = 2) -> float:
        """
        Compute p-norm of vector
        
        Args:
            v: Vector
            p: Norm type (1, 2, 'inf', or any p >= 1)
        """
        if p == 1:
            return sum(abs(vi) for vi in v)
        elif p == 2:
            return math.sqrt(sum(vi**2 for vi in v))
        elif p == 'inf' or p == float('inf'):
            return max(abs(vi) for vi in v) if v else 0
        elif p >= 1:
            return sum(abs(vi)**p for vi in v)**(1/p)
        else:
            raise ValueError("p must be >= 1 or 'inf'")
    
    @staticmethod
    def normalize(v: List[float], p: Union[int, float, str] = 2) -> List[float]:
        """Normalize vector to unit length"""
        norm = VectorOps.norm(v, p)
        
        if norm < 1e-10:
            return v  # Cannot normalize zero vector
        
        return [vi / norm for vi in v]
    
    # ========== DISTANCES ==========
    
    @staticmethod
    def euclidean_distance(a: List[float], b: List[float]) -> float:
        """L2 distance between vectors"""
        diff = [ai - bi for ai, bi in zip(a, b)]
        return VectorOps.norm(diff, p=2)
    
    @staticmethod
    def manhattan_distance(a: List[float], b: List[float]) -> float:
        """L1 distance between vectors"""
        diff = [ai - bi for ai, bi in zip(a, b)]
        return VectorOps.norm(diff, p=1)
    
    @staticmethod
    def cosine_similarity(a: List[float], b: List[float]) -> float:
        """
        Cosine similarity: (a·b)/(||a|| ||b||)
        Returns value in [-1, 1]
        """
        dot_prod = VectorOps.dot(a, b)
        norm_a = VectorOps.norm(a, p=2)
        norm_b = VectorOps.norm(b, p=2)
        
        if norm_a < 1e-10 or norm_b < 1e-10:
            return 0.0
        
        return dot_prod / (norm_a * norm_b)
    
    @staticmethod
    def cosine_distance(a: List[float], b: List[float]) -> float:
        """Cosine distance: 1 - cosine_similarity"""
        return 1.0 - VectorOps.cosine_similarity(a, b)
    
    # ========== UTILITIES ==========
    
    @staticmethod
    def add(a: List[float], b: List[float]) -> List[float]:
        """Vector addition"""
        return [ai + bi for ai, bi in zip(a, b)]
    
    @staticmethod
    def subtract(a: List[float], b: List[float]) -> List[float]:
        """Vector subtraction"""
        return [ai - bi for ai, bi in zip(a, b)]
    
    @staticmethod
    def scale(c: float, v: List[float]) -> List[float]:
        """Scalar multiplication"""
        return [c * vi for vi in v]
    
    @staticmethod
    def linear_combination(coeffs: List[float], 
                          vectors: List[List[float]]) -> List[float]:
        """Compute linear combination: c1*v1 + c2*v2 + ..."""
        if len(coeffs) != len(vectors):
            raise ValueError("Number of coefficients must match number of vectors")
        
        result = [0.0] * len(vectors[0])
        for c, v in zip(coeffs, vectors):
            for i, vi in enumerate(v):
                result[i] += c * vi
        
        return result
    
    # ========== ML OPERATIONS ==========
    
    @staticmethod
    def clip_gradient(grad: List[float], max_norm: float) -> List[float]:
        """Clip gradient by norm"""
        grad_norm = VectorOps.norm(grad, p=2)
        
        if grad_norm > max_norm:
            scale = max_norm / grad_norm
            return [g * scale for g in grad]
        
        return grad
    
    @staticmethod
    def l2_regularization_penalty(weights: List[float], 
                                   lambda_: float) -> float:
        """Compute L2 regularization penalty: λ||w||²"""
        return lambda_ * VectorOps.norm(weights, p=2)**2
    
    @staticmethod
    def l1_regularization_penalty(weights: List[float], 
                                   lambda_: float) -> float:
        """Compute L1 regularization penalty: λ||w||₁"""
        return lambda_ * VectorOps.norm(weights, p=1)


# ========== DEMONSTRATION & TESTS ==========

def demonstrate_all():
    """Demonstrate all operations with examples"""
    
    print("=" * 60)
    print("VECTOR OPERATIONS DEMONSTRATION")
    print("=" * 60)
    
    # Test vectors
    a = [3, 4]
    b = [1, 2]
    c = [4, 3]  # Orthogonal to [3, -4]
    
    print("\n1. DOT PRODUCT")
    print(f"a = {a}, b = {b}")
    print(f"a · b = {VectorOps.dot(a, b)}")
    print(f"Expected: (3)(1) + (4)(2) = 11 ✓")
    
    print("\n2. NORMS")
    print(f"||a||₁ = {VectorOps.norm(a, p=1)}")  # 7
    print(f"||a||₂ = {VectorOps.norm(a, p=2)}")  # 5
    print(f"||a||∞ = {VectorOps.norm(a, p='inf')}")  # 4
    
    print("\n3. ANGLES")
    angle = VectorOps.angle_between(a, b)
    print(f"Angle between a and b: {angle:.2f}°")
    
    print("\n4. ORTHOGONALITY")
    d = [3, -4]
    e = [4, 3]
    print(f"d = {d}, e = {e}")
    print(f"d · e = {VectorOps.dot(d, e)}")
    print(f"Are orthogonal? {VectorOps.are_orthogonal(d, e)}")
    
    print("\n5. PROJECTION")
    u = [3, 0]  # x-axis
    v = [2, 2]
    proj = VectorOps.project_onto(v, u)
    print(f"Project {v} onto {u}: {proj}")
    print(f"Expected: [2, 0] ✓")
    
    print("\n6. NORMALIZATION")
    v_norm = VectorOps.normalize(a)
    print(f"Normalize {a}: {[round(x, 2) for x in v_norm]}")
    print(f"Norm of normalized: {VectorOps.norm(v_norm, p=2):.6f}")
    
    print("\n7. DISTANCES")
    print(f"Euclidean distance: {VectorOps.euclidean_distance(a, b):.3f}")
    print(f"Manhattan distance: {VectorOps.manhattan_distance(a, b):.3f}")
    print(f"Cosine similarity: {VectorOps.cosine_similarity(a, b):.3f}")
    
    print("\n8. GRADIENT CLIPPING")
    large_grad = [5, 10, 15]
    print(f"Original gradient: {large_grad}")
    print(f"||grad||₂ = {VectorOps.norm(large_grad, p=2):.2f}")
    clipped = VectorOps.clip_gradient(large_grad, max_norm=5.0)
    print(f"Clipped gradient: {[round(x, 2) for x in clipped]}")
    print(f"||clipped||₂ = {VectorOps.norm(clipped, p=2):.2f}")
    
    print("\n9. REGULARIZATION")
    weights = [1, 2, 3, 4]
    l2_penalty = VectorOps.l2_regularization_penalty(weights, lambda_=0.01)
    l1_penalty = VectorOps.l1_regularization_penalty(weights, lambda_=0.01)
    print(f"Weights: {weights}")
    print(f"L2 penalty (λ=0.01): {l2_penalty:.4f}")
    print(f"L1 penalty (λ=0.01): {l1_penalty:.4f}")
    
    print("\n" + "=" * 60)
    print("ALL OPERATIONS DEMONSTRATED SUCCESSFULLY!")
    print("=" * 60)


# ========== ML APPLICATION EXAMPLES ==========

def ml_example_word_similarity():
    """Example: Word embeddings and similarity"""
    print("\n" + "=" * 60)
    print("ML APPLICATION: WORD EMBEDDINGS")
    print("=" * 60)
    
    # Simplified 3D word embeddings
    embeddings = {
        'king': [0.5, 0.8, 0.2],
        'queen': [0.4, 0.7, 0.3],
        'man': [0.6, -0.2, 0.1],
        'woman': [0.5, -0.3, 0.2],
        'cat': [0.1, 0.3, 0.9],
        'dog': [0.2, 0.4, 0.8]
    }
    
    print("\nWord Embeddings (3D):")
    for word, vec in embeddings.items():
        print(f"  {word:8s}: {vec}")
    
    print("\nSimilarities:")
    pairs = [('king', 'queen'), ('king', 'man'), ('cat', 'dog'), ('king', 'cat')]
    
    for word1, word2 in pairs:
        sim = VectorOps.cosine_similarity(embeddings[word1], embeddings[word2])
        print(f"  sim({word1:6s}, {word2:6s}) = {sim:.3f}")
    
    print("\nVector Arithmetic: king - man + woman ≈ queen")
    result = VectorOps.linear_combination(
        [1, -1, 1],
        [embeddings['king'], embeddings['man'], embeddings['woman']]
    )
    print(f"  Result: {[round(x, 2) for x in result]}")
    print(f"  Queen:  {embeddings['queen']}")
    print(f"  Similarity: {VectorOps.cosine_similarity(result, embeddings['queen']):.3f}")


def ml_example_clustering():
    """Example: k-means clustering distance computation"""
    print("\n" + "=" * 60)
    print("ML APPLICATION: K-MEANS CLUSTERING")
    print("=" * 60)
    
    # Sample data points
    points = {
        'A': [1, 1],
        'B': [1.5, 2],
        'C': [5, 8],
        'D': [8, 8],
        'E': [1, 0.5]
    }
    
    # Initial centroids
    centroids = {
        'Cluster 1': [1, 1],
        'Cluster 2': [8, 8]
    }
    
    print("\nData points:")
    for name, point in points.items():
        print(f"  {name}: {point}")
    
    print("\nCentroids:")
    for name, centroid in centroids.items():
        print(f"  {name}: {centroid}")
    
    print("\nAssignments (using Euclidean distance):")
    for point_name, point in points.items():
        distances = {}
        for cluster_name, centroid in centroids.items():
            dist = VectorOps.euclidean_distance(point, centroid)
            distances[cluster_name] = dist
        
        assigned = min(distances, key=distances.get)
        print(f"  {point_name}: {distances} → {assigned}")


if __name__ == "__main__":
    # Run all demonstrations
    demonstrate_all()
    ml_example_word_similarity()
    ml_example_clustering()
```

---

# PART 8: FINAL SUMMARY & NEXT STEPS

## 8.1 What You've Learned

### Core Concepts Mastered
✅ **Dot Product**: Algebraic definition, geometric interpretation, properties
✅ **Norms**: L1, L2, L∞, p-norm, their meanings and applications  
✅ **Angles**: Computing angles between vectors using dot product
✅ **Orthogonality**: Detecting perpendicular vectors
✅ **Projections**: Vector projections and their applications
✅ **Normalization**: Creating unit vectors
✅ **Distances**: Euclidean, Manhattan, cosine distance
✅ **Cosine Similarity**: Magnitude-invariant comparison

### ML Applications Covered
✅ Neural network forward pass (dot products)
✅ Attention mechanism (QKᵀ)
✅ Word embeddings (cosine similarity)
✅ Regularization (L1/L2 penalties)
✅ Loss functions (MSE, MAE)
✅ Gradient clipping (norm-based)
✅ Clustering (distance metrics)

---

## 8.2 Connection to Next Topics

### You're Now Ready For:

**1. Linear Independence & Basis** (Section 1.3-1.4)
- Uses: Dot product to test independence
- Orthogonal bases use dot product = 0
- Gram-Schmidt uses projections

**2. Matrices** (Section 2)
- Matrix-vector multiplication = dot products
- Matrix norms extend vector norms
- Orthogonal matrices preserve dot products

**3. Eigenvalues** (Section 3)
- Uses: dot products in power iteration
- Rayleigh quotient: (Av · v)/(v · v)

**4. SVD & PCA** (Section 3.3)
- Principal components maximize variance (norm)
- Orthogonal projections onto components
- Uses all concepts from this section!

---

## 8.3 Practice Recommendations

### Daily Practice (15-20 minutes)
1. Compute 2-3 dot products by hand
2. Calculate norms (L1, L2) for given vectors
3. Find angles between vectors
4. Normalize vectors

### Weekly Exercises
1. Implement one new function from scratch
2. Solve 5-10 problems from textbook
3. Apply to ML dataset (cosine similarity, clustering)
4. Visualize in 2D/3D (matplotlib)

### Projects to Solidify Understanding
1. **Word similarity search** using cosine similarity
2. **k-NN classifier** with different distance metrics
3. **Gradient descent** with gradient clipping
4. **Document clustering** using cosine distance

---

## 8.4 Common Exam/Interview Questions

### Conceptual Questions
Q: "What does dot product measure?"
A: Alignment/similarity; projection of one vector onto another

Q: "When should you use cosine vs Euclidean distance?"
A: Cosine for direction (text, sparse data), Euclidean for magnitude matters

Q: "Why normalize embeddings?"
A: Make dot product = cosine similarity, remove magnitude bias

### Computational Questions
Q: "Compute angle between [1,1] and [1,0]"
A: cos(θ) = 1/√2, θ = 45°

Q: "Are [3,4] and [4,-3] orthogonal?"
A: Yes, (3)(4) + (4)(-3) = 0

### ML Application Questions
Q: "How does a neuron compute its output?"
A: z = w·x + b (dot product), then activation

Q: "Why scale attention by √dₖ?"
A: Prevent large dot products, stabilize gradients

---

## 8.5 Resources for Further Learning

### Books
- **Strang**: "Introduction to Linear Algebra" (Applied)
- **Axler**: "Linear Algebra Done Right" (Theoretical)
- **Goodfellow et al.**: "Deep Learning" Chapter 2

### Online
- **3Blue1Brown**: Essence of Linear Algebra (Videos 8-10)
- **Khan Academy**: Dot products and vectors
- **MIT OCW 18.06**: Lectures 9-11

### Practice Problems
- **Strang**: Chapter 1 exercises 20-40
- **Axler**: Chapter 6 exercises on inner products
- **LeetCode**: Vector/matrix problems

---

## 8.6 Self-Assessment Checklist

Before moving to next section, you should be able to:

**Computation** (Without calculator):
- [ ] Compute dot product of any 2-3D vectors
- [ ] Calculate L1, L2, L∞ norms
- [ ] Find angle between vectors
- [ ] Normalize vectors to unit length
- [ ] Project one vector onto another
- [ ] Check orthogonality

**Understanding**:
- [ ] Explain geometric meaning of dot product
- [ ] Describe when vectors are orthogonal
- [ ] Explain why cosine similarity is useful
- [ ] Understand triangle inequality
- [ ] Know difference between L1 and L2

**Implementation**:
- [ ] Code all operations from scratch
- [ ] Implement without NumPy first
- [ ] Handle edge cases (zero vectors)
- [ ] Test with known examples

**ML Applications**:
- [ ] Explain neuron computation using dot product
- [ ] Describe attention mechanism
- [ ] Use cosine similarity for embeddings
- [ ] Apply gradient clipping
- [ ] Choose appropriate distance metric

---

## 🎉 CONGRATULATIONS!

You've completed a comprehensive deep dive into **Inner Products & Norms**!

You now understand:
- ✅ The mathematical foundations (dot product, norms)
- ✅ Geometric interpretations (angles, projections)
- ✅ Practical computations (distances, similarities)
- ✅ Real ML applications (neural networks, attention, embeddings)
- ✅ Implementation details (efficient code, edge cases)

**These# Inner Products & Norms: Complete Guide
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
||user1||₂ = √(25 + 9 + 0 + 16 + 4)