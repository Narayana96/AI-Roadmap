# Vectors, Basis & Linear Algebra in Real AI/ML Applications

**Understanding how mathematical concepts translate to practical ML systems**

---

## 🎯 Overview: The Connection

In machine learning:
- **Every data point = vector**
- **Every feature = dimension**
- **Basis vectors = coordinate system for data**
- **Transformations = learned functions**

Let's explore each application with real examples and math!

---

# 1. FEATURE VECTORS IN MACHINE LEARNING

## 1.1 What is a Feature Vector?

**Mathematical Definition**:
A feature vector **x ∈ ℝⁿ** represents a data sample with n features:

```
x = [x₁, x₂, ..., xₙ]ᵀ
```

## 1.2 Real Example: House Price Prediction

### Data Representation

**Raw Data** (one house):
- Size: 1500 sq ft
- Bedrooms: 3
- Age: 10 years
- Distance to city: 5 miles

**Feature Vector Representation**:
```
x = [1500]   ← size
    [3   ]   ← bedrooms  
    [10  ]   ← age
    [5   ]   ← distance
```

Mathematically: **x ∈ ℝ⁴** (4-dimensional space)

### The Basis Perspective

**Standard Basis** in ℝ⁴:
```
e₁ = [1, 0, 0, 0]ᵀ  ← "pure size" direction
e₂ = [0, 1, 0, 0]ᵀ  ← "pure bedrooms" direction
e₃ = [0, 0, 1, 0]ᵀ  ← "pure age" direction
e₄ = [0, 0, 0, 1]ᵀ  ← "pure distance" direction
```

**Your house as linear combination**:
```
x = 1500·e₁ + 3·e₂ + 10·e₃ + 5·e₄
```

**Coordinates relative to standard basis**: [1500, 3, 10, 5]

### Linear Model (Linear Regression)

**Model**: y = wᵀx + b

Where:
- **w = [w₁, w₂, w₃, w₄]ᵀ** = weight vector (learned parameters)
- **b** = bias term
- **y** = predicted house price

**Mathematical expansion**:
```
y = w₁x₁ + w₂x₂ + w₃x₃ + w₄x₄ + b
  = w₁(1500) + w₂(3) + w₃(10) + w₄(5) + b
```

**Example with learned weights**:
```
w = [200  ]  ← $200 per sq ft
    [15000]  ← $15,000 per bedroom
    [-2000]  ← -$2,000 per year (depreciation)
    [-3000]  ← -$3,000 per mile from city
    
b = 50000    ← base price

y = 200(1500) + 15000(3) + (-2000)(10) + (-3000)(5) + 50000
  = 300,000 + 45,000 - 20,000 - 15,000 + 50,000
  = $360,000
```

### Dataset as Matrix

**Multiple houses** (batch of data):
```
X = [x₁ᵀ]   [1500  3  10  5]
    [x₂ᵀ] = [2000  4  5   3]  ← Each row is one house
    [x₃ᵀ]   [1200  2  15  8]
    [...]   [................]
    
X ∈ ℝⁿˣ⁴  where n = number of houses
```

**Batch prediction** (matrix-vector multiplication):
```
Y = Xw + b

  = [1500  3  10  5]   [200  ]       [50000]
    [2000  4  5   3] · [15000]   +   [50000]
    [1200  2  15  8]   [-2000]       [50000]
                       [-3000]

Result: Y = [360000]  ← predictions for all houses
            [425000]
            [299000]
```

**This is why matrix multiplication matters in ML!**

---

# 2. WORD EMBEDDINGS (Word2Vec, GloVe)

## 2.1 The Problem: Representing Words

**Challenge**: Computers don't understand "king" or "queen"
**Solution**: Represent words as vectors in continuous space

## 2.2 One-Hot Encoding (Initial Representation)

**Vocabulary**: {king, queen, man, woman, royal}

**One-hot vectors** (standard basis vectors):
```
king   = [1, 0, 0, 0, 0]ᵀ = e₁
queen  = [0, 1, 0, 0, 0]ᵀ = e₂
man    = [0, 0, 1, 0, 0]ᵀ = e₃
woman  = [0, 0, 0, 1, 0]ᵀ = e₄
royal  = [0, 0, 0, 0, 1]ᵀ = e₅
```

**Problems**:
- High dimensional (vocab size = 50,000+)
- No semantic relationship: king · queen = 0 (orthogonal!)
- Sparse (mostly zeros)

## 2.3 Word Embeddings (Dense Representation)

**Goal**: Map words to dense, low-dimensional vectors

**Word2Vec/GloVe**: Learn embeddings ∈ ℝᵈ (typically d = 50-300)

### Example Embeddings (d=3 for visualization)

```
king   = [0.5,  0.8,  0.2]ᵀ
queen  = [0.4,  0.7,  0.3]ᵀ
man    = [0.6, -0.2,  0.1]ᵀ
woman  = [0.5, -0.3,  0.2]ᵀ
royal  = [0.1,  0.9,  0.0]ᵀ
```

**Key property**: Semantic similarity captured by **cosine similarity**!

### Cosine Similarity

**Formula**:
```
similarity(a, b) = (a · b) / (||a|| ||b||) = cos(θ)
```

**Example**: Similarity between "king" and "queen"
```
king · queen = (0.5)(0.4) + (0.8)(0.7) + (0.2)(0.3)
             = 0.2 + 0.56 + 0.06
             = 0.82

||king|| = √(0.5² + 0.8² + 0.2²) = 0.97
||queen|| = √(0.4² + 0.7² + 0.3²) = 0.86

cos(θ) = 0.82 / (0.97 × 0.86) = 0.98 ≈ 1

θ ≈ 11° → Very similar!
```

Compare with "king" and "woman": θ ≈ 70° → Less similar

## 2.4 The Famous Vector Arithmetic

**King - Man + Woman ≈ Queen**

**Mathematical notation**:
```
v_king - v_man + v_woman ≈ v_queen

[0.5 ]   [0.6 ]   [0.5 ]   [0.4 ]
[0.8 ] - [-0.2] + [-0.3] = [1.3 ] ≈ [0.7] (after normalization)
[0.2 ]   [0.1 ]   [0.2 ]   [0.3 ]   [0.3]
```

**Why it works**: 
- "King" has components: [royalty + male + person]
- Subtract "man" (male): removes male component
- Add "woman" (female): adds female component
- Result has: [royalty + female] → "Queen"!

**Vector space structure**: Linear relationships capture semantic relationships

### Change of Basis Interpretation

**Original space**: One-hot encoding (standard basis)
**Learned space**: Semantic basis where:
- Basis vector 1 ≈ "gender" dimension
- Basis vector 2 ≈ "royalty" dimension  
- Basis vector 3 ≈ "age/time" dimension

**Transformation**: E: ℝ|vocab| → ℝᵈ (embedding matrix)

```
E ∈ ℝᵈˣ|vocab|   (e.g., 300 × 50000)

v_word = E · one_hot_word
```

**Each column of E** is an embedding vector!

---

# 3. DATA POINTS IN N-DIMENSIONAL SPACE

## 3.1 MNIST Digit Classification

**Problem**: Classify handwritten digits (0-9)

### Data Representation

**Image**: 28×28 pixels = 784 pixels total

**Vectorization**:
```
Flatten image → x ∈ ℝ⁷⁸⁴

x = [pixel₁, pixel₂, ..., pixel₇₈₄]ᵀ

Each pixel value ∈ [0, 255] (grayscale intensity)
```

**Standard basis** in ℝ⁷⁸⁴:
- e₁ = [1, 0, 0, ..., 0] ← first pixel
- e₂ = [0, 1, 0, ..., 0] ← second pixel
- ...
- e₇₈₄ = [0, 0, 0, ..., 1] ← last pixel

**Any image** is linear combination:
```
x = x₁e₁ + x₂e₂ + ... + x₇₈₄e₇₈₄
```

Where xᵢ = intensity of pixel i

### Distance Metrics

**Two digits x₁ and x₂**:

**Euclidean distance (L2)**:
```
d(x₁, x₂) = ||x₁ - x₂||₂ = √(Σᵢ(x₁ᵢ - x₂ᵢ)²)
```

**Manhattan distance (L1)**:
```
d(x₁, x₂) = ||x₁ - x₂||₁ = Σᵢ |x₁ᵢ - x₂ᵢ|
```

**k-Nearest Neighbors (k-NN)**: Find k closest training examples

### Principal Component Analysis (PCA)

**Problem**: 784 dimensions is too many!

**PCA Solution**: Find new basis (principal components) that captures most variance

**Mathematical process**:

1. **Center data**:
```
X̃ = X - μ  where μ = (1/n)Σᵢ xᵢ
```

2. **Compute covariance**:
```
C = (1/n)X̃ᵀX̃ ∈ ℝ⁷⁸⁴ˣ⁷⁸⁴
```

3. **Eigendecomposition**:
```
C = VΛVᵀ

V = [v₁, v₂, ..., v₇₈₄]  ← eigenvectors (new basis!)
Λ = diag(λ₁, λ₂, ..., λ₇₈₄)  ← eigenvalues (variance along each direction)

λ₁ ≥ λ₂ ≥ ... ≥ λ₇₈₄ ≥ 0
```

4. **Project to lower dimensions**:
```
Keep top k eigenvectors: V_k = [v₁, v₂, ..., vₖ]

z = V_kᵀx̃ ∈ ℝᵏ  (e.g., k = 50)

Now data is in 50D instead of 784D!
```

**New basis interpretation**:
- v₁ captures most variance (most important pattern)
- v₂ captures second most variance
- ...
- Each vᵢ is orthogonal to others (orthonormal basis)

**Coordinates in new basis**:
```
Original: x = Σᵢ xᵢeᵢ (standard basis)
PCA: x̃ ≈ Σⱼ zⱼvⱼ (principal component basis, j=1 to k)
```

**Reconstruction**:
```
x̃_reconstructed = V_k z = V_k(V_kᵀx̃)
```

---

# 4. NEURAL NETWORK ACTIVATIONS

## 4.1 Single Neuron

**Mathematical model**:
```
Input: x ∈ ℝⁿ
Weights: w ∈ ℝⁿ
Bias: b ∈ ℝ

z = wᵀx + b = w₁x₁ + w₂x₂ + ... + wₙxₙ + b
a = σ(z)  where σ is activation function (e.g., ReLU, sigmoid)
```

**Geometric interpretation**: 
- **w** is normal vector to decision boundary
- **wᵀx + b = 0** is a hyperplane
- Neuron computes: "Which side of hyperplane is x?"

## 4.2 Fully Connected Layer

**Single layer**:
```
Input: x ∈ ℝⁿ (e.g., n = 784 for MNIST)
Output: h ∈ ℝᵐ (e.g., m = 128 hidden units)

W ∈ ℝᵐˣⁿ = [w₁ᵀ]   ← Each row is weight vector for one neuron
            [w₂ᵀ]
            [...]
            [wₘᵀ]

b ∈ ℝᵐ = [b₁, b₂, ..., bₘ]ᵀ

z = Wx + b ∈ ℝᵐ
h = σ(z) ∈ ℝᵐ  (element-wise activation)
```

**Expanded form**:
```
z₁ = w₁ᵀx + b₁ = w₁₁x₁ + w₁₂x₂ + ... + w₁ₙxₙ + b₁
z₂ = w₂ᵀx + b₂ = w₂₁x₁ + w₂₂x₂ + ... + w₂ₙxₙ + b₂
...
zₘ = wₘᵀx + bₘ = wₘ₁x₁ + wₘ₂x₂ + ... + wₘₙxₙ + bₘ
```

**Each neuron** = dot product with different weight vector!

### Batch Processing

**Multiple samples** (batch):
```
X ∈ ℝᴺˣⁿ = [x₁ᵀ]   ← N samples, each n-dimensional
            [x₂ᵀ]
            [...]
            [xₙᵀ]

Z = XW ᵀ + b ∈ ℝᴺˣᵐ
H = σ(Z) ∈ ℝᴺˣᵐ
```

**Matrix multiplication breakdown**:
```
(XWᵀ)ᵢⱼ = row i of X · column j of Wᵀ
        = xᵢᵀwⱼ
        = dot product of sample i with neuron j weights
```

**This is why GPUs are fast**: Matrix multiplication is parallelized!

## 4.3 Multi-Layer Network

**Two-layer network**:
```
Layer 1: x → h₁
h₁ = σ(W₁x + b₁)   where W₁ ∈ ℝᵐ¹ˣⁿ

Layer 2: h₁ → h₂  
h₂ = σ(W₂h₁ + b₂)  where W₂ ∈ ℝᵐ²ˣᵐ¹

Output: h₂ → y
y = W₃h₂ + b₃      where W₃ ∈ ℝᵏˣᵐ² (k = number of classes)
```

**Composition of transformations**:
```
y = W₃σ(W₂σ(W₁x + b₁) + b₂) + b₃
```

**Each layer** transforms to new coordinate system (basis)!

### Hidden Representations as Basis Change

**Interpretation**:
- **Layer 1**: Maps input to new 128D space
- **Layer 2**: Maps 128D → new 64D space
- Each learned basis captures useful features

**Example for MNIST**:
- **x ∈ ℝ⁷⁸⁴**: Pixel basis (raw)
- **h₁ ∈ ℝ¹²⁸**: Edge/corner basis (learned)
- **h₂ ∈ ℝ⁶⁴**: Digit part basis (curves, lines)
- **y ∈ ℝ¹⁰**: Class probability basis

## 4.4 Backpropagation (Chain Rule)

**Forward pass**:
```
z₁ = W₁x + b₁
h₁ = σ(z₁)
z₂ = W₂h₁ + b₂
h₂ = σ(z₂)
y = W₃h₂ + b₃
L = loss(y, y_true)
```

**Backward pass** (compute gradients):
```
∂L/∂W₃ = (∂L/∂y)(∂y/∂W₃)
       = δ₃ · h₂ᵀ    where δ₃ = ∂L/∂y

∂L/∂W₂ = (∂L/∂y)(∂y/∂h₂)(∂h₂/∂z₂)(∂z₂/∂W₂)
       = δ₂ · h₁ᵀ    where δ₂ = W₃ᵀδ₃ ⊙ σ'(z₂)

∂L/∂W₁ = δ₁ · xᵀ     where δ₁ = W₂ᵀδ₂ ⊙ σ'(z₁)
```

**Key**: All operations are matrix-vector products and element-wise operations!

---

# 5. TRANSFORMER ATTENTION (Modern LLMs)

## 5.1 Attention Mechanism

**Input**: Sequence of token embeddings
```
X ∈ ℝˢᵉᵍˡᵉⁿˣᵈ = [x₁ᵀ]   ← s tokens, each d-dimensional
                  [x₂ᵀ]
                  [...]
                  [xₛᵀ]
```

### Linear Projections (Basis Transformations)

**Query, Key, Value projections**:
```
Q = XW^Q  where W^Q ∈ ℝᵈˣᵈₖ
K = XW^K  where W^K ∈ ℝᵈˣᵈₖ  
V = XW^V  where W^V ∈ ℝᵈˣᵈᵥ
```

**Each row**:
```
qᵢ = W^Q xᵢ  (project token i to query space)
kᵢ = W^K xᵢ  (project token i to key space)
vᵢ = W^V xᵢ  (project token i to value space)
```

### Attention Scores (Dot Products!)

**Compute similarity** between all pairs:
```
S = QKᵀ / √dₖ ∈ ℝˢˣˢ

Sᵢⱼ = (qᵢ · kⱼ) / √dₖ  ← How much token i attends to token j
```

**Why scaling by √dₖ?** 
- If qᵢ, kⱼ ~ N(0,1), then qᵢ·kⱼ ~ N(0, dₖ)
- Scaling makes variance = 1, softmax gradients stable

### Attention Weights

**Softmax along rows**:
```
A = softmax(S) ∈ ℝˢˣˢ

Aᵢⱼ = exp(Sᵢⱼ) / Σₖ exp(Sᵢₖ)
```

**Interpretation**: Aᵢⱼ = probability token i attends to token j

**Each row sums to 1**: Aᵢ = [Aᵢ₁, Aᵢ₂, ..., Aᵢₛ] is probability distribution

### Output (Weighted Sum)

**Context-aware representations**:
```
Z = AV ∈ ℝˢˣᵈᵥ

zᵢ = Σⱼ Aᵢⱼvⱼ  ← Weighted average of value vectors
```

**Expanded**:
```
zᵢ = Aᵢ₁v₁ + Aᵢ₂v₂ + ... + Aᵢₛvₛ  (linear combination!)
```

**Interpretation**: 
- Token i's output = weighted sum of ALL token values
- Weights determined by query-key similarity
- Information flows from relevant tokens

## 5.2 Multi-Head Attention

**h parallel attention heads**:
```
head₁ = Attention(XW₁^Q, XW₁^K, XW₁^V)
head₂ = Attention(XW₂^Q, XW₂^K, XW₂^V)
...
headₕ = Attention(XWₕ^Q, XWₕ^K, XWₕ^V)

MultiHead = Concat(head₁, head₂, ..., headₕ)W^O
```

**Different heads** = different learned bases/subspaces!
- Head 1 might capture syntax
- Head 2 might capture semantics
- Head 3 might capture long-range dependencies

---

# 6. PUTTING IT ALL TOGETHER: Real Training Example

## 6.1 Full Pipeline for Image Classification

**Dataset**: MNIST (60,000 training images)

### Step 1: Load and Vectorize
```python
# Load image: 28×28 pixels
image = load_mnist_image()  # shape: (28, 28)

# Vectorize
x = image.flatten()  # shape: (784,)
# x ∈ ℝ⁷⁸⁴ in standard pixel basis
```

### Step 2: Normalize
```python
# Center: subtract mean
x_centered = x - x.mean()

# Scale: divide by std
x_normalized = x_centered / x.std()

# Now x has zero mean, unit variance
```

### Step 3: Neural Network Forward Pass
```python
# Layer 1: 784 → 128
z1 = W1 @ x + b1  # W1 shape: (128, 784)
h1 = relu(z1)     # h1 shape: (128,)

# Layer 2: 128 → 64
z2 = W2 @ h1 + b2  # W2 shape: (64, 128)
h2 = relu(z2)      # h2 shape: (64,)

# Output: 64 → 10
logits = W3 @ h2 + b3  # W3 shape: (10, 64)
probs = softmax(logits)  # shape: (10,)

# probs[i] = probability of digit i
```

### Step 4: Loss Computation
```python
# True label (one-hot): y = [0,0,0,1,0,0,0,0,0,0] for digit "3"
# Cross-entropy loss
L = -Σᵢ yᵢ log(probs[i])
  = -log(probs[3])  # Only the true class contributes
```

### Step 5: Backpropagation
```python
# Gradient of loss w.r.t. logits
d_logits = probs - y  # shape: (10,)

# Gradient w.r.t. W3
d_W3 = d_logits[:, None] @ h2[None, :]  # Outer product: (10,1) @ (1,64) = (10,64)
# Mathematical: ∂L/∂W₃ = δ₃ · h₂ᵀ

# Gradient w.r.t. h2
d_h2 = W3.T @ d_logits  # (64,10) @ (10,) = (64,)

# Continue backwards through layers...
```

### Step 6: Update Weights
```python
# Gradient descent
W3 -= learning_rate * d_W3
W2 -= learning_rate * d_W2
W1 -= learning_rate * d_W1
```

**Every single operation** uses linear algebra concepts we discussed!

---

# 7. KEY TAKEAWAYS

## Mathematical Concepts → ML Reality

| Concept | ML Application | Example |
|---------|---------------|---------|
| **Vector** | Data point, embedding | House features, word vector |
| **Basis** | Coordinate system, feature space | Pixels vs principal components |
| **Dot product** | Similarity, neuron computation | Cosine similarity, attention scores |
| **Matrix multiplication** | Layer transformation, batch processing | Wx in neural nets |
| **Eigenvalues/vectors** | PCA, variance directions | Dimensionality reduction |
| **Orthogonality** | Independence, decorrelation | Whitening, orthogonal init |
| **Projection** | Dimensionality reduction | Project to lower-dim space |
| **Linear combination** | Weighted sum, interpolation | Attention output, embedding avg |
| **Change of basis** | Feature transformation | PCA, learned representations |

## Why Linear Algebra is Central to AI/ML

1. **Efficiency**: Matrix operations are highly optimized (GPUs)
2. **Generalization**: Same operations work for any dimension
3. **Interpretability**: Geometric intuition helps understanding
4. **Theory**: Rigorous mathematical foundation
5. **Scalability**: Handles millions of parameters

## Final Note

**Every time you**:
- Feed data to a neural network → **matrix-vector multiplication**
- Compute attention scores → **dot products**
- Train with backprop → **chain rule + gradients**
- Use PCA → **eigendecomposition**
- Calculate similarity → **cosine of angle between vectors**

**You're using linear algebra!**

The "magic" of deep learning is built on these fundamental operations, scaled to billions of parameters.

---

# 📝 Practice Exercise

**Question**: Given two word embeddings:
```
v_cat = [0.2, 0.8, 0.1]
v_dog = [0.3, 0.7, 0.2]
```

Calculate:
1. Cosine similarity between cat and dog
2. If v_kitten = 0.9·v_cat + 0.1·v_dog, what is v_kitten?
3. Distance between cat and kitten (L2 norm)

**Solution**:
```
1. cat · dog = (0.2)(0.3) + (0.8)(0.7) + (0.1)(0.2) = 0.64
   ||cat|| = √(0.04 + 0.64 + 0.01) = 0.831
   ||dog|| = √(0.09 + 0.49 + 0.04) = 0.788
   cos(θ) = 0.64 / (0.831 × 0.788) = 0.977
   → Very similar! θ ≈ 12°

2. v_kitten = 0.9[0.2, 0.8, 0.1] + 0.1[0.3, 0.7, 0.2]
            = [0.18, 0.72, 0.09] + [0.03, 0.07, 0.02]
            = [0.21, 0.79, 0.11]
            
3. ||v_cat - v_kitten|| = ||[0.2-0.21, 0.8-0.79, 0.1-0.11]||
                        = ||[-0.01, 0.01, -0.01]||
                        = √(0.0001 + 0.0001 + 0.0001)
                        = 0.017 → Very close!
```

This is how embeddings capture semantic relationships!

---

# 8. ADVANCED REAL-WORLD EXAMPLES

## 8.1 Recommender Systems (Netflix, Amazon)

### Matrix Factorization Approach

**Problem**: Predict ratings for unseen user-item pairs

**Data Structure**:
```
Rating matrix R ∈ ℝᵐˣⁿ
- m = number of users
- n = number of items (movies, products)
- Rᵢⱼ = rating user i gave to item j (mostly missing!)

Example (movies):
        Movie1  Movie2  Movie3  Movie4
User1   [  5      ?       4       ?   ]
User2   [  ?      3       ?       5   ]
User3   [  4      ?       ?       2   ]
User4   [  ?      5       3       ?   ]
```

### Factorization (Basis Decomposition)

**Idea**: Assume low-rank structure
```
R ≈ UV^T

U ∈ ℝᵐˣᵏ = user latent factors (user embeddings)
V ∈ ℝⁿˣᵏ = item latent factors (item embeddings)
k << min(m,n) (typically k = 20-100)
```

**Mathematical interpretation**:
```
Rᵢⱼ ≈ uᵢ · vⱼ = uᵢ^T vⱼ

User i vector: uᵢ = [uᵢ₁, uᵢ₂, ..., uᵢₖ]^T
Item j vector: vⱼ = [vⱼ₁, vⱼ₂, ..., vⱼₖ]^T

Predicted rating = uᵢ₁vⱼ₁ + uᵢ₂vⱼ₂ + ... + uᵢₖvⱼₖ
```

**Basis interpretation**: k latent dimensions (hidden features)
- Dimension 1: "Action vs Romance"
- Dimension 2: "New vs Classic"
- Dimension 3: "Serious vs Comedy"
- ...

**Example**: User and movie in latent space (k=3)
```
User preferences: uᵢ = [0.8, -0.2, 0.5]
                       ↑    ↑     ↑
                  action  old   comedy

Movie features:   vⱼ = [0.9, -0.1, 0.3]
                       ↑    ↑     ↑
                  action  old   comedy

Predicted rating: uᵢ · vⱼ = (0.8)(0.9) + (-0.2)(-0.1) + (0.5)(0.3)
                         = 0.72 + 0.02 + 0.15
                         = 0.89 → normalized to 4.5 stars
```

### Training via Alternating Least Squares

**Objective**: Minimize reconstruction error
```
L = Σ(i,j)∈observed (Rᵢⱼ - uᵢ^T vⱼ)² + λ(||U||²_F + ||V||²_F)
    ↑                                    ↑
    fit observed data                 regularization
```

**Algorithm**:
1. Fix V, solve for U (least squares problem for each row)
2. Fix U, solve for V (least squares problem for each row)
3. Repeat until convergence

**Each step**: Solving linear system! (uses linear algebra)

---

## 8.2 Graph Neural Networks (GNNs)

### Graph as Matrix

**Graph**: G = (V, E) with n nodes

**Adjacency matrix** A ∈ ℝⁿˣⁿ:
```
Aᵢⱼ = { 1  if edge from node i to node j
      { 0  otherwise
```

**Example**: Social network
```
    1 -- 2
    |    |
    3 -- 4

A = [0  1  1  0]   ← Node 1 connected to 2,3
    [1  0  0  1]   ← Node 2 connected to 1,4
    [1  0  0  1]   ← Node 3 connected to 1,4
    [0  1  1  0]   ← Node 4 connected to 2,3
```

### Node Features

**Feature matrix** X ∈ ℝⁿˣᵈ:
```
X = [x₁^T]   ← Each row = features of one node
    [x₂^T]
    [...]
    [xₙ^T]
```

**Example**: User profiles (d=3)
```
        [Age, Interests, Activity]
User1:  [25,    0.8,      0.6    ]
User2:  [30,    0.3,      0.9    ]
User3:  [22,    0.7,      0.5    ]
User4:  [28,    0.4,      0.7    ]
```

### Message Passing (Core GNN Operation)

**Aggregate neighbor information**:
```
For each node i:
  1. Collect neighbor features: {xⱼ : j ∈ neighbors(i)}
  2. Aggregate: aᵢ = AGG({xⱼ})  (e.g., mean, sum, max)
  3. Update: hᵢ = UPDATE(xᵢ, aᵢ)  (e.g., neural network)
```

**Matrix form**:
```
Aggregate step: A_norm X  (matrix multiplication!)

Where A_norm = D^(-1/2) A D^(-1/2)
      D = degree matrix = diag([deg(1), deg(2), ..., deg(n)])
```

**Example**: Aggregate neighbors for node 1
```
Neighbors of node 1: {2, 3}

Aggregate (mean): a₁ = (x₂ + x₃) / 2
                     = ([30,0.3,0.9] + [22,0.7,0.5]) / 2
                     = [26, 0.5, 0.7]
```

### GNN Layer (Linear Algebra)

**Full layer**:
```
H^(l+1) = σ(A_norm H^(l) W^(l))

Where:
- H^(l) ∈ ℝⁿˣᵈₗ = node features at layer l
- W^(l) ∈ ℝᵈₗˣᵈₗ₊₁ = learnable weight matrix
- A_norm = normalized adjacency matrix
- σ = activation function

Step by step:
1. H^(l)W^(l) → transform features (matrix mult)
2. A_norm(H^(l)W^(l)) → aggregate neighbors (matrix mult)
3. σ(...) → nonlinearity
```

**Interpretation**:
- Matrix multiplication W transforms features
- Matrix multiplication with A aggregates from neighbors
- Multiple layers = propagate information k-hops away

---

## 8.3 Convolutional Neural Networks (CNNs)

### Convolution as Matrix Multiplication

**Input image**: X ∈ ℝʰˣʷ (height × width)

**Convolution filter**: K ∈ ℝᵏˣᵏ (e.g., 3×3)

**Traditional view**: Slide filter over image
```
For each position (i,j):
  output[i,j] = Σₘ Σₙ K[m,n] × X[i+m, j+n]
```

**Linear algebra view**: Toeplitz matrix multiplication

**Example**: 1D convolution for clarity
```
Input: x = [x₁, x₂, x₃, x₄, x₅]
Filter: k = [k₁, k₂, k₃]

Convolution as matrix multiplication:
[k₁  k₂  k₃  0   0 ]   [x₁]   [k₁x₁ + k₂x₂ + k₃x₃]
[0   k₁  k₂  k₃  0 ] × [x₂] = [k₁x₂ + k₂x₃ + k₃x₄]
[0   0   k₁  k₂  k₃]   [x₃]   [k₁x₃ + k₂x₄ + k₃x₅]
                       [x₄]
                       [x₅]
```

**Toeplitz structure**: Each row is shifted version of previous

### Multiple Channels (RGB Image)

**Input**: X ∈ ℝʰˣʷˣᶜⁱⁿ (h×w image, cᵢₙ channels)

**Filters**: K ∈ ℝᵏˣᵏˣᶜⁱⁿˣᶜₒᵤₜ

**For one output channel**:
```
Y[:,:,j] = Σᵢ X[:,:,i] * K[:,:,i,j]
           ↑
           sum over input channels
```

**Vectorized form**: Treat as matrix multiplication
```
X_flat ∈ ℝ⁽ʰʷ⁾ˣᶜⁱⁿ  (flatten spatial dimensions)
K_flat ∈ ℝᶜⁱⁿˣᶜₒᵤₜ  (reshape filters)

Y = X_flat K_flat  (matrix multiplication!)
```

**Why this matters**: GPUs are optimized for matrix operations!

### Batch Normalization (Using Statistics)

**Input batch**: X ∈ ℝᴺˣᵈ (N samples, d features)

**Batch statistics**:
```
μ = (1/N) Σᵢ xᵢ  (mean vector, d-dimensional)
σ² = (1/N) Σᵢ (xᵢ - μ)²  (variance vector, element-wise)
```

**Normalization**:
```
x̂ᵢ = (xᵢ - μ) / √(σ² + ε)  (element-wise)
```

**Linear transformation** (learned):
```
yᵢ = γ ⊙ x̂ᵢ + β

Where:
- γ, β ∈ ℝᵈ (learnable parameters)
- ⊙ = element-wise multiplication
```

**Matrix form** for entire batch:
```
X̂ = (X - μ𝟙ᵀ) ⊘ √(σ²𝟙ᵀ + ε)
Y = X̂ diag(γ) + β𝟙ᵀ

Where 𝟙 = [1,1,...,1]ᵀ ∈ ℝᴺ
```

---

## 8.4 Generative Models (VAE, GAN)

### Variational Autoencoder (VAE)

**Architecture**:
```
Encoder: x → z (data to latent code)
Decoder: z → x̂ (latent code to reconstruction)
```

**Encoder** (Gaussian latent):
```
Input: x ∈ ℝᵈ
Hidden: h = σ(W₁x + b₁) ∈ ℝʰ

Mean: μ = W_μ h + b_μ ∈ ℝᵏ  (k = latent dimension)
Log-var: log σ² = W_σ h + b_σ ∈ ℝᵏ

Sample: z = μ + σ ⊙ ε  where ε ~ N(0,I)
```

**Reparameterization trick**: Makes sampling differentiable

**Decoder**:
```
z ∈ ℝᵏ → h' = σ(W₂z + b₂) ∈ ℝʰ
      → x̂ = σ(W₃h' + b₃) ∈ ℝᵈ
```

**Latent space** as learned basis:
- Each dimension in z ∈ ℝᵏ captures independent variation
- Linear interpolation in z-space = smooth transitions in x-space

**Example**: Face generation (k=10)
```
z = [smile, age, gender, glasses, hair, ...]ᵀ

Change z[1] (smile): z' = z + [0, 0.5, 0, 0, ...]ᵀ
                           → Decoder generates smiling face

Linear interpolation:
z_interp(t) = (1-t)z₁ + t·z₂  for t ∈ [0,1]
             → Smooth morphing between faces
```

### Principal Component Analysis of Latent Space

**Learned latent codes** for dataset: Z ∈ ℝᴺˣᵏ

**PCA on latent codes**:
```
Z_centered = Z - mean(Z)
Cov = (1/N)Z_centered^T Z_centered
Eigen-decomposition: Cov = VΛV^T

Principal directions in latent space!
```

---

## 8.5 Reinforcement Learning (Policy Gradients)

### State and Action as Vectors

**State**: s ∈ ℝⁿ (e.g., game screen pixels flattened)
**Action**: a ∈ ℝᵐ (discrete: one-hot, continuous: real-valued)

### Policy Network

**Neural network** π_θ(a|s): State → Action probabilities

```
Policy network:
s → h₁ = σ(W₁s + b₁)
  → h₂ = σ(W₂h₁ + b₂)  
  → logits = W₃h₂ + b₃
  → π(a|s) = softmax(logits)

π(a|s) ∈ ℝᵐ is probability distribution over actions
```

### Value Function (Linear Approximation)

**State value**: V(s) ≈ w^T φ(s)

Where:
- φ(s) ∈ ℝᵏ = feature vector for state s
- w ∈ ℝᵏ = learned weights

**Example**: GridWorld
```
Features φ(s):
- Distance to goal
- Distance to obstacles  
- Number of enemies nearby
- Etc.

V(s) = w₁·dist_to_goal + w₂·dist_to_obstacles + ...

This is linear regression in feature space!
```

### Policy Gradient (REINFORCE)

**Gradient of expected return**:
```
∇_θ J(θ) = 𝔼[∇_θ log π_θ(a|s) · G_t]

Where G_t = Σₖ γᵏ r_{t+k} (discounted return)
```

**Update** (gradient ascent):
```
θ ← θ + α ∇_θ J(θ)

All parameters updated using chain rule (backpropagation)!
```

---

## 8.6 Large Language Models (LLMs) - Complete Flow

### Tokenization to Vectors

**Input text**: "The cat sat on the mat"

**Step 1 - Tokenize**:
```
tokens = [15, 2043, 3829, 319, 262, 2603]
         ↑    ↑    ↑    ↑   ↑    ↑
        the  cat  sat  on  the  mat
```

**Step 2 - Embed** (lookup in embedding matrix):
```
E ∈ ℝᵛᵒᶜᵃᵇˣᵈ  (e.g., 50000 × 512)

For token 2043 ("cat"):
e_cat = E[2043, :] ∈ ℝ⁵¹²

Batch embedding:
X = E[tokens, :] ∈ ℝˢᵉᑫˡᵉⁿˣᵈ
  = [e_the]   ∈ ℝ⁶ˣ⁵¹²
    [e_cat]
    [e_sat]
    [e_on]
    [e_the]
    [e_mat]
```

### Positional Encoding (Adding Position Information)

**Problem**: Attention has no notion of position

**Solution**: Add positional encoding
```
PE(pos, i) = sin(pos / 10000^(2i/d))  for even i
           = cos(pos / 10000^(2i/d))  for odd i

X_pos = X + PE ∈ ℝˢᵉᑫˡᵉⁿˣᵈ
```

**Each token** now encodes both content and position!

### Transformer Block (Detailed)

**Input**: X ∈ ℝˢˣᵈ (s=sequence length, d=model dimension)

**1. Multi-Head Self-Attention**:
```
Q = XW^Q  (s×d) × (d×d) = (s×d)
K = XW^K
V = XW^V

For each head h:
  Q_h = Q[:, h·d_h:(h+1)·d_h]  (extract head dimensions)
  K_h = K[:, h·d_h:(h+1)·d_h]
  V_h = V[:, h·d_h:(h+1)·d_h]
  
  Attention_h = softmax(Q_h K_h^T / √d_h) V_h

Multi-head output:
  MH = Concat(Attention_1, ..., Attention_h) W^O
```

**2. Add & Norm** (Residual + Layer Norm):
```
X' = LayerNorm(X + MH)

LayerNorm per sample:
  μ = mean(X'[i,:])  (scalar)
  σ² = var(X'[i,:])  (scalar)
  X'[i,:] = γ ⊙ (X'[i,:] - μ)/√(σ² + ε) + β
```

**3. Feed-Forward Network**:
```
FFN(x) = W₂ · ReLU(W₁x + b₁) + b₂

Where:
  W₁ ∈ ℝᵈˣ⁴ᵈ  (expand)
  W₂ ∈ ℝ⁴ᵈˣᵈ  (compress)

Applied to each position independently
```

**4. Add & Norm Again**:
```
X'' = LayerNorm(X' + FFN(X'))
```

### Output Layer (Next Token Prediction)

**After L transformer blocks**: H^(L) ∈ ℝˢˣᵈ

**Linear projection** to vocabulary:
```
logits = H^(L) W_out + b_out  ∈ ℝˢˣᵛᵒᶜᵃᵇ

Where W_out ∈ ℝᵈˣᵛᵒᶜᵃᵇ
```

**For position i** (predicting next token):
```
probs[i] = softmax(logits[i, :])
         = [p(token_1|context), p(token_2|context), ..., p(token_V|context)]

Sample next token: token_next ~ Categorical(probs[i])
```

**Training** (Cross-Entropy Loss):
```
L = -Σᵢ log p(y_i | x₁, ..., x_{i-1})

Where y_i is the true next token
```

### Scaling Laws (Why Size Matters)

**GPT-3**: 175 billion parameters

**Parameter count**:
```
Embedding: vocab_size × d
Attention: 4 × d² per layer (Q,K,V,O matrices)
FFN: 2 × d × 4d per layer
Output: d × vocab_size

For L layers, d=12288 (GPT-3):
  ≈ L × 12 × d² ≈ 96 × 175B ≈ 17.5 trillion operations per token!
```

**Why it works**: More parameters → more basis vectors → richer representations

---

## 8.7 Optimization Algorithms (Adam, SGD)

### Gradient Descent (Vector Perspective)

**Parameters**: θ ∈ ℝⁿ (all weights flattened)

**Gradient**: ∇L(θ) ∈ ℝⁿ (points in direction of steepest increase)

**Update**:
```
θ_{t+1} = θ_t - η ∇L(θ_t)

Where η = learning rate (scalar)
```

**Geometric interpretation**:
- Move in opposite direction of gradient
- Step size = η × ||∇L||

### Momentum (Velocity Vector)

**Add momentum** v ∈ ℝⁿ:
```
v_{t+1} = β v_t + ∇L(θ_t)
θ_{t+1} = θ_t - η v_{t+1}

Where β ∈ [0,1] (typically 0.9)
```

**Vector interpretation**:
- v accumulates gradients (exponential moving average)
- Like velocity in physics
- Smooths optimization path

### Adam (Adaptive Moments)

**Track two moments**:
```
m_t = β₁ m_{t-1} + (1-β₁) ∇L(θ_t)     (first moment, mean)
v_t = β₂ v_{t-1} + (1-β₂) ∇L(θ_t)²    (second moment, variance)

Where β₁=0.9, β₂=0.999 typically
```

**Bias correction**:
```
m̂_t = m_t / (1 - β₁ᵗ)
v̂_t = v_t / (1 - β₂ᵗ)
```

**Update** (element-wise):
```
θ_{t+1} = θ_t - η · m̂_t / (√v̂_t + ε)

Element i:
θᵢ_{t+1} = θᵢ_t - η · m̂ᵢ_t / (√v̂ᵢ_t + ε)
```

**Linear algebra view**:
- Diagonal preconditioner: D = diag(1/√v̂_t)
- θ_{t+1} = θ_t - η D m̂_t
- Adaptively scales each parameter!

---

## 8.8 Transfer Learning & Fine-Tuning

### Pre-trained Model as Basis

**Pre-trained**: Model learned on large dataset (e.g., ImageNet)

**Feature extractor**:
```
φ: ℝᵈⁱⁿ → ℝᵏ  (maps input to feature space)

Example: ResNet
Image (224×224×3) → Feature vector (2048-dim)
```

**These features** form a learned basis for visual concepts!

### Fine-Tuning (Adapting the Basis)

**Freeze** lower layers, train upper layers:
```
x → [Frozen layers] → h → [Trainable layers] → y

Only update weights in trainable layers
```

**Mathematical view**:
- Frozen layers: Fixed basis transformation
- Trainable layers: Learn task-specific projection

### Low-Rank Adaptation (LoRA)

**Idea**: Don't update full weight matrix, add low-rank perturbation

**Original weight**: W ∈ ℝᵈˣᵏ

**LoRA update**:
```
W' = W + BA

Where:
  B ∈ ℝᵈˣʳ
  A ∈ ℝʳˣᵏ
  r << min(d,k)  (rank, e.g., r=8)

Number of parameters: dr + rk << dk
```

**Matrix multiplication**:
```
y = W'x = (W + BA)x = Wx + B(Ax)
        = y_frozen + y_adapted
```

**Why it works**: Most adaptations are low-rank!

---

# 9. PERFORMANCE & COMPUTATIONAL CONSIDERATIONS

## 9.1 Why GPUs Are Fast

**Matrix multiplication** on GPU:

**CPU** (sequential):
```
for i in range(m):
    for j in range(n):
        C[i,j] = sum(A[i,k] * B[k,j] for k in range(p))
        
Time: O(mnp) serial operations
```

**GPU** (parallel):
```
Each thread computes one C[i,j]
Launch m×n threads in parallel

Time: O(p) with perfect parallelism (m×n speedup!)
```

**Tensor cores** (NVIDIA):
- Specialized hardware for matrix operations
- Can compute 4×4 matrix multiply in 1 cycle
- GPT-3 training: ~1000 GPUs for months!

## 9.2 Memory Layout & Cache Efficiency

**Row-major** vs **Column-major**:
```
Matrix A ∈ ℝᵐˣⁿ

Row-major (C, Python): [a₁₁, a₁₂, ..., a₁ₙ, a₂₁, a₂₂, ...]
Column-major (Fortran): [a₁₁, a₂₁, ..., aₘ₁, a₁₂, a₂₂, ...]
```

**Matrix multiplication** ABᵀ:
- If A,B row-major: Efficient (rows of A × rows of B)
- If need AB: B is accessed column-wise → cache misses!

**Solution**: Transpose B first, then compute A(Bᵀ)ᵀ

## 9.3 Numerical Precision

**Data types**:
```
FP32 (float): 32 bits, ~7 decimal digits
FP16 (half):  16 bits, ~3 decimal digits
INT8:          8 bits, integers only
```

**Mixed precision training**:
```
Forward pass: FP16 (faster, less memory)
Backward pass: FP16
Weight update: FP32 (maintain precision)

Speedup: 2-3× on modern GPUs!
```

---

# 10. SUMMARY: COMPLETE PICTURE

## Everything is Linear Algebra

| Operation | What It Really Is | Example |
|-----------|-------------------|---------|
| **Neural network layer** | Matrix-vector product | Wx + b |
| **Attention scores** | Batch of dot products | QKᵀ |
| **Convolution** | Toeplitz matrix multiply | Structured matrix mult |
| **Batch processing** | Matrix-matrix multiply | XW |
| **Embeddings** | Matrix lookup/projection | E[tokens, :] |
| **PCA** | Eigendecomposition | Cov = VΛVᵀ |
| **SVD** | Basis decomposition | A = UΣVᵀ |
| **Backprop** | Chain rule + transposes | (∂L/∂h)(∂h/∂W) |
| **Gradient descent** | Vector subtraction | θ - η∇L |
| **Recommender** | Matrix factorization | R ≈ UVᵀ |
| **GNN** | Graph matrix multiply | ÃXW |

## The Grand Unification

**Every ML model** can be written as:
```
y = f(x; θ)

Where:
- x ∈ ℝⁿ: input vector
- θ ∈ ℝᵐ: parameter vector
- f: composition of linear (matrices) + nonlinear (activations)

Training: Find θ* = argmin_θ L(f(X; θ), Y)
Method: Gradient descent using linear algebra operations!
```

**The entire field** reduces to:
1. **Represent data as vectors**
2. **Learn transformations (matrices)**
3. **Optimize using gradients (vectors)**
4. **All operations are linear algebra**

---

# 🎓 FINAL INSIGHTS

## Why You Must Master Linear Algebra

1. **Efficiency**: Matrix operations are the ONLY way to scale
2. **Understanding**: Can't debug what you don't understand
3. **Innovation**: New architectures are new matrix operations
4. **Optimization**: Numerical stability requires LA knowledge
5. **Research**: Papers use LA notation exclusively

## From Theory to Practice

**Your learning journey**:
```
Week 1: Vectors, dot products, matrices
  ↓
Week 2: Eigenvalues, SVD, PCA
  ↓
Week 3-4: Matrix calculus, decompositions
  ↓
Apply to: Neural networks, transformers, everything!
```

**Every concept you learn** will appear in real systems.

**Every implementation** will use these operations.

**Every breakthrough** in AI is built on linear algebra.

---

Now you understand: **Vectors aren't just math—they ARE machine learning!** 🚀