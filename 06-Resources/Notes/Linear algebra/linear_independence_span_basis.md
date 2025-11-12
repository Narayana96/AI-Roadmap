# Linear Independence, Span, and Basis: Complete Guide
**From Mathematical Foundations to AI/ML Applications**

---

# 🔗 CONNECTION TO PREVIOUS SECTIONS

## What We've Built So Far

### Section 1.1: Vectors & Basic Operations
- **Vectors**: Ordered lists of numbers
- **Addition**: Component-wise combination
- **Scalar multiplication**: Scaling vectors
- **Linear combinations**: c₁v₁ + c₂v₂ + ... + cₙvₙ

### Section 1.2: Inner Products & Norms
- **Dot product**: Measuring alignment (a·b)
- **Norms**: Measuring length (||v||)
- **Orthogonality**: a·b = 0 (perpendicular vectors)
- **Projections**: Component of one vector along another

### Section 1.4 Adds (This Section):
**The Key Questions**:
1. **Can we reach any vector?** → Span
2. **Are vectors redundant?** → Linear independence
3. **What's the minimal set we need?** → Basis
4. **How many dimensions?** → Dimension

**These are THE most important concepts in linear algebra!**

---

# PART 1: SPAN

## 1.1 Definition & Intuition

### Mathematical Definition

**The span of vectors {v₁, v₂, ..., vₖ}** is the set of all possible linear combinations:

```
span(v₁, v₂, ..., vₖ) = {c₁v₁ + c₂v₂ + ... + cₖvₖ : c₁, c₂, ..., cₖ ∈ ℝ}
```

**In words**: All vectors you can "reach" by combining v₁, v₂, ..., vₖ

### Geometric Intuition

Think of span as **"what space can you fill?"**

**1D (Single vector)**:
```
v = [2, 1]

span(v) = {t[2, 1] : t ∈ ℝ}
        = all points on line through origin and v
        = {[2t, t] : t ∈ ℝ}

Examples:
t = 1  → [2, 1]
t = 2  → [4, 2]
t = -1 → [-2, -1]
t = 0.5 → [1, 0.5]
```

**Visual**: A line through the origin

```
    |  v
    | /
    |/
----+----
   /|
  / |
```

**2D (Two vectors in ℝ²)**:
```
v₁ = [1, 0]  (x-axis)
v₂ = [0, 1]  (y-axis)

span(v₁, v₂) = {c₁[1,0] + c₂[0,1] : c₁, c₂ ∈ ℝ}
             = {[c₁, c₂] : c₁, c₂ ∈ ℝ}
             = all of ℝ²

Can reach any point [a, b] = a[1,0] + b[0,1]
```

**Visual**: The entire plane

**3D (Two vectors in ℝ³)**:
```
v₁ = [1, 0, 0]
v₂ = [0, 1, 0]

span(v₁, v₂) = {c₁[1,0,0] + c₂[0,1,0] : c₁, c₂ ∈ ℝ}
             = {[c₁, c₂, 0] : c₁, c₂ ∈ ℝ}
             = xy-plane in 3D space

Cannot reach [0, 0, 1] - not in span!
```

**Visual**: A plane through the origin in 3D

---

## 1.2 Examples & Computations

### Example 1: Single Vector in ℝ²

```
v = [3, 2]

span(v) = {t[3, 2] : t ∈ ℝ}

Question: Is [6, 4] in span(v)?
Answer: Yes! [6, 4] = 2[3, 2] (t = 2)

Question: Is [3, 0] in span(v)?
Answer: No! We'd need [3, 0] = t[3, 2]
         → 3 = 3t and 0 = 2t
         → t = 1 and t = 0 (contradiction!)
```

### Example 2: Two Vectors in ℝ²

```
v₁ = [1, 2]
v₂ = [3, 1]

span(v₁, v₂) = {c₁[1,2] + c₂[3,1] : c₁, c₂ ∈ ℝ}

Question: Is [5, 4] in span(v₁, v₂)?
Setup: [5, 4] = c₁[1,2] + c₂[3,1]
       [5] = [c₁ + 3c₂]
       [4]   [2c₁ + c₂]

System: c₁ + 3c₂ = 5
        2c₁ + c₂ = 4

Solve: From first: c₁ = 5 - 3c₂
       Substitute: 2(5 - 3c₂) + c₂ = 4
                  10 - 6c₂ + c₂ = 4
                  -5c₂ = -6
                  c₂ = 6/5

       Then: c₁ = 5 - 3(6/5) = 5 - 18/5 = 7/5

Answer: Yes! [5, 4] = (7/5)[1,2] + (6/5)[3,1]

Verify: (7/5)[1,2] + (6/5)[3,1] = [7/5, 14/5] + [18/5, 6/5]
                                  = [25/5, 20/5]
                                  = [5, 4] ✓
```

### Example 3: Parallel Vectors (Redundant!)

```
v₁ = [2, 4]
v₂ = [1, 2]  (v₂ = ½v₁)

span(v₁, v₂) = span(v₁) = span(v₂)
             = line through origin

Why? Any combination c₁v₁ + c₂v₂ = c₁[2,4] + c₂[1,2]
                                   = c₁[2,4] + c₂(½[2,4])
                                   = (c₁ + c₂/2)[2,4]
                                   = t[2,4] where t = c₁ + c₂/2

Second vector adds nothing new!
```

---

## 1.3 Properties of Span

### Property 1: Span is a Subspace

**Theorem**: span(v₁, ..., vₖ) is always a subspace of ℝⁿ

**What's a subspace?** A subset that satisfies:
1. Contains zero vector: **0** ∈ span
2. Closed under addition: if u, w ∈ span, then u + w ∈ span
3. Closed under scalar multiplication: if u ∈ span, then cu ∈ span

**Proof**:
```
1. Zero vector: 0 = 0v₁ + 0v₂ + ... + 0vₖ ✓

2. Addition: 
   u = a₁v₁ + ... + aₖvₖ ∈ span
   w = b₁v₁ + ... + bₖvₖ ∈ span
   u + w = (a₁+b₁)v₁ + ... + (aₖ+bₖ)vₖ ∈ span ✓

3. Scalar mult:
   u = a₁v₁ + ... + aₖvₖ ∈ span
   cu = (ca₁)v₁ + ... + (caₖ)vₖ ∈ span ✓
```

### Property 2: Span Contains Original Vectors

```
Each vᵢ ∈ span(v₁, ..., vₖ)

Proof: vᵢ = 0v₁ + ... + 1vᵢ + ... + 0vₖ ✓
```

### Property 3: Span is Smallest Subspace Containing Vectors

```
If S is a subspace containing v₁, ..., vₖ,
then span(v₁, ..., vₖ) ⊆ S

Why? S must be closed under linear combinations,
so all combinations of v₁, ..., vₖ must be in S.
```

---

## 1.4 Testing if Vector is in Span

### Algorithm

**Given**: Vectors v₁, ..., vₖ and target vector b
**Question**: Is b in span(v₁, ..., vₖ)?

**Method**: Try to solve the system
```
c₁v₁ + c₂v₂ + ... + cₖvₖ = b
```

**As matrix equation**: [v₁ v₂ ... vₖ][c₁; c₂; ...; cₖ] = b

**Result**:
- If solution exists → b ∈ span
- If no solution → b ∉ span

### Example: Is [1, 2, 3] in span of v₁=[1,0,1], v₂=[0,1,0]?

```
Setup: c₁[1,0,1] + c₂[0,1,0] = [1,2,3]

System: c₁ = 1
        c₂ = 2
        c₁ = 3

Contradiction! c₁ can't be both 1 and 3.

Answer: NO, [1,2,3] is NOT in span(v₁, v₂)
```

### Example: Is [5, 3] in span of v₁=[1,1], v₂=[2,1]?

```
Setup: c₁[1,1] + c₂[2,1] = [5,3]

System: c₁ + 2c₂ = 5
        c₁ + c₂ = 3

Solve: Subtract: c₂ = 2
       Then: c₁ = 3 - 2 = 1

Answer: YES! [5,3] = 1[1,1] + 2[2,1]
```

---

## 1.5 Implementation

```python
import numpy as np

def is_in_span(vectors, target, tol=1e-10):
    """
    Check if target is in span of vectors
    
    Args:
        vectors: List of vectors (as lists or arrays)
        target: Target vector
        tol: Tolerance for numerical comparison
    
    Returns:
        tuple: (is_in_span, coefficients or None)
    """
    # Convert to numpy arrays
    V = np.array(vectors).T  # Each column is a vector
    b = np.array(target)
    
    # Solve Vc = b using least squares
    try:
        coeffs, residuals, rank, s = np.linalg.lstsq(V, b, rcond=None)
        
        # Check if solution is exact (residual near zero)
        reconstructed = V @ coeffs
        error = np.linalg.norm(reconstructed - b)
        
        if error < tol:
            return True, coeffs
        else:
            return False, None
    except:
        return False, None

# Example usage
v1 = [1, 2]
v2 = [3, 1]
target = [5, 4]

is_in, coeffs = is_in_span([v1, v2], target)
print(f"Is {target} in span? {is_in}")
if is_in:
    print(f"Coefficients: {coeffs}")
    print(f"Verification: {coeffs[0]}*v1 + {coeffs[1]}*v2 = {coeffs[0]*np.array(v1) + coeffs[1]*np.array(v2)}")
```

---

# PART 2: LINEAR INDEPENDENCE

## 2.1 Definition & Intuition

### Mathematical Definition

**Vectors {v₁, v₂, ..., vₖ} are linearly independent if**:

```
c₁v₁ + c₂v₂ + ... + cₖvₖ = 0  ⟹  c₁ = c₂ = ... = cₖ = 0
```

**In words**: The ONLY way to combine them to get zero is with all coefficients zero.

**Equivalently** (contrapositive):
```
Linearly independent ⟺ No vector is a linear combination of the others
```

### Geometric Intuition

**Linear independence = "No redundancy"**

Each vector adds a **new direction** that can't be created from the others.

**Example (2D)**:
```
Independent: v₁ = [1, 0], v₂ = [0, 1]
- Point in different directions
- Neither is multiple of the other
- Together they span entire ℝ²

Dependent: v₁ = [1, 0], v₂ = [2, 0]
- Point in same direction
- v₂ = 2v₁ (v₂ is redundant!)
- Together they only span a line
```

**Visual**:
```
Independent (span plane):    Dependent (span line):
    v₂                           v₂
    |                            →→
    |                            v₁
    +---v₁

```

---

## 2.2 Linear Dependence

### Definition

**Vectors are linearly dependent if**:
```
∃ coefficients (not all zero) such that: c₁v₁ + c₂v₂ + ... + cₖvₖ = 0
```

**Equivalently**: At least one vector can be written as combination of others.

### Example 1: Three Vectors in ℝ²

```
v₁ = [1, 0]
v₂ = [0, 1]
v₃ = [1, 1]

Are these dependent?

Try: c₁[1,0] + c₂[0,1] + c₃[1,1] = [0,0]

System: c₁ + c₃ = 0
        c₂ + c₃ = 0

Solution: c₁ = -c₃, c₂ = -c₃, c₃ = any value

Example: c₃ = 1, c₁ = -1, c₂ = -1
         -1[1,0] + (-1)[0,1] + 1[1,1] = 0 ✓

Answer: DEPENDENT!

Why? v₃ = v₁ + v₂ (redundant)
```

**Key insight**: Can't have more than n independent vectors in ℝⁿ!

### Example 2: Parallel Vectors

```
v₁ = [2, 4]
v₂ = [1, 2]

v₂ = ½v₁, so: v₁ - 2v₂ = 0

Coefficients: c₁ = 1, c₂ = -2 (not both zero!)

Answer: DEPENDENT
```

---

## 2.3 Testing Linear Independence

### Method 1: Check if Only Trivial Solution

**Setup system**: c₁v₁ + c₂v₂ + ... + cₖvₖ = 0

**Form matrix**: [v₁ v₂ ... vₖ][c₁; c₂; ...; cₖ] = 0

**Result**:
- Only solution c = 0 → **INDEPENDENT**
- Non-zero solutions exist → **DEPENDENT**

### Method 2: Row Reduction

**Put vectors as columns in matrix** and row reduce:
```
A = [v₁ v₂ ... vₖ]
```

**Check**:
- Pivot in every column → **INDEPENDENT**
- Column without pivot → **DEPENDENT**

### Method 3: Determinant (Square Matrices Only)

For n vectors in ℝⁿ:
```
det(A) ≠ 0 ⟺ columns are independent
det(A) = 0 ⟺ columns are dependent
```

---

## 2.4 Examples & Computations

### Example 1: Test Independence in ℝ³

```
v₁ = [1, 0, 0]
v₂ = [0, 1, 0]
v₃ = [0, 0, 1]

Setup: c₁[1,0,0] + c₂[0,1,0] + c₃[0,0,1] = [0,0,0]

Matrix form: [1 0 0][c₁]   [0]
             [0 1 0][c₂] = [0]
             [0 0 1][c₃]   [0]

This is identity matrix! Only solution: c₁ = c₂ = c₃ = 0

Answer: INDEPENDENT (these are standard basis vectors)
```

### Example 2: Test Three Vectors in ℝ²

```
v₁ = [1, 2]
v₂ = [3, 4]
v₃ = [5, 6]

Question: Can 3 vectors in ℝ² be independent?

Answer: NO! Maximum is 2 independent vectors in ℝ².

To verify, solve: c₁[1,2] + c₂[3,4] + c₃[5,6] = [0,0]

System: c₁ + 3c₂ + 5c₃ = 0
        2c₁ + 4c₂ + 6c₃ = 0

Row reduce:
[1  3  5 | 0]
[2  4  6 | 0]

R2 - 2R1: [1  3  5 | 0]
          [0 -2 -4 | 0]

R2 / -2:  [1  3  5 | 0]
          [0  1  2 | 0]

Free variable: c₃ (no pivot in column 3)

Solution: c₃ = t (free), c₂ = -2t, c₁ = t

Example: t = 1 → c₁ = 1, c₂ = -2, c₃ = 1
Verify: [1,2] - 2[3,4] + [5,6] = [1-6+5, 2-8+6] = [0,0] ✓

Answer: DEPENDENT (as expected!)
```

### Example 3: Typical ML Scenario

```
Features from 3 data points in 2D:
v₁ = [1, 2]  (sample 1)
v₂ = [3, 5]  (sample 2)  
v₃ = [2, 3]  (sample 3)

Question: Are samples independent?

Check: Does c₁v₁ + c₂v₂ + c₃v₃ = 0 have non-trivial solution?

Matrix: [1 3 2]
        [2 5 3]

Row reduce:
[1 3 2]
[2 5 3]

R2 - 2R1: [1 3  2]
          [0 -1 -1]

R2 × -1:  [1 3 2]
          [0 1 1]

Free variable: c₃

Solution: c₃ = t, c₂ = -t, c₁ = t

Answer: DEPENDENT
Indeed: v₃ = v₁ + v₂  (check: [1,2] + [3,5] = [4,7] ≠ [2,3]... wait!)

Let me recalculate:
v₁ + v₂ = [1,2] + [3,5] = [4,7] ≠ [2,3]
Hmm, let's verify the dependency relation:

From solution c₁ = t, c₂ = -t, c₃ = t:
t[1,2] - t[3,5] + t[2,3] = t([1,2] - [3,5] + [2,3])
                          = t([1-3+2, 2-5+3])
                          = t([0, 0]) ✓

So: v₁ - v₂ + v₃ = 0, or v₂ = v₁ + v₃
Check: [1,2] + [2,3] = [3,5] ✓
```

---

## 2.5 Properties of Linear Independence

### Property 1: Removing Vectors Preserves Independence

```
If {v₁, ..., vₖ} are independent,
then any subset is also independent.

Proof: If subset were dependent, larger set would be too.
```

### Property 2: Adding Vectors Can Create Dependence

```
{v₁, v₂} independent doesn't mean {v₁, v₂, v₃} independent

Example: v₁ = [1,0], v₂ = [0,1] independent
         v₃ = [1,1] = v₁ + v₂ makes set dependent
```

### Property 3: Maximum Independent Set

```
In ℝⁿ: Can have AT MOST n linearly independent vectors

Example in ℝ³:
- 2 vectors: Can be independent
- 3 vectors: Can be independent
- 4 vectors: MUST be dependent (always!)
```

### Property 4: Zero Vector

```
Any set containing the zero vector is DEPENDENT

Proof: 1·0 + 0·v₂ + ... + 0·vₖ = 0
       (coefficient of 0 is non-zero!)
```

---

## 2.6 Implementation

```python
import numpy as np

def are_linearly_independent(vectors, tol=1e-10):
    """
    Check if vectors are linearly independent
    
    Args:
        vectors: List of vectors
        tol: Tolerance for numerical comparison
    
    Returns:
        bool: True if independent, False if dependent
    """
    # Convert to matrix (vectors as columns)
    A = np.array(vectors).T
    
    # Compute rank
    rank = np.linalg.matrix_rank(A, tol=tol)
    
    # Independent if rank equals number of vectors
    return rank == len(vectors)

def find_dependent_relation(vectors, tol=1e-10):
    """
    If vectors are dependent, find dependency relation
    
    Returns:
        coefficients or None if independent
    """
    A = np.array(vectors).T
    n_vectors = len(vectors)
    
    # Solve Ac = 0 using SVD
    U, s, Vt = np.linalg.svd(A)
    
    # Find null space (small singular values)
    null_mask = s < tol
    if not np.any(null_mask):
        return None  # Independent
    
    # Get null space vector (dependency relation)
    coeffs = Vt[-1, :]  # Last row corresponds to smallest singular value
    
    # Normalize so largest coeff is 1
    max_idx = np.argmax(np.abs(coeffs))
    coeffs = coeffs / coeffs[max_idx]
    
    return coeffs

# Example usage
print("Example 1: Independent vectors")
v1 = [1, 0]
v2 = [0, 1]
print(f"Are [{v1}, {v2}] independent? {are_linearly_independent([v1, v2])}")

print("\nExample 2: Dependent vectors")
v1 = [1, 2]
v2 = [2, 4]  # v2 = 2*v1
print(f"Are [{v1}, {v2}] independent? {are_linearly_independent([v1, v2])}")
coeffs = find_dependent_relation([v1, v2])
if coeffs is not None:
    print(f"Dependency relation: {coeffs[0]:.2f}*v1 + {coeffs[1]:.2f}*v2 = 0")

print("\nExample 3: Three vectors in ℝ²")
v1 = [1, 0]
v2 = [0, 1]
v3 = [1, 1]
print(f"Are [{v1}, {v2}, {v3}] independent? {are_linearly_independent([v1, v2, v3])}")
coeffs = find_dependent_relation([v1, v2, v3])
if coeffs is not None:
    print(f"Dependency relation: {coeffs[0]:.2f}*v1 + {coeffs[1]:.2f}*v2 + {coeffs[2]:.2f}*v3 = 0")
```

---

# PART 3: BASIS

## 3.1 Definition & Intuition

### Mathematical Definition

**A basis for a vector space V is a set of vectors {b₁, b₂, ..., bₙ} that**:
1. **Spans V**: Every vector in V can be written as a linear combination
2. **Is linearly independent**: No vector is redundant

**In words**: A basis is the **minimal spanning set** or **maximal independent set**

### Geometric Intuition

A basis is like a **coordinate system**:
- Each basis vector is an "axis"
- Any vector's coordinates = coefficients in linear combination
- Changing basis = changing coordinate system

**Standard basis in ℝ²**:
```
e₁ = [1, 0]  (x-axis)
e₂ = [0, 1]  (y-axis)

Any vector [a, b] = a·e₁ + b·e₂
Coordinates: (a, b)
```

**Different basis**:
```
b₁ = [1, 1]
b₂ = [1, -1]

Same vector [2, 0] = 1·b₁ + 1·b₂
Different coordinates: (1, 1) in this basis!
```

---

## 3.2 Examples of Bases

### Example 1: Standard Basis in ℝ³

```
e₁ = [1, 0, 0]  (x-axis)
e₂ = [0, 1, 0]  (y-axis)
e₃ = [0, 0, 1]  (z-axis)

Properties:
✓ Independent: Only c₁e₁ + c₂e₂ + c₃e₃ = 0 when all cᵢ = 0
✓ Spans ℝ³: Any [a,b,c] = a·e₁ + b·e₂ + c·e₃

This is THE standard basis for ℝ³
```

### Example 2: Alternative Basis in ℝ²

```
b₁ = [1, 1]
b₂ = [1, -1]

Check independence:
c₁[1,1] + c₂[1,-1] = [0,0]
c₁ + c₂ = 0
c₁ - c₂ = 0
→ c₁ = c₂ = 0 ✓ Independent

Check span:
Any [a,b] = c₁[1,1] + c₂[1,-1]?
a = c₁ + c₂
b = c₁ - c₂
→ c₁ = (a+b)/2, c₂ = (a-b)/2 ✓ Spans ℝ²

This IS a basis for ℝ²!
```

### Example 3: Basis for a Plane in ℝ³

```
Plane: x + y + z = 0 (subspace of ℝ³)

Find basis:
Need vectors in plane and independent

b₁ = [1, -1, 0]  (check: 1 + (-1) + 0 = 0 ✓)
b₂ = [1, 0, -1]  (check: 1 + 0 + (-1) = 0 ✓)

Independence: Not parallel ✓
Span: Any [a, b, c] with a + b + c = 0?
      [a, b, c] = s[1,-1,0] + t[1,0,-1]
                = [s+t, -s, -t]
      Need: a = s+t, b = -s, c = -t
      → s = -b, t = -c, check: a = -b + (-c) ✓

This IS a basis for the plane!
Dimension of plane: 2 (two basis vectors)
```

---

## 3.3 Uniqueness of Representation

### Theorem: Coordinates Are Unique

**If {b₁, ..., bₙ} is a basis**, then every vector v has a **unique** representation:
```
v = c₁b₁ + c₂b₂ + ... + cₙbₙ
```

The coefficients [c₁, c₂, ..., cₙ] are called **coordinates of v** relative to the basis.

### Proof Sketch

```
Suppose v has two representations:
v = c₁b₁ + ... + cₙbₙ
v = d₁b₁ + ... + dₙbₙ

Subtract:
0 = (c₁-d₁)b₁ + ... + (cₙ-dₙ)bₙ

Since basis is independent:
c₁ - d₁ = 0, ..., cₙ - dₙ = 0

Therefore: c₁ = d₁, ..., cₙ = dₙ ✓
```

### Example: Two Coordinate Systems

```
Standard basis: {e₁=[1,0], e₂=[0,1]}
Alternative basis: {b₁=[1,1], b₂=[1,-1]}

Vector v = [3, 1]

In standard basis:
v = 3e₁ + 1e₂
Coordinates: [3, 1]ₛₜd

In alternative basis:
v = c₁[1,1] + c₂[1,-1]
3 = c₁ + c₂
1 = c₁ - c₂
→ c₁ = 2, c₂ = 1

v = 2b₁ + 1b₂
Coordinates: [2, 1]_alt

Same vector, different coordinates!
```

---

## 3.4 Finding a Basis

### Method 1: From Spanning Set (Remove Redundancy)

**Given**: Vectors that