    @staticmethod
    def find_basis(vectors, tol=1e-10):
        """Extract basis from spanning set"""
        A = np.array(vectors).T
        Q, R, P = qr(A, pivoting=True)
        
        # Find rank
        rank = np.sum(np.abs(np.diag(R)) > tol)
        
        # Return original vectors that form basis
        basis_indices = sorted(P[:rank])
        basis = [vectors[i] for i in basis_indices]
        
        return basis, basis_indices
    
    @staticmethod
    def extend_to_basis(vectors, dimension):
        """Extend independent set to basis of R^dimension"""
        current = np.array(vectors).T
        n_current = current.shape[1]
        
        if n_current >= dimension:
            return vectors  # Already have enough
        
        # Add standard basis vectors
        standard_basis = np.eye(dimension)
        augmented = np.column_stack([current, standard_basis])
        
        # Extract basis
        basis_vecs = [augmented[:, i] for i in range(augmented.shape[1])]
        basis, _ = LinearAlgebraOps.find_basis(basis_vecs)
        
        return basis[:dimension]
    
    # ========== COORDINATES & CHANGE OF BASIS ==========
    
    @staticmethod
    def coordinates_in_basis(v, basis):
        """Find coordinates of v in given basis"""
        P = np.array(basis).T
        return np.linalg.solve(P, v)
    
    @staticmethod
    def vector_from_coordinates(coords, basis):
        """Construct vector from coordinates in basis"""
        P = np.array(basis).T
        return P @ coords
    
    @staticmethod
    def change_of_basis_matrix(old_basis, new_basis):
        """Matrix to convert coordinates from old basis to new basis"""
        P_old = np.array(old_basis).T
        P_new = np.array(new_basis).T
        return np.linalg.solve(P_new, P_old)
    
    # ========== GRAM-SCHMIDT ==========
    
    @staticmethod
    def gram_schmidt(vectors, normalize=True):
        """Gram-Schmidt orthogonalization"""
        basis = []
        
        for v in vectors:
            w = np.array(v, dtype=float)
            
            # Remove components along previous basis vectors
            for u in basis:
                w = w - np.dot(w, u) * u
            
            # Check if dependent
            norm = np.linalg.norm(w)
            if norm < 1e-10:
                continue
            
            # Normalize if requested
            if normalize:
                w = w / norm
            
            basis.append(w)
        
        return basis
    
    @staticmethod
    def qr_decomposition(A):
        """QR decomposition using Gram-Schmidt"""
        vectors = [A[:, i] for i in range(A.shape[1])]
        Q_columns = LinearAlgebraOps.gram_schmidt(vectors, normalize=True)
        Q = np.column_stack(Q_columns)
        R = Q.T @ A
        return Q, R
    
    # ========== DIMENSION ==========
    
    @staticmethod
    def dimension(vectors, tol=1e-10):
        """Compute dimension of span"""
        return LinearAlgebraOps.span_dimension(vectors, tol)
    
    @staticmethod
    def nullity(A, tol=1e-10):
        """Compute nullity (dimension of null space)"""
        rank = np.linalg.matrix_rank(A, tol=tol)
        return A.shape[1] - rank
    
    @staticmethod
    def null_space_basis(A, tol=1e-10):
        """Find basis for null space of A"""
        U, s, Vt = svd(A)
        null_mask = s < tol
        rank = np.sum(~null_mask)
        
        if rank == len(s):
            return []  # Trivial null space
        
        # Null space vectors are last rows of Vt
        null_basis = [Vt[i, :] for i in range(rank, Vt.shape[0])]
        return null_basis


# ========== DEMONSTRATIONS ==========

def demonstrate_span():
    """Demonstrate span operations"""
    print("\n" + "="*60)
    print("SPAN DEMONSTRATIONS")
    print("="*60)
    
    v1 = [1, 2]
    v2 = [3, 1]
    target1 = [5, 4]
    target2 = [1, 0]
    
    print(f"\nVectors: v1={v1}, v2={v2}")
    
    # Test if in span
    is_in, coeffs = LinearAlgebraOps.is_in_span([v1, v2], target1)
    print(f"\nIs {target1} in span(v1, v2)? {is_in}")
    if is_in:
        print(f"  Coefficients: {coeffs}")
        reconstructed = coeffs[0]*np.array(v1) + coeffs[1]*np.array(v2)
        print(f"  Verification: {reconstructed}")
    
    is_in, coeffs = LinearAlgebraOps.is_in_span([v1, v2], target2)
    print(f"\nIs {target2} in span(v1, v2)? {is_in}")
    if is_in:
        print(f"  Coefficients: {coeffs}")
    
    # Dimension of span
    dim = LinearAlgebraOps.span_dimension([v1, v2])
    print(f"\nDimension of span(v1, v2): {dim}")

def demonstrate_independence():
    """Demonstrate linear independence"""
    print("\n" + "="*60)
    print("LINEAR INDEPENDENCE DEMONSTRATIONS")
    print("="*60)
    
    # Example 1: Independent
    v1 = [1, 0]
    v2 = [0, 1]
    print(f"\nExample 1: v1={v1}, v2={v2}")
    print(f"Are independent? {LinearAlgebraOps.are_independent([v1, v2])}")
    
    # Example 2: Dependent (parallel)
    v1 = [2, 4]
    v2 = [1, 2]
    print(f"\nExample 2: v1={v1}, v2={v2}")
    is_indep = LinearAlgebraOps.are_independent([v1, v2])
    print(f"Are independent? {is_indep}")
    if not is_indep:
        dep = LinearAlgebraOps.find_dependency([v1, v2])
        print(f"Dependency relation: {dep[0]:.2f}*v1 + {dep[1]:.2f}*v2 = 0")
    
    # Example 3: Three vectors in R^2 (must be dependent!)
    v1 = [1, 0]
    v2 = [0, 1]
    v3 = [1, 1]
    print(f"\nExample 3: Three vectors in R^2")
    print(f"v1={v1}, v2={v2}, v3={v3}")
    is_indep = LinearAlgebraOps.are_independent([v1, v2, v3])
    print(f"Are independent? {is_indep}")
    if not is_indep:
        dep = LinearAlgebraOps.find_dependency([v1, v2, v3])
        print(f"Dependency: {dep[0]:.2f}*v1 + {dep[1]:.2f}*v2 + {dep[2]:.2f}*v3 = 0")
        print(f"This means: v3 = {-dep[0]/dep[2]:.2f}*v1 + {-dep[1]/dep[2]:.2f}*v2")

def demonstrate_basis():
    """Demonstrate basis operations"""
    print("\n" + "="*60)
    print("BASIS DEMONSTRATIONS")
    print("="*60)
    
    # Find basis from spanning set
    spanning_set = [[1, 0], [0, 1], [1, 1], [2, 2]]
    print(f"\nSpanning set: {spanning_set}")
    basis, indices = LinearAlgebraOps.find_basis(spanning_set)
    print(f"Basis: {basis}")
    print(f"Basis vector indices: {indices}")
    print(f"Dimension: {len(basis)}")
    
    # Coordinates in different bases
    print("\n--- Coordinates in Different Bases ---")
    v = np.array([3, 1])
    standard_basis = [[1, 0], [0, 1]]
    alt_basis = [[1, 1], [1, -1]]
    
    coords_std = LinearAlgebraOps.coordinates_in_basis(v, standard_basis)
    coords_alt = LinearAlgebraOps.coordinates_in_basis(v, alt_basis)
    
    print(f"Vector v: {v}")
    print(f"Standard basis coordinates: {coords_std}")
    print(f"Alternative basis coordinates: {coords_alt}")
    
    # Verify reconstruction
    v_std = LinearAlgebraOps.vector_from_coordinates(coords_std, standard_basis)
    v_alt = LinearAlgebraOps.vector_from_coordinates(coords_alt, alt_basis)
    print(f"Reconstructed (standard): {v_std}")
    print(f"Reconstructed (alternative): {v_alt}")

def demonstrate_gram_schmidt():
    """Demonstrate Gram-Schmidt orthogonalization"""
    print("\n" + "="*60)
    print("GRAM-SCHMIDT DEMONSTRATIONS")
    print("="*60)
    
    v1 = [3, 4]
    v2 = [1, 7]
    
    print(f"\nOriginal vectors: v1={v1}, v2={v2}")
    
    # Check they're independent
    print(f"Are independent? {LinearAlgebraOps.are_independent([v1, v2])}")
    
    # Orthogonalize
    orthonormal = LinearAlgebraOps.gram_schmidt([v1, v2], normalize=True)
    print(f"\nOrthonormal basis:")
    for i, u in enumerate(orthonormal):
        print(f"  u{i+1} = [{u[0]:.4f}, {u[1]:.4f}]")
        print(f"       ||u{i+1}|| = {np.linalg.norm(u):.6f}")
    
    # Verify orthogonality
    if len(orthonormal) == 2:
        dot_prod = np.dot(orthonormal[0], orthonormal[1])
        print(f"\nu1 · u2 = {dot_prod:.10f} (should be ~0)")
    
    # Compare with QR decomposition
    A = np.array([v1, v2]).T
    Q, R = LinearAlgebraOps.qr_decomposition(A)
    print(f"\nQR Decomposition:")
    print(f"Q (orthonormal basis):")
    print(Q)
    print(f"\nR (upper triangular):")
    print(R)
    print(f"\nVerification: QR =")
    print(Q @ R)
    print(f"Original A =")
    print(A)

def demonstrate_dimension():
    """Demonstrate dimension concepts"""
    print("\n" + "="*60)
    print("DIMENSION DEMONSTRATIONS")
    print("="*60)
    
    # Various subspaces
    print("\n--- Line through origin in R^2 ---")
    line = [[2, 1]]
    dim_line = LinearAlgebraOps.dimension(line)
    print(f"Vectors: {line}")
    print(f"Dimension: {dim_line}")
    
    print("\n--- Plane in R^2 ---")
    plane = [[1, 0], [0, 1]]
    dim_plane = LinearAlgebraOps.dimension(plane)
    print(f"Vectors: {plane}")
    print(f"Dimension: {dim_plane}")
    
    print("\n--- Plane in R^3 ---")
    plane_3d = [[1, 0, 0], [0, 1, 0]]
    dim_plane_3d = LinearAlgebraOps.dimension(plane_3d)
    print(f"Vectors: {plane_3d}")
    print(f"Dimension: {dim_plane_3d}")
    
    # Rank-nullity theorem
    print("\n--- Rank-Nullity Theorem ---")
    A = np.array([[1, 2, 3],
                  [2, 4, 6]])
    
    rank = np.linalg.matrix_rank(A)
    nullity = LinearAlgebraOps.nullity(A)
    n_cols = A.shape[1]
    
    print(f"Matrix A:")
    print(A)
    print(f"\nrank(A) = {rank}")
    print(f"nullity(A) = {nullity}")
    print(f"Number of columns = {n_cols}")
    print(f"Rank-Nullity: {rank} + {nullity} = {n_cols} ✓")
    
    # Null space basis
    null_basis = LinearAlgebraOps.null_space_basis(A)
    if null_basis:
        print(f"\nNull space basis:")
        for i, v in enumerate(null_basis):
            print(f"  v{i+1} = {v}")
            print(f"  Verify Av{i+1} = {A @ v} (should be ~0)")

def ml_example_feature_selection():
    """ML Example: Removing dependent features"""
    print("\n" + "="*60)
    print("ML APPLICATION: FEATURE SELECTION")
    print("="*60)
    
    # Simulated features (some dependent)
    np.random.seed(42)
    n_samples = 100
    
    # Independent features
    feature1 = np.random.randn(n_samples)
    feature2 = np.random.randn(n_samples)
    
    # Dependent features
    feature3 = 2 * feature1 + 0.1 * np.random.randn(n_samples)  # Almost = 2*feature1
    feature4 = feature1 + feature2  # Exactly = feature1 + feature2
    
    X = np.column_stack([feature1, feature2, feature3, feature4])
    
    print(f"\nOriginal features: {X.shape[1]} features")
    print("Features:")
    print("  1. Independent")
    print("  2. Independent")
    print("  3. ≈ 2 × feature1 (dependent!)")
    print("  4. = feature1 + feature2 (dependent!)")
    
    # Check independence
    features_as_vectors = [X[:, i] for i in range(X.shape[1])]
    is_indep = LinearAlgebraOps.are_independent(features_as_vectors)
    print(f"\nAre all features independent? {is_indep}")
    
    # Find dependency
    if not is_indep:
        dep = LinearAlgebraOps.find_dependency(features_as_vectors)
        print(f"\nDependency relation:")
        for i, coef in enumerate(dep):
            print(f"  {coef:.3f} × feature{i+1}")
    
    # Find basis (independent features)
    basis, indices = LinearAlgebraOps.find_basis(features_as_vectors)
    print(f"\nIndependent features (basis): {indices}")
    print(f"Reduced from {X.shape[1]} to {len(indices)} features")
    
    X_reduced = X[:, indices]
    print(f"\nReduced feature matrix shape: {X_reduced.shape}")

def ml_example_pca_basis():
    """ML Example: PCA as basis change"""
    print("\n" + "="*60)
    print("ML APPLICATION: PCA AS BASIS CHANGE")
    print("="*60)
    
    # Generate correlated 2D data
    np.random.seed(42)
    n_samples = 100
    
    # Data along diagonal with noise
    t = np.linspace(0, 10, n_samples)
    X = np.column_stack([
        t + 0.5 * np.random.randn(n_samples),
        t + 0.5 * np.random.randn(n_samples)
    ])
    
    # Center data
    X_centered = X - X.mean(axis=0)
    
    print(f"Data shape: {X.shape}")
    print(f"Original basis: Standard (pixel coordinates)")
    
    # Compute covariance
    cov = (X_centered.T @ X_centered) / n_samples
    print(f"\nCovariance matrix:")
    print(cov)
    
    # Eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    # Sort by decreasing eigenvalue
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    print(f"\nEigenvalues: {eigenvalues}")
    print(f"Eigenvectors (new basis):")
    for i in range(len(eigenvalues)):
        print(f"  PC{i+1}: {eigenvectors[:, i]}")
    
    # Variance explained
    total_var = eigenvalues.sum()
    var_explained = eigenvalues / total_var
    print(f"\nVariance explained:")
    for i, var in enumerate(var_explained):
        print(f"  PC{i+1}: {var:.2%}")
    
    # Project onto principal components
    X_pca = X_centered @ eigenvectors
    
    print(f"\nOriginal coordinates (first 3 samples):")
    print(X_centered[:3])
    print(f"\nPCA coordinates (first 3 samples):")
    print(X_pca[:3])
    
    # Keep only first component (dimension reduction)
    X_reduced = X_pca[:, :1]
    print(f"\nDimension reduced: 2D → 1D")
    print(f"Variance retained: {var_explained[0]:.2%}")

if __name__ == "__main__":
    # Run all demonstrations
    demonstrate_span()
    demonstrate_independence()
    demonstrate_basis()
    demonstrate_gram_schmidt()
    demonstrate_dimension()
    ml_example_feature_selection()
    ml_example_pca_basis()
    
    print("\n" + "="*60)
    print("ALL DEMONSTRATIONS COMPLETE!")
    print("="*60)
```

---

# PART 8: SUMMARY & KEY TAKEAWAYS

## 8.1 The Big Picture

### How Concepts Connect

```
Linear Combinations (Section 1.1)
        ↓
    SPAN (reachable vectors)
        ↓
    Are any redundant?
        ↓
LINEAR INDEPENDENCE (no redundancy)
        ↓
    Minimal spanning set?
        ↓
    BASIS (minimal + spanning)
        ↓
    How many vectors?
        ↓
    DIMENSION (size of basis)
```

### The Three Pillars

**1. SPAN** - What can we reach?
- Set of all linear combinations
- Tells us coverage/expressiveness

**2. LINEAR INDEPENDENCE** - Is anything redundant?
- No vector is combination of others
- Tells us efficiency/uniqueness

**3. BASIS** - Optimal coordinate system
- Independent + spanning
- Tells us intrinsic dimension

---

## 8.2 Essential Formulas

```
SPAN:
span(v₁, ..., vₖ) = {c₁v₁ + ... + cₖvₖ : all cᵢ ∈ ℝ}

LINEAR INDEPENDENCE:
c₁v₁ + ... + cₖvₖ = 0 ⟹ all cᵢ = 0

BASIS:
1. Spans the space
2. Linearly independent
⟺ Every vector has unique representation

DIMENSION:
dim(V) = number of vectors in any basis

RANK-NULLITY:
rank(A) + nullity(A) = number of columns
```

---

## 8.3 ML Applications Summary

| Concept | ML Application | Why It Matters |
|---------|---------------|----------------|
| **Span** | Data representation | Can model represent all data? |
| **Independence** | Feature selection | Remove redundant features |
| **Basis** | Coordinate systems | PCA, embeddings, learned features |
| **Dimension** | Model complexity | Embedding size, latent dimensions |
| **Change of basis** | Feature transformation | PCA, autoencoders, word2vec |
| **Orthogonal basis** | Decorrelated features | Whitening, ICA |
| **Rank** | Matrix factorization | Low-rank approximations, compression |

---

## 8.4 Common Mistakes to Avoid

### Mistake 1: Confusing Span with Independence
```
❌ "If vectors span ℝⁿ, they're independent"
✓ FALSE! They could be dependent and still span

Example: {[1,0], [0,1], [1,1]} spans ℝ² but dependent
```

### Mistake 2: Wrong Number of Basis Vectors
```
❌ "Any n vectors in ℝⁿ form a basis"
✓ FALSE! They must also be independent

Example: {[1,0], [2,0]} - two vectors in ℝ², but NOT a basis
```

### Mistake 3: Thinking Coordinates Don't Change
```
❌ "Vector [2,3] always has coordinates [2,3]"
✓ FALSE! Depends on basis

In standard basis: [2,3]
In basis {[1,1], [1,-1]}: [2.5, -0.5]
```

### Mistake 4: Ignoring Numerical Precision
```python
# ❌ Exact comparison
if np.linalg.det(A) == 0:
    print("Singular!")

# ✓ Use tolerance
if abs(np.linalg.det(A)) < 1e-10:
    print("Numerically singular!")
```

---

## 8.5 Self-Assessment

### Can You Answer These?

**Conceptual**:
1. What's the difference between span and linear independence?
2. Why must all bases have the same size?
3. How is dimension related to degrees of freedom?
4. What's the geometric meaning of linear independence?

**Computational**:
1. Test if [1,2,3] is in span of {[1,0,1], [0,1,0]}
2. Determine if {[1,2], [3,4], [5,6]} are independent
3. Find basis for span of {[1,1,0], [0,1,1], [1,0,1]}
4. Compute coordinates of [5,3] in basis {[1,1], [1,-1]}

**ML Application**:
1. Why remove linearly dependent features?
2. How does PCA change basis?
3. Why is low-rank useful for recommender systems?
4. What's the dimension of word embeddings and why?

**If you can answer all these, you're ready to move on!**

---

## 8.6 Practice Problems

### Problem Set 1: Span

**1.** Is [7, 5] in span of {[1,2], [3,1]}?

**2.** Find all vectors in span of {[1,0,-1], [0,1,1]} with first coordinate = 3

**3.** What's the dimension of span of {[1,1,1], [2,2,2], [1,2,3]}?

### Problem Set 2: Linear Independence

**4.** Are these independent in ℝ³? {[1,0,0], [1,1,0], [1,1,1]}

**5.** Find a dependency relation for {[1,2,3], [2,4,6], [1,1,1]}

**6.** What's the maximum number of independent vectors in ℝ⁵?

### Problem Set 3: Basis

**7.** Find a basis for the plane x + y + z = 0 in ℝ³

**8.** Is {[1,1], [1,-1]} a basis for ℝ²?

**9.** Find coordinates of [4,2] in basis {[1,1], [1,-1]}

### Problem Set 4: Dimension

**10.** What's dim(null space of [1 2 3])?

**11.** Find a basis for column space of A = [[1,2],[2,4],[3,6]]

**12.** Verify rank-nullity theorem for A = [[1,0,1],[0,1,1]]

---

## 8.7 Next Steps

### You're Now Ready For:

**Section 2: Matrices & Linear Transformations**
- Matrix-vector multiplication uses span
- Null space and column space use basis concepts
- Rank uses dimension
- Matrix inverse requires basis understanding

**Section 3: Eigenvalues & Eigenvectors**
- Finding special basis vectors
- Diagonalization = change of basis
- Eigenspaces are subspaces

**Section 4: SVD & PCA**
- Optimal basis for data
- Dimension reduction
- Connects everything!

---

## 🎉 CONGRATULATIONS!

You've mastered:
✅ **Span** - reachable vectors
✅ **Linear independence** - no redundancy
✅ **Basis** - optimal coordinate system
✅ **Dimension** - intrinsic size
✅ **Gram-Schmidt** - orthonormal bases
✅ **Change of basis** - different views
✅ **ML applications** - PCA, feature selection, embeddings

**These are the CORE concepts of linear algebra!**

Everything else in linear algebra and ML builds on these foundations.

---

**End of Section 1.4: Linear Independence, Span, and Basis**

**Concepts mastered**: 50+  
**Theorems understood**: 15+  
**Implementations**: 20+ functions  
**ML applications**: 8+  

**You're doing amazing! The hardest conceptual part is done! 🌟**

---

# 🔜 PREVIEW: What's Next

## Section 2.1: Matrices & Matrix Operations

Building on what you know:
- **Matrix as collection of vectors** (uses span, independence)
- **Matrix-vector multiplication** (uses linear combinations)
- **Column space** (uses span)
- **Null space** (uses basis)
- **Rank** (uses dimension)

**You already understand the concepts!** 
Now we just apply them to matrices.

**Ready to continue?** 🚀### Method 1: From Spanning Set (Remove Redundancy)

**Given**: Vectors that span a space (possibly dependent)
**Goal**: Remove dependent vectors to get basis

**Algorithm**:
1. Start with spanning set {v₁, v₂, ..., vₖ}
2. Check if v₁ is zero. If not, keep it.
3. For each vᵢ (i > 1):
   - If vᵢ is in span of {v₁, ..., vᵢ₋₁}, remove it
   - Otherwise, keep it
4. Remaining vectors form a basis

**Example**:
```
Spanning set in ℝ²: {[1,0], [0,1], [1,1], [2,2]}

Step 1: Keep [1,0] (non-zero)
Step 2: Keep [0,1] (not in span of [1,0])
Step 3: Remove [1,1] = 1[1,0] + 1[0,1] (in span!)
Step 4: Remove [2,2] = 2[1,0] + 2[0,1] (in span!)

Basis: {[1,0], [0,1]}
```

### Method 2: Row Reduction

**Algorithm**:
1. Put vectors as rows in matrix
2. Row reduce to row echelon form
3. Non-zero rows form a basis

**Example**:
```
Vectors: v₁=[1,2,3], v₂=[2,4,6], v₃=[1,1,1]

Matrix: [1  2  3]
        [2  4  6]
        [1  1  1]

Row reduce:
[1  2  3]
[2  4  6]   R2 - 2R1
[1  1  1]   R3 - R1

[1  2  3]
[0  0  0]   ← Dependent!
[0 -1 -2]

[1  2  3]
[0 -1 -2]   ← Swap R2 and R3
[0  0  0]

Basis vectors (non-zero rows): {[1,2,3], [0,-1,-2]}
Or original vectors: {v₁, v₃}
```

### Method 3: Column Space (for Matrix)

**To find basis for column space of matrix A**:
1. Row reduce A to echelon form
2. Identify pivot columns
3. Corresponding columns of ORIGINAL A form basis

**Example**:
```
A = [1  2  3]
    [2  4  7]
    [3  6  10]

Row reduce:
[1  2  3]
[0  0  1]  ← Pivot in columns 1 and 3
[0  0  1]

Basis for C(A): {column 1 of A, column 3 of A}
              = {[1,2,3]ᵀ, [3,7,10]ᵀ}
```

---

## 3.5 Change of Basis

### Concept

**Same vector, different coordinates** depending on basis!

**Setup**:
- Standard basis: S = {e₁, e₂, ..., eₙ}
- New basis: B = {b₁, b₂, ..., bₙ}
- Vector: v

**Questions**:
1. Given [v]_S (coordinates in S), find [v]_B?
2. Given [v]_B, find [v]_S?

### Change of Basis Matrix

**Definition**: Matrix P where columns are new basis vectors
```
P = [b₁ b₂ ... bₙ]  (basis vectors as columns)
```

**Conversion**:
```
v = P[v]_B  (from B-coordinates to standard)

[v]_B = P⁻¹v  (from standard to B-coordinates)
```

### Example: 2D Rotation Basis

```
Standard basis: S = {[1,0], [0,1]}
Rotated basis (45°): B = {[1/√2, 1/√2], [-1/√2, 1/√2]}

Change of basis matrix:
P = [1/√2  -1/√2]
    [1/√2   1/√2]

Vector: v = [1, 0] in standard coordinates

Find [v]_B:
[v]_B = P⁻¹[1, 0]

P⁻¹ = [1/√2   1/√2]  (for orthogonal matrix, P⁻¹ = Pᵀ)
      [-1/√2  1/√2]

[v]_B = [1/√2   1/√2][1] = [1/√2]
        [-1/√2  1/√2][0]   [-1/√2]

Interpretation: Vector [1,0] has coordinates [1/√2, -1/√2] in rotated basis
```

---

## 3.6 Properties of Bases

### Property 1: All Bases Have Same Size

**Theorem**: All bases for a vector space V have the same number of vectors.

This number is called the **dimension** of V: dim(V)

### Property 2: Basis is Minimal Spanning Set

If you remove any vector from a basis, it no longer spans.

### Property 3: Basis is Maximal Independent Set

If you add any vector to a basis, the set becomes dependent.

### Property 4: Testing for Basis

A set {v₁, ..., vₖ} is a basis for V if and only if:
- It has exactly dim(V) vectors, AND
- It's linearly independent (OR it spans V)

*You only need to check one condition!*

---

## 3.7 Implementation

```python
import numpy as np

def find_basis(vectors, tol=1e-10):
    """
    Find basis from spanning set by removing dependent vectors
    
    Args:
        vectors: List of vectors (possibly dependent)
        tol: Tolerance for numerical comparison
    
    Returns:
        list: Basis vectors, list: Indices of basis vectors in original list
    """
    A = np.array(vectors).T  # Vectors as columns
    n_vectors = len(vectors)
    
    # Use QR decomposition with column pivoting
    Q, R, P = scipy.linalg.qr(A, pivoting=True)
    
    # Find rank (number of non-zero diagonal elements in R)
    rank = np.sum(np.abs(np.diag(R)) > tol)
    
    # Basis vector indices
    basis_indices = P[:rank]
    
    # Extract basis vectors
    basis = [vectors[i] for i in basis_indices]
    
    return basis, basis_indices

def coordinates_in_basis(v, basis):
    """
    Find coordinates of vector v in given basis
    
    Args:
        v: Vector
        basis: List of basis vectors
    
    Returns:
        array: Coordinates [c1, c2, ..., cn] where v = c1*b1 + c2*b2 + ...
    """
    # Form change-of-basis matrix (basis vectors as columns)
    P = np.array(basis).T
    
    # Solve P * coords = v
    coords = np.linalg.solve(P, v)
    
    return coords

def change_coordinates(coords_old, basis_old, basis_new):
    """
    Convert coordinates from one basis to another
    
    Args:
        coords_old: Coordinates in old basis
        basis_old: Old basis vectors
        basis_new: New basis vectors
    
    Returns:
        array: Coordinates in new basis
    """
    # Convert to standard coordinates
    P_old = np.array(basis_old).T
    v_standard = P_old @ coords_old
    
    # Convert to new basis
    coords_new = coordinates_in_basis(v_standard, basis_new)
    
    return coords_new

# Example usage
print("=" * 60)
print("BASIS OPERATIONS EXAMPLES")
print("=" * 60)

# Example 1: Find basis from spanning set
print("\nExample 1: Find basis from spanning set")
spanning_set = [[1, 0], [0, 1], [1, 1], [2, 2]]
basis, indices = find_basis(spanning_set)
print(f"Spanning set: {spanning_set}")
print(f"Basis: {basis}")
print(f"Basis indices: {indices}")

# Example 2: Coordinates in different bases
print("\nExample 2: Coordinates in different bases")
v = np.array([3, 1])
standard_basis = [[1, 0], [0, 1]]
alt_basis = [[1, 1], [1, -1]]

coords_std = coordinates_in_basis(v, standard_basis)
coords_alt = coordinates_in_basis(v, alt_basis)

print(f"Vector: {v}")
print(f"Standard basis coordinates: {coords_std}")
print(f"Alternative basis coordinates: {coords_alt}")

# Verify
v_reconstructed_std = coords_std[0] * np.array(standard_basis[0]) + coords_std[1] * np.array(standard_basis[1])
v_reconstructed_alt = coords_alt[0] * np.array(alt_basis[0]) + coords_alt[1] * np.array(alt_basis[1])
print(f"Reconstructed (standard): {v_reconstructed_std}")
print(f"Reconstructed (alternative): {v_reconstructed_alt}")

# Example 3: Change of basis
print("\nExample 3: Change of basis")
coords_in_std = np.array([3, 1])
coords_in_alt = change_coordinates(coords_in_std, standard_basis, alt_basis)
print(f"Coordinates in standard basis: {coords_in_std}")
print(f"Coordinates in alternative basis: {coords_in_alt}")
```

---

# PART 4: DIMENSION

## 4.1 Definition

**The dimension of a vector space V** is the number of vectors in any basis for V.

```
dim(V) = number of vectors in a basis for V
```

**Notation**: dim(V), or sometimes dim_ℝ(V) to specify field

### Why Well-Defined?

**Theorem**: All bases for V have the same number of vectors.

**Proof sketch**: 
- If one basis had k vectors and another had m > k vectors
- The larger set would be dependent (too many vectors)
- Contradiction!

---

## 4.2 Dimensions of Common Spaces

### Standard Spaces

```
dim(ℝⁿ) = n
- Standard basis: {e₁, e₂, ..., eₙ}
- n independent vectors

dim({0}) = 0
- Only contains zero vector
- Empty set is basis (by convention)

dim(ℝ²) = 2
dim(ℝ³) = 3
dim(ℝ¹⁰⁰) = 100
```

### Subspaces

**Lines through origin in ℝⁿ**:
```
L = span{v} where v ≠ 0
dim(L) = 1

Example: Line through [2,3] in ℝ²
Basis: {[2,3]}
Dimension: 1
```

**Planes through origin in ℝ³**:
```
P = span{v₁, v₂} where v₁, v₂ independent
dim(P) = 2

Example: xy-plane in ℝ³
Basis: {[1,0,0], [0,1,0]}
Dimension: 2
```

### Solution Spaces

**Null space of matrix A**:
```
N(A) = {x : Ax = 0}
dim(N(A)) = n - rank(A)  (rank-nullity theorem)

Example: A = [1 2 3]  (1×3 matrix)
             
Null space: {x : x₁ + 2x₂ + 3x₃ = 0}
dim(N(A)) = 3 - 1 = 2
Basis: {[-2, 1, 0], [-3, 0, 1]}
```

---

## 4.3 Dimension Formula

### Rank-Nullity Theorem

**For matrix A ∈ ℝᵐˣⁿ**:
```
dim(C(A)) + dim(N(A)) = n

Where:
- C(A) = column space (range)
- N(A) = null space (kernel)
- n = number of columns
```

**In words**: 
```
rank + nullity = number of variables
```

### Example

```
A = [1 2 0]
    [2 4 1]

Row reduce:
[1 2 0]
[0 0 1]

Pivot columns: 1 and 3
rank(A) = 2

nullity(A) = 3 - 2 = 1

Check:
Null space basis: {[-2, 1, 0]ᵀ}
dim(N(A)) = 1 ✓

Column space basis: {[1, 2]ᵀ, [0, 1]ᵀ}
dim(C(A)) = 2 ✓

2 + 1 = 3 ✓
```

---

## 4.4 Dimension and Independence

### Key Results

**In ℝⁿ**:
1. **At most n independent vectors**: Any set of n+1 vectors is dependent
2. **Need exactly n vectors for basis**: Less than n won't span, more than n will be dependent
3. **n independent vectors span**: If you have n independent vectors in ℝⁿ, they automatically span ℝⁿ

### Example Applications

```
In ℝ³:
- 2 vectors: Can be independent, but won't span (span a plane)
- 3 vectors: Can form basis (independent AND span)
- 4 vectors: MUST be dependent (too many!)

In feature space ℝ¹⁰⁰⁰:
- 500 data samples: Can be independent
- 1000 samples: Can form basis (if independent)
- 1001 samples: Must have dependency (too many!)
```

---

# PART 5: CONNECTIONS TO MACHINE LEARNING

## 5.1 Feature Selection & Linear Independence

### Problem: Redundant Features

**Scenario**: Dataset with correlated features

```
Features for house prices:
- Area in sq ft
- Area in sq meters (redundant! = 0.0929 × area_sqft)
- Number of rooms
- Price per sq ft (redundant! = price / area_sqft)

These features are LINEARLY DEPENDENT!
```

### Why It Matters

**Issues with dependent features**:
1. **Multicollinearity**: Unstable coefficient estimates
2. **Overfitting**: Model learns noise
3. **Computational cost**: Inverting singular matrices
4. **Interpretability**: Can't determine individual feature importance

### Solution: Remove Dependent Features

```python
def remove_dependent_features(X, threshold=0.95):
    """
    Remove linearly dependent (highly correlated) features
    
    Args:
        X: Feature matrix (n_samples × n_features)
        threshold: Correlation threshold for removal
    
    Returns:
        X_filtered, kept_indices
    """
    corr_matrix = np.corrcoef(X.T)
    to_remove = set()
    
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            if abs(corr_matrix[i, j]) > threshold:
                to_remove.add(j)  # Remove second feature
    
    kept_indices = [i for i in range(X.shape[1]) if i not in to_remove]
    return X[:, kept_indices], kept_indices
```

---

## 5.2 PCA & Basis Change

### PCA as Finding Optimal Basis

**Principal Component Analysis**:
- Finds **new orthogonal basis** for data
- Basis vectors = directions of maximum variance
- Dimension reduction = keeping top k basis vectors

**Mathematical Process**:
```
1. Center data: X̃ = X - mean(X)
2. Compute covariance: C = (1/n)X̃ᵀX̃
3. Find eigenvalues/eigenvectors of C
4. Eigenvectors form new basis (principal components)
5. Project data: Z = X̃V_k (keep top k components)
```

**Example**: MNIST (784 dimensions → 50 dimensions)
```
Original basis: Pixel values (standard basis in ℝ⁷⁸⁴)
PCA basis: 50 principal components
- Component 1: Captures overall intensity
- Component 2: Captures vertical vs horizontal strokes
- Component 3: Captures curvature
- ...

Dimension reduced from 784 to 50!
Retains ~95% of variance
```

### Why PCA Works (Basis Perspective)

```
Original: v = a₁e₁ + a₂e₂ + ... + a₇₈₄e₇₈₄  (784 coefficients)
PCA: v ≈ c₁p₁ + c₂p₂ + ... + c₅₀p₅₀  (50 coefficients!)

Where pᵢ are principal components (new basis)

Information preserved because:
- First components capture most variance
- Last components mostly noise
```

---

## 5.3 Word Embeddings & Dimension

### Problem: Vocabulary Size

```
Vocabulary: 50,000 words
One-hot encoding: Each word = 50,000-dimensional vector
Dimension = 50,000 (very sparse!)

Issues:
- High dimensional
- No semantic information
- Inefficient
```

### Solution: Dense Embeddings

```
Word2Vec/GloVe: Map words to ℝᵈ where d ≈ 100-300

Dimension reduced from 50,000 to 300!

New basis:
- Dimension 1: Gender (male vs female)
- Dimension 2: Royalty (king vs commoner)
- Dimension 3: Animacy (living vs non-living)
- ...

This is a learned basis for semantic space!
```

### Mathematical View

```
Embedding matrix E ∈ ℝ⁵⁰⁰⁰⁰ˣ³⁰⁰

Each row = embedding for one word
Columns = basis vectors in semantic space

Word "king" = E[word_id, :] ∈ ℝ³⁰⁰

This is a change of basis:
- From 50,000-dim sparse space
- To 300-dim dense semantic space
```

---

## 5.4 Neural Network Layers & Dimension

### Each Layer Changes Dimension/Basis

**Layer computation**:
```
h = σ(Wx + b)

Where:
- x ∈ ℝⁿ: Input
- W ∈ ℝᵐˣⁿ: Weight matrix
- h ∈ ℝᵐ: Output

Wx is change of basis + dimension change!
```

### Example: Image Classification

```
Layer 0: Input image (784 pixels)
         Dimension: 784
         Basis: Pixel values

Layer 1: Hidden layer (128 neurons)
         Dimension: 128
         Basis: Learned features (edges, corners)
         
Layer 2: Hidden layer (64 neurons)
         Dimension: 64
         Basis: Higher-level features (shapes, parts)
         
Layer 3: Output (10 classes)
         Dimension: 10
         Basis: Class probabilities

784 → 128 → 64 → 10 (dimension reduction!)
```

### Why Dimension Reduction Works

```
Natural images lie on lower-dimensional manifold
- Not all 784-dimensional vectors are valid images
- Images have structure/patterns
- Can be represented in lower dimension

Network learns:
- Good low-dimensional representation
- Relevant features
- Discriminative directions
```

---

## 5.5 Rank in Machine Learning

### Low-Rank Approximations

**Matrix Factorization** (Recommender Systems):
```
Rating matrix R ∈ ℝᵐˣⁿ (users × items)
Assume low rank: R ≈ UVᵀ

Where:
- U ∈ ℝᵐˣᵏ (user factors)
- V ∈ ℝⁿˣᵏ (item factors)
- k << min(m,n) (low rank!)

Dimension of representation: k (latent factors)
```

**Example**: Netflix
```
Users: 100 million
Movies: 10,000
Full matrix: 100M × 10K = 1 trillion entries!

Low-rank (k=20):
U: 100M × 20 = 2 billion
V: 10K × 20 = 200 thousand
Total: 2 billion parameters (1000× smaller!)

Works because user preferences lie in low-dimensional space
```

### Neural Network Compression

**Low-Rank Weight Matrices**:
```
Original: W ∈ ℝᵐˣⁿ (mn parameters)
Factored: W ≈ UV where U ∈ ℝᵐˣᵏ, V ∈ ℝᵏˣⁿ

Parameters: mk + kn << mn (if k << min(m,n))

Example: m=1000, n=1000, k=10
Original: 1,000,000 parameters
Factored: 10,000 + 10,000 = 20,000 parameters
Compression: 50×!
```

---

## 5.6 Span & Data Representation

### Span of Training Data

**Question**: Can model generalize to new data?

**Mathematical view**:
```
Training data: {x₁, x₂, ..., x_N} ⊂ ℝᵈ

If new datapoint x_new ∈ span({x₁, ..., x_N}):
  - Can be represented by training data
  - Model should generalize well

If x_new ∉ span({x₁, ..., x_N}):
  - Extrapolation required
  - Model may fail
```

### Example: Limited Training Data

```
Training in ℝ¹⁰⁰⁰:
- 500 samples
- These span a 500-dimensional subspace (at most)
- Remaining 500 dimensions: No training information!

Test point with component in "unseen" dimensions:
- Model has no data here
- Pure extrapolation
- Risk of poor performance
```

---

# PART 6: ADVANCED TOPICS

## 6.1 Gram-Schmidt Orthogonalization

### Purpose: Create Orthonormal Basis

**Given**: Linearly independent vectors {v₁, v₂, ..., vₖ}
**Goal**: Orthonormal basis {u₁, u₂, ..., uₖ} with same span

**Algorithm**:
```
u₁ = v₁ / ||v₁||  (normalize first vector)

For i = 2 to k:
    w_i = v_i - Σⱼ₌₁ⁱ⁻¹ (v_i · u_j)u_j  (remove components along previous u's)
    u_i = w_i / ||w_i||  (normalize)
```

**Geometric idea**: Project out components, then normalize

### Example (2D)

```
v₁ = [3, 4]
v₂ = [1, 7]

Step 1: Normalize v₁
||v₁|| = 5
u₁ = [3/5, 4/5] = [0.6, 0.8]

Step 2: Remove u₁ component from v₂
v₂ · u₁ = (1)(0.6) + (7)(0.8) = 6.2
w₂ = v₂ - 6.2u₁
   = [1, 7] - 6.2[0.6, 0.8]
   = [1, 7] - [3.72, 4.96]
   = [-2.72, 2.04]

Step 3: Normalize w₂
||w₂|| = √(2.72² + 2.04²) ≈ 3.4
u₂ = [-2.72, 2.04]/3.4 ≈ [-0.8, 0.6]

Result: Orthonormal basis {[0.6, 0.8], [-0.8, 0.6]}

Verify orthogonality:
u₁ · u₂ = (0.6)(-0.8) + (0.8)(0.6) = -0.48 + 0.48 = 0 ✓

Verify normalization:
||u₁|| = 1, ||u₂|| = 1 ✓
```

### Implementation

```python
def gram_schmidt(vectors):
    """
    Gram-Schmidt orthogonalization
    
    Args:
        vectors: List of linearly independent vectors
    
    Returns:
        list: Orthonormal basis vectors
    """
    basis = []
    
    for v in vectors:
        # Start with current vector
        w = np.array(v, dtype=float)
        
        # Remove components along previous basis vectors
        for u in basis:
            w = w - np.dot(w, u) * u
        
        # Normalize
        norm = np.linalg.norm(w)
        if norm < 1e-10:
            continue  # Skip if dependent
        
        basis.append(w / norm)
    
    return basis

# Example
v1 = [3, 4]
v2 = [1, 7]
orthonormal_basis = gram_schmidt([v1, v2])
print("Orthonormal basis:")
for i, u in enumerate(orthonormal_basis):
    print(f"u{i+1} = {u}")
```

---

## 6.2 QR Decomposition

### Connection to Gram-Schmidt

**QR decomposition**: A = QR
- Q: Orthogonal matrix (columns are orthonormal)
- R: Upper triangular matrix

**Gram-Schmidt produces QR decomposition!**

```
Given A = [v₁ v₂ ... vₖ] (columns)
Gram-Schmidt gives: Q = [u₁ u₂ ... uₖ] (orthonormal columns)

Then: A = QR where R captures the coefficients used in Gram-Schmidt
```

### Example

```
A = [3 1]
    [4 7]

From Gram-Schmidt above:
Q = [0.6  -0.8]
    [0.8   0.6]

Compute R = QᵀA:
R = [0.6  0.8][3 1]  = [5   6.2]
    [-0.8 0.6][4 7]    [0   3.4]

Verify: QR = [0.6  -0.8][5   6.2]  = [3  1]  = A ✓
           [0.8   0.6][0   3.4]    [4  7]
```

### ML Application: Solving Least Squares

```
Normal equations: AᵀAx = Aᵀb
Can be numerically unstable!

With QR: A = QR
AᵀAx = Aᵀb
(QR)ᵀ(QR)x = (QR)ᵀb
RᵀQᵀQRx = RᵀQᵀb
RᵀRx = RᵀQᵀb  (since QᵀQ = I)
Rx = Qᵀb  (multiply both sides by (RᵀR)⁻¹Rᵀ = R⁻¹)

Solve by back substitution (R is triangular)!

More stable than normal equations!
```

---

## 6.3 Coordinate Systems in ML

### Different Views of Same Data

**Example**: Face images

**Pixel basis**:
```
Each image = [pixel₁, pixel₂, ..., pixel₁₀₀₀₀]
Dimension: 10,000
Basis: Standard (pixel locations)
```

**PCA basis (Eigenfaces)**:
```
Each image ≈ c₁(face₁) + c₂(face₂) + ... + c₅₀(face₅₀)
Dimension: 50 (reduced!)
Basis: Principal components (eigenfaces)

face₁ ≈ "average face"
face₂ ≈ "lighting variation"
face₃ ≈ "expression variation"
...
```

**Autoencoder basis (Learned)**:
```
Encoder: image → z ∈ ℝ⁵⁰
Decoder: z → reconstructed image

z are coordinates in learned 50-D basis
Decoder weights form basis vectors
```

### Why Multiple Bases Matter

Different bases reveal different structure:
- **Pixel basis**: Good for exact representation
- **Fourier basis**: Good for frequency analysis
- **Wavelet basis**: Good for multi-scale features
- **Learned basis** (PCA, autoencoders): Good for task-specific representation

---

# PART 7: COMPLETE CODE LIBRARY

```python
import numpy as np
from scipy.linalg import qr, svd

class LinearAlgebraOps:
    """Complete linear independence, span, basis operations"""
    
    # ========== SPAN ==========
    
    @staticmethod
    def is_in_span(vectors, target, tol=1e-10):
        """Check if target is in span of vectors"""
        A = np.array(vectors).T
        b = np.array(target)
        
        try:
            coeffs, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
            reconstructed = A @ coeffs
            error = np.linalg.norm(reconstructed - b)
            return error < tol, coeffs if error < tol else None
        except:
            return False, None
    
    @staticmethod
    def span_dimension(vectors, tol=1e-10):
        """Compute dimension of span (rank)"""
        A = np.array(vectors).T
        return np.linalg.matrix_rank(A, tol=tol)
    
    # ========== LINEAR INDEPENDENCE ==========
    
    @staticmethod
    def are_independent(vectors, tol=1e-10):
        """Check if vectors are linearly independent"""
        A = np.array(vectors).T
        rank = np.linalg.matrix_rank(A, tol=tol)
        return rank == len(vectors)
    
    @staticmethod
    def find_dependency(vectors, tol=1e-10):
        """Find dependency relation if dependent"""
        A = np.array(vectors).T
        U, s, Vt = svd(A)
        
        # Find null space
        null_mask = s < tol
        if not np.any(null_mask):
            return None
        
        # Return null space vector (dependency relation)
        null_vector = Vt[-1, :]
        return null_vector / null_vector[np.argmax(np.abs(null_vector))]
    
    # ========== BASIS ==========
    
    @staticmethod
    def find_basis(vectors, tol=1e-10):
        """Extract basis from spanning set"""
        A = np.array(vectors).T# Linear Independence, Span, and Basis: Complete Guide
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