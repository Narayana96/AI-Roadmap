# Complete Linear Algebra Concepts for AI/ML Engineering

**Complete roadmap of ALL linear algebra topics from foundations to advanced research-level concepts**

---

## 📊 Concept Hierarchy Overview

```
FOUNDATIONS (Week 1-2)
├── Vectors & Vector Spaces
├── Matrices & Matrix Operations
├── Linear Transformations
└── Eigenvalues & Eigenvectors

INTERMEDIATE (Week 2-3)
├── Matrix Decompositions
├── Orthogonality & Projections
├── Vector Spaces Theory
└── Linear Systems

ADVANCED (Week 3-4)
├── Advanced Decompositions
├── Numerical Linear Algebra
├── Special Matrices & Structures
└── Applications to ML/AI
```

---

# PART 1: VECTOR FUNDAMENTALS

## 1.1 Vectors Basics

### Core Concepts
- **Vector definition**: Ordered list of numbers (element of ℝⁿ)
- **Geometric interpretation**: Arrow in space (magnitude + direction)
- **Algebraic representation**: Column vector, row vector
- **Component form**: v = [v₁, v₂, ..., vₙ]
- **Zero vector**: All components are zero
- **Unit vectors**: Standard basis vectors (e₁, e₂, ..., eₙ)

### Vector Operations
1. **Vector Addition**
   - Component-wise: (a + b)ᵢ = aᵢ + bᵢ
   - Geometric: Parallelogram rule, tip-to-tail
   - Properties: commutative, associative, identity, inverse

2. **Scalar Multiplication**
   - Scale vector: (cv)ᵢ = c·vᵢ
   - Geometric: Stretches/shrinks, reverses if c < 0
   - Properties: distributive, associative with field multiplication

3. **Linear Combinations**
   - Form: c₁v₁ + c₂v₂ + ... + cₙvₙ
   - Fundamental operation in linear algebra
   - Generates new vectors from existing ones

### AI/ML Applications
- Feature vectors in machine learning
- Word embeddings (Word2Vec, GloVe)
- Data points in n-dimensional space
- Neural network activations

---

## 1.2 Inner Products & Norms

### Dot Product (Inner Product)
- **Definition**: a · b = a₁b₁ + a₂b₂ + ... + aₙbₙ
- **Alternative form**: a · b = aᵀb (matrix notation)
- **Geometric formula**: a · b = ||a|| ||b|| cos(θ)
- **Properties**: 
  - Commutative: a · b = b · a
  - Distributive: a · (b + c) = a · b + a · c
  - Positive definite: a · a ≥ 0, equals 0 only if a = 0

### Special Cases
- **Orthogonality**: a · b = 0 ⟺ a ⊥ b
- **Parallel vectors**: a · b = ±||a|| ||b||
- **Angle between vectors**: θ = arccos((a · b)/(||a|| ||b||))

### Vector Norms
1. **L2 Norm (Euclidean)**
   - ||v||₂ = √(v₁² + v₂² + ... + vₙ²)
   - Geometric length
   - Most common in ML

2. **L1 Norm (Manhattan/Taxicab)**
   - ||v||₁ = |v₁| + |v₂| + ... + |vₙ|
   - Sum of absolute values
   - Used in Lasso regularization

3. **L∞ Norm (Maximum/Chebyshev)**
   - ||v||∞ = max(|v₁|, |v₂|, ..., |vₙ|)
   - Largest component

4. **p-Norm (General)**
   - ||v||ₚ = (|v₁|ᵖ + |v₂|ᵖ + ... + |vₙ|ᵖ)^(1/p)

### Norm Properties
- Non-negativity: ||v|| ≥ 0
- Positive definiteness: ||v|| = 0 ⟺ v = 0
- Homogeneity: ||cv|| = |c| ||v||
- Triangle inequality: ||a + b|| ≤ ||a|| + ||b||

### Normalization
- **Unit vector**: v̂ = v / ||v||
- Direction without magnitude
- Essential for: cosine similarity, attention mechanisms

### Distance Metrics
- **Euclidean distance**: d(a,b) = ||a - b||₂
- **Manhattan distance**: d(a,b) = ||a - b||₁
- **Cosine similarity**: sim(a,b) = (a·b)/(||a|| ||b||)
- **Cosine distance**: 1 - cosine similarity

### AI/ML Applications
- Neural network forward pass (dot products everywhere!)
- Attention mechanism: Q·Kᵀ
- Cosine similarity for embeddings
- L1/L2 regularization
- Distance metrics for clustering (k-means, k-NN)
- Gradient norms for clipping

---

## 1.3 Vector Spaces

### Vector Space Definition
A set V with addition and scalar multiplication satisfying **8 axioms**:

**Closure Axioms:**
1. Closure under addition: u + v ∈ V
2. Closure under scalar multiplication: cv ∈ V

**Addition Axioms:**
3. Commutativity: u + v = v + u
4. Associativity: (u + v) + w = u + (v + w)
5. Additive identity: ∃ 0 such that v + 0 = v
6. Additive inverse: ∃ -v such that v + (-v) = 0

**Scalar Multiplication Axioms:**
7. Distributivity (vectors): c(u + v) = cu + cv
8. Distributivity (scalars): (c + d)v = cv + dv
9. Associativity: (cd)v = c(dv)
10. Multiplicative identity: 1v = v

### Examples of Vector Spaces
- **ℝⁿ**: Standard n-dimensional real space
- **ℂⁿ**: Complex n-dimensional space
- **Pₙ**: Polynomials of degree ≤ n
- **Mₘₓₙ**: m×n matrices
- **C[a,b]**: Continuous functions on [a,b]
- **Infinite-dimensional spaces**: Function spaces, sequence spaces

### Subspaces
- **Definition**: Subset of vector space that is itself a vector space
- **Subspace test** (3 conditions):
  1. Contains zero vector
  2. Closed under addition
  3. Closed under scalar multiplication

### Important Subspaces
- **Null space (kernel)**: N(A) = {x : Ax = 0}
- **Column space (range/image)**: C(A) = {Ax : x ∈ ℝⁿ}
- **Row space**: C(Aᵀ)
- **Left null space**: N(Aᵀ)

### Subspace Operations
- **Sum of subspaces**: U + W = {u + w : u ∈ U, w ∈ W}
- **Direct sum**: U ⊕ W (when U ∩ W = {0})
- **Intersection**: U ∩ W (always a subspace)
- **Orthogonal complement**: U⊥ = {v : v · u = 0 for all u ∈ U}

### AI/ML Applications
- Feature spaces in supervised learning
- Hidden representations in neural networks
- Latent spaces in autoencoders, VAEs
- Null space: Solutions to underdetermined systems

---

## 1.4 Linear Independence, Span, Basis

### Span
- **Definition**: span(v₁, ..., vₖ) = all linear combinations
- Set of all vectors reachable by combining given vectors
- **Geometric interpretation**: 
  - 1 vector: line through origin
  - 2 vectors: plane through origin (if independent)
  - 3 vectors: 3D space (if independent)

### Linear Independence
- **Definition**: Vectors v₁, ..., vₖ are linearly independent if:
  - c₁v₁ + c₂v₂ + ... + cₖvₖ = 0 implies all cᵢ = 0
- **Equivalent**: No vector can be written as combination of others
- **Geometric**: Vectors point in "truly different" directions

### Linear Dependence
- At least one vector is a linear combination of others
- Determinant test (for square matrices): det(A) = 0
- Rank test: rank([v₁ v₂ ... vₖ]) < k

### Testing Linear Independence
1. Set up matrix with vectors as columns
2. Row reduce to echelon form
3. Check for pivot in each column
4. Or check if det ≠ 0 (square case)

### Basis
- **Definition**: Linearly independent set that spans the space
- **Minimal spanning set**: Can't remove any vector
- **Maximal independent set**: Can't add any vector
- Every vector has unique representation in terms of basis

### Types of Bases
- **Standard basis**: e₁, e₂, ..., eₙ (coordinate axes)
- **Orthogonal basis**: Basis vectors perpendicular
- **Orthonormal basis**: Orthogonal + unit length
- **Change of basis**: Transform between coordinate systems

### Dimension
- **Definition**: Number of vectors in any basis
- All bases of a vector space have same size
- **Fundamental theorem**: dim(V) is well-defined
- **Rank-nullity theorem**: dim(domain) = rank + nullity

### Coordinate Systems
- **Coordinates relative to basis**: Unique scalars in linear combination
- **Change of basis matrix**: Converts between coordinate systems
- **Coordinate vector**: [v]_B represents v in basis B

### Important Dimension Formulas
- dim(U + W) = dim(U) + dim(W) - dim(U ∩ W)
- dim(U ⊕ W) = dim(U) + dim(W)
- rank(A) + nullity(A) = n (number of columns)

### AI/ML Applications
- **PCA**: Finds basis of principal components
- **Feature selection**: Remove linearly dependent features
- **Dimensionality reduction**: Project to lower-dimensional basis
- **Autoencoders**: Learn low-dimensional basis for data
- **Latent spaces**: Basis for generative models

---

# PART 2: MATRICES & LINEAR TRANSFORMATIONS

## 2.1 Matrix Basics

### Matrix Definition
- Rectangular array of numbers: A ∈ ℝᵐˣⁿ
- m rows, n columns
- Entry notation: Aᵢⱼ (row i, column j)

### Special Matrices
1. **Square matrix**: m = n
2. **Zero matrix**: All entries zero
3. **Identity matrix**: I, diagonal ones, off-diagonal zeros
4. **Diagonal matrix**: Non-zero only on diagonal
5. **Triangular matrices**: Upper/lower triangular
6. **Symmetric matrix**: A = Aᵀ
7. **Skew-symmetric**: A = -Aᵀ
8. **Orthogonal matrix**: QᵀQ = I
9. **Positive definite**: xᵀAx > 0 for all x ≠ 0
10. **Hermitian**: Complex generalization of symmetric

### Matrix Operations

#### Matrix Addition
- Element-wise: (A + B)ᵢⱼ = Aᵢⱼ + Bᵢⱼ
- Requires same dimensions
- Properties: commutative, associative

#### Scalar Multiplication
- (cA)ᵢⱼ = c·Aᵢⱼ
- Scales all entries

#### Matrix Multiplication
- **(AB)ᵢⱼ = Σₖ Aᵢₖ Bₖⱼ**
- Dot product of row i of A with column j of B
- **NOT commutative**: AB ≠ BA in general
- **Dimension requirement**: A is m×n, B is n×p → AB is m×p
- Properties: associative, distributive

#### Transpose
- **Definition**: (Aᵀ)ᵢⱼ = Aⱼᵢ (flip rows/columns)
- Properties:
  - (Aᵀ)ᵀ = A
  - (A + B)ᵀ = Aᵀ + Bᵀ
  - (AB)ᵀ = BᵀAᵀ (reverse order!)
  - (cA)ᵀ = cAᵀ

#### Trace
- **Definition**: tr(A) = Σᵢ Aᵢᵢ (sum of diagonal)
- Properties:
  - tr(A + B) = tr(A) + tr(B)
  - tr(cA) = c·tr(A)
  - tr(AB) = tr(BA) (cyclic property)
  - tr(ABC) = tr(CAB) = tr(BCA)

### Matrix-Vector Multiplication
- **As linear combination of columns**: Ax = x₁a₁ + x₂a₂ + ... + xₙaₙ
- **As dot products with rows**: (Ax)ᵢ = row i · x
- **Linear transformation**: Maps ℝⁿ → ℝᵐ

### Inverse Matrix
- **Definition**: A⁻¹ such that AA⁻¹ = A⁻¹A = I
- Exists only for square, full-rank matrices
- **Properties**:
  - (A⁻¹)⁻¹ = A
  - (AB)⁻¹ = B⁻¹A⁻¹ (reverse order!)
  - (Aᵀ)⁻¹ = (A⁻¹)ᵀ
  - (cA)⁻¹ = (1/c)A⁻¹

### Determinant
- **2×2**: det([a b; c d]) = ad - bc
- **3×3**: Rule of Sarrus or cofactor expansion
- **General**: Cofactor expansion or permutation formula
- **Properties**:
  - det(AB) = det(A)det(B)
  - det(Aᵀ) = det(A)
  - det(A⁻¹) = 1/det(A)
  - det(cA) = cⁿ det(A) for n×n matrix
  - det(A) = 0 ⟺ A is singular (not invertible)

### Geometric Interpretation
- Determinant = signed volume scaling factor
- det(A) > 0: preserves orientation
- det(A) < 0: reverses orientation
- |det(A)| = volume of parallelepiped formed by columns

### Rank
- **Definition**: Dimension of column space
- **Alternative definitions**:
  - Number of linearly independent rows
  - Number of linearly independent columns
  - Number of pivots in row echelon form
  - Dimension of image
- **Properties**:
  - rank(A) ≤ min(m, n)
  - rank(AB) ≤ min(rank(A), rank(B))
  - rank(A) = rank(Aᵀ)

### Four Fundamental Subspaces
1. **Column space** C(A): span of columns, dim = rank(A)
2. **Row space** C(Aᵀ): span of rows, dim = rank(A)
3. **Null space** N(A): solutions to Ax = 0, dim = n - rank(A)
4. **Left null space** N(Aᵀ): dim = m - rank(A)

### Fundamental Theorem of Linear Algebra
- Row space ⊥ null space (orthogonal complements in ℝⁿ)
- Column space ⊥ left null space (orthogonal complements in ℝᵐ)
- dim(C(A)) + dim(N(A)) = n
- dim(C(Aᵀ)) + dim(N(Aᵀ)) = m

### AI/ML Applications
- **Neural networks**: Weight matrices
- **Convolutions**: Implemented as matrix multiplication
- **Attention**: Q, K, V are matrices
- **Batch processing**: Matrix operations on multiple samples
- **Regularization**: Trace for nuclear norm

---

## 2.2 Linear Transformations

### Definition
- **Function** T: V → W between vector spaces
- **Linearity**:
  1. T(u + v) = T(u) + T(v) (additivity)
  2. T(cv) = cT(v) (homogeneity)
- Equivalent: T(cu + dv) = cT(u) + dT(v)

### Matrix Representation
- Every linear transformation ℝⁿ → ℝᵐ can be represented as matrix multiplication
- T(x) = Ax for some matrix A
- Columns of A = images of standard basis vectors

### Important Transformations
1. **Rotation**: Orthogonal matrix, preserves length and angles
2. **Scaling**: Diagonal matrix, scales along axes
3. **Reflection**: About line or plane
4. **Shear**: Parallel shift
5. **Projection**: Onto subspace
6. **Identity**: T(x) = x (matrix I)
7. **Zero**: T(x) = 0

### Properties of Linear Transformations
- **Kernel (null space)**: ker(T) = {v : T(v) = 0}
- **Image (range)**: Im(T) = {T(v) : v ∈ V}
- **Rank-nullity theorem**: dim(V) = dim(ker(T)) + dim(Im(T))
- Composition: (S ∘ T)(v) = S(T(v)), matrix product ST
- Inverse: T⁻¹ exists iff T is bijective (one-to-one and onto)

### Types of Linear Transformations
1. **Injective (one-to-one)**: ker(T) = {0}
2. **Surjective (onto)**: Im(T) = W
3. **Bijective**: Both injective and surjective (has inverse)
4. **Isomorphism**: Bijective linear transformation
5. **Automorphism**: Isomorphism from space to itself

### Change of Basis
- Same transformation, different coordinate systems
- **Formula**: [T]_B' = P⁻¹[T]_BP
- P = change of basis matrix
- Similar matrices represent same transformation

### AI/ML Applications
- **Layers in neural networks**: Linear transformations + nonlinearity
- **Convolutional layers**: Translation-equivariant transformations
- **Attention layers**: Learned linear transformations (Q, K, V projections)
- **Embeddings**: Linear projection to lower-dimensional space
- **Autoencoders**: Encoder/decoder as transformations

---

## 2.3 Systems of Linear Equations

### General Form
- **Matrix form**: Ax = b
- m equations, n unknowns
- A: coefficient matrix (m×n)
- x: unknown vector (n×1)
- b: constant vector (m×1)

### Types of Systems
1. **Consistent**: Has at least one solution
2. **Inconsistent**: No solution
3. **Homogeneous**: b = 0
4. **Non-homogeneous**: b ≠ 0

### Solution Possibilities
- **Unique solution**: rank(A) = n, det(A) ≠ 0 (square case)
- **Infinite solutions**: rank(A) < n
- **No solution**: rank(A) < rank([A|b])

### Gaussian Elimination
**Process**:
1. Forward elimination: Create upper triangular form
2. Back substitution: Solve from bottom up

**Row Operations** (elementary operations):
1. Swap two rows
2. Multiply row by non-zero scalar
3. Add multiple of one row to another

**Row Echelon Form (REF)**:
- All zero rows at bottom
- Leading entry (pivot) of each row is to right of pivot above
- Entries below pivots are zero

**Reduced Row Echelon Form (RREF)**:
- REF conditions +
- Pivots are 1
- Entries above pivots are also zero

### LU Decomposition
- **Factorization**: A = LU
- L: lower triangular
- U: upper triangular
- Efficient for solving multiple systems with same A
- **PLU decomposition**: PA = LU (with pivoting)

### Solution Methods
1. **Direct methods**: Gaussian elimination, LU decomposition
2. **Iterative methods**: Jacobi, Gauss-Seidel, conjugate gradient
3. **Matrix inverse**: x = A⁻¹b (inefficient, numerically unstable)
4. **Least squares**: For overdetermined systems

### Homogeneous Systems (Ax = 0)
- Always has trivial solution: x = 0
- Nontrivial solutions exist iff rank(A) < n
- Solution space = null space of A
- Forms a vector space (subspace of ℝⁿ)

### Particular vs General Solution
- **General solution**: x = x_p + x_h
- x_p: particular solution (any solution to Ax = b)
- x_h: homogeneous solution (solution to Ax = 0)
- Structure: affine space (subspace shifted by x_p)

### AI/ML Applications
- **Normal equations**: (AᵀA)x = Aᵀb for linear regression
- **Least squares**: Overdetermined systems in regression
- **Solving for weights**: Neural network parameter updates
- **Linear models**: Closed-form solutions

---

# PART 3: EIGENVALUES & EIGENVECTORS

## 3.1 Eigenvalues and Eigenvectors

### Definition
- **Eigenvector**: Non-zero vector v such that Av = λv
- **Eigenvalue**: Scalar λ such that Av = λv for some v ≠ 0
- Eigenvector's direction unchanged by transformation (only scaled)

### Characteristic Equation
- **det(A - λI) = 0**
- Polynomial of degree n
- Roots are eigenvalues
- **Characteristic polynomial**: p(λ) = det(A - λI)

### Finding Eigenvalues and Eigenvectors
**Process**:
1. Solve det(A - λI) = 0 for eigenvalues λ
2. For each λ, solve (A - λI)v = 0 for eigenvectors v
3. Eigenvectors form eigenspace (null space of A - λI)

### Properties
- **Trace**: tr(A) = Σ λᵢ (sum of eigenvalues)
- **Determinant**: det(A) = Π λᵢ (product of eigenvalues)
- A invertible ⟺ all eigenvalues non-zero
- Eigenvalues of Aᵀ = eigenvalues of A
- Eigenvalues of A⁻¹ = 1/λᵢ
- Eigenvalues of A^k = λᵢ^k

### Geometric and Algebraic Multiplicity
- **Geometric multiplicity**: dim(eigenspace) = nullity(A - λI)
- **Algebraic multiplicity**: Multiplicity as root of characteristic polynomial
- Geometric ≤ Algebraic multiplicity
- Equal for all eigenvalues ⟺ matrix diagonalizable

### Eigenspaces
- **Eigenspace for λ**: All eigenvectors with eigenvalue λ plus zero vector
- Forms a subspace
- Direct sum decomposition (if diagonalizable)

### Special Cases
1. **Symmetric matrices**: Real eigenvalues, orthogonal eigenvectors
2. **Orthogonal matrices**: Eigenvalues have |λ| = 1
3. **Positive definite**: All eigenvalues > 0
4. **Triangular matrices**: Eigenvalues on diagonal
5. **Nilpotent matrices**: All eigenvalues = 0
6. **Idempotent (A² = A)**: Eigenvalues ∈ {0, 1}

### AI/ML Applications
- **PCA**: Eigenvectors of covariance matrix = principal components
- **Spectral clustering**: Eigenvectors of graph Laplacian
- **Power iteration**: Finding dominant eigenvector (PageRank)
- **Stability analysis**: Eigenvalues determine convergence
- **Covariance matrices**: Eigenvalues = variance along principal axes

---

## 3.2 Diagonalization

### Definition
- Matrix A is **diagonalizable** if A = PDP⁻¹
- P: matrix of eigenvectors (columns)
- D: diagonal matrix of eigenvalues
- Transformation to basis of eigenvectors

### Conditions for Diagonalizability
1. A has n linearly independent eigenvectors
2. Geometric multiplicity = algebraic multiplicity for all eigenvalues
3. All eigenvalues distinct (sufficient but not necessary)

### Diagonalization Process
**Steps**:
1. Find eigenvalues λ₁, ..., λₙ
2. Find linearly independent eigenvectors v₁, ..., vₙ
3. Form P = [v₁ v₂ ... vₙ]
4. Form D = diag(λ₁, λ₂, ..., λₙ)
5. Verify: A = PDP⁻¹

### Powers of Matrices
- **If A = PDP⁻¹, then A^k = PD^kP⁻¹**
- D^k = diag(λ₁^k, ..., λₙ^k)
- Efficient computation of matrix powers
- Applications: Markov chains, recurrence relations

### Matrix Functions
- **Exponential**: e^A = Pe^DP⁻¹ where e^D = diag(e^λ₁, ..., e^λₙ)
- **Logarithm**: log(A) = P log(D) P⁻¹
- **Square root**: A^(1/2) = P D^(1/2) P⁻¹
- Any function: f(A) = Pf(D)P⁻¹

### Spectral Theorem (for Symmetric Matrices)
- **Every symmetric matrix is orthogonally diagonalizable**
- A = QΛQᵀ where Q is orthogonal (QᵀQ = I)
- Eigenvectors are orthogonal
- All eigenvalues are real

### AI/ML Applications
- **Fast computation**: A^k for Markov chains, graph algorithms
- **Covariance matrices**: Always symmetric → spectral theorem applies
- **Whitening**: Decorrelate features using eigendecomposition
- **Matrix square root**: Used in second-order optimization

---

## 3.3 Singular Value Decomposition (SVD)

### Definition
- **For any matrix A (m×n)**: A = UΣVᵀ
- U: m×m orthogonal matrix (left singular vectors)
- Σ: m×n diagonal matrix (singular values σ₁ ≥ σ₂ ≥ ... ≥ σᵣ ≥ 0)
- V: n×n orthogonal matrix (right singular vectors)
- **Always exists** (unlike eigendecomposition)

### Relationship to Eigendecomposition
- **AᵀA = VΣᵀΣVᵀ**: V contains eigenvectors of AᵀA
- **AAᵀ = UΣΣᵀUᵀ**: U contains eigenvectors of AAᵀ
- **Singular values**: σᵢ = √λᵢ where λᵢ are eigenvalues of AᵀA (or AAᵀ)

### Computing SVD
**Steps**:
1. Compute AᵀA
2. Find eigenvalues λᵢ and eigenvectors vᵢ of AᵀA
3. Singular values: σᵢ = √λᵢ
4. V = [v₁ v₂ ... vₙ]
5. U = AVΣ⁻¹ (for σᵢ > 0)

### Properties
- Rank of A = number of non-zero singular values
- **Frobenius norm**: ||A||_F = √(Σ σᵢ²)
- **Spectral norm** (L2 norm): ||A||₂ = σ_max
- **Condition number**: κ(A) = σ_max / σ_min

### Four Fundamental Subspaces (via SVD)
- **Column space**: span(u₁, ..., uᵣ) where r = rank
- **Row space**: span(v₁, ..., vᵣ)
- **Null space**: span(vᵣ₊₁, ..., vₙ)
- **Left null space**: span(uᵣ₊₁, ..., uₘ)

### Reduced (Economy) SVD
- Only keep r singular values/vectors (where r = rank)
- A = UᵣΣᵣVᵣᵀ
- Uᵣ: m×r, Σᵣ: r×r, Vᵣ: n×r
- More efficient storage and computation

### Low-Rank Approximation
- **Best rank-k approximation**: Keep k largest singular values
- A_k = Σᵢ₌₁ᵏ σᵢuᵢvᵢᵀ
- **Eckart-Young theorem**: A_k minimizes ||A - B||_F over all rank-k matrices B
- Optimal for both Frobenius and spectral norms

### AI/ML Applications (CRITICAL)
- **PCA**: Via SVD of data matrix
- **Dimensionality reduction**: Low-rank approximation
- **Matrix completion**: Recommender systems (Netflix prize)
- **Image compression**: Store low-rank approximation
- **Latent Semantic Analysis**: Text mining
- **Pseudoinverse**: A⁺ = VΣ⁺Uᵀ for solving least squares
- **Denoising**: Remove small singular values
- **Feature extraction**: Right singular vectors as features

---

## 3.4 Matrix Decompositions

### QR Decomposition
- **A = QR**: Q orthogonal, R upper triangular
- **Gram-Schmidt process**: Generates QR
- **Uses**:
  - Solve least squares: Rx = Qᵀb
  - Eigenvalue algorithms (QR iteration)
  - Stable basis orthogonalization

### Cholesky Decomposition
- **For positive definite A**: A = LLᵀ
- L: lower triangular
- **Unique** for positive definite matrices
- **2× faster than LU** for symmetric positive definite
- **Uses**:
  - Solving systems with covariance matrices
  - Sampling from multivariate Gaussian
  - Numerical stability

### LU Decomposition
- **A = LU**: L lower triangular, U upper triangular
- **With pivoting**: PA = LU
- **Uses**:
  - Solve Ax = b efficiently
  - Compute determinant: det(A) = det(L)det(U)
  - Matrix inversion

### Schur Decomposition
- **A = QTQ***: Q unitary, T upper triangular
- **Every square matrix** has Schur decomposition
- Eigenvalues on diagonal of T
- **Uses**:
  - Computing matrix functions
  - Stability analysis
  - Normal matrices: T is diagonal (spectral theorem)

### Polar Decomposition
- **A = UP**: U unitary, P positive semi-definite
- Matrix version of complex number decomposition: z = re^(iθ)
- Unique for invertible A
- **Uses**:
  - Graphics and robotics
  - Closest orthogonal matrix

### Jordan Normal Form
- **A = PJP⁻¹**: J is Jordan canonical form
- Block diagonal with Jordan blocks
- Most general form (for non-diagonalizable matrices)
- **Uses**:
  - Theoretical analysis
  - Systems of differential equations

### AI/ML Applications
- **QR**: Training neural networks, least squares
- **Cholesky**: Gaussian processes, covariance sampling
- **LU**: Solving linear systems in optimization
- **Schur**: Eigenvalue computations
- **SVD**: Most important for ML (see above)

---

# PART 4: ORTHOGONALITY & PROJECTIONS

## 4.1 Orthogonality

### Orthogonal Vectors
- **Definition**: v · w = 0
- Perpendicular in geometric sense
- **Pythagorean theorem**: ||v + w||² = ||v||² + ||w||²

### Orthogonal Sets
- Set of vectors mutually orthogonal
- Automatically linearly independent (if non-zero)
- Easy to compute coordinates: cᵢ = (v · uᵢ) / ||uᵢ||²

### Orthonormal Sets
- Orthogonal + unit length
- **Inner products**: uᵢ · uⱼ = δᵢⱼ (Kronecker delta)
- **Ideal basis**: Simplifies all computations

### Orthonormal Basis
- Basis that is orthonormal
- **Coordinates**: cᵢ = v · uᵢ (dot product directly)
- **Reconstruction**: v = Σ (v · uᵢ)uᵢ
- **Parseval's identity**: ||v||² = Σ |v · uᵢ|²

### Gram-Schmidt Process
**Algorithm**: Convert basis to orthonormal basis
1. Start with v₁, normalize: u₁ = v₁/||v₁||
2. For each vₖ:
   - Remove components along u₁, ..., uₖ₋₁
   - vₖ' = vₖ - Σ (vₖ · uᵢ)uᵢ
   - Normalize: uₖ = vₖ'/||vₖ'||

**Modified Gram-Schmidt**: More numerically stable
- Subtract projections sequentially instead of all at once

**QR Connection**: Gram-Schmidt implements QR decomposition

### Orthogonal Matrices
- **Definition**: QᵀQ = QQᵀ = I
- Columns form orthonormal basis
- Rows form orthonormal basis
- **Properties**:
  - Preserves length: ||Qx|| = ||x||
  - Preserves inner products: (Qx)·(Qy) = x·y
  - Preserves angles
  - det(Q) = ±1
  - Q⁻¹ = Qᵀ (inverse = transpose!)
  - Eigenvalues: |λ| = 1

### Examples of Orthogonal Matrices
1. **Rotation matrices**: Rotate without scaling
2. **Reflection matrices**: Reflect across hyperplane
3. **Permutation matrices**: Reorder basis vectors
4. **Householder reflections**: Used in QR algorithm

### Orthogonal Complement
- **U⊥**: All vectors orthogonal to every vector in U
- **Properties**:
  - dim(U) + dim(U⊥) = n
  - (U⊥)⊥ = U
  - U ∩ U⊥ = {0}
  - ℝⁿ = U ⊕ U⊥ (direct sum)

### Four Fundamental Subspaces (Orthogonality)
- **N(A) ⊥ C(Aᵀ)** (null space ⊥ row space)
- **N(Aᵀ) ⊥ C(A)** (left null space ⊥ column space)
- ℝⁿ = N(A) ⊕ C(Aᵀ)
- ℝᵐ = N(Aᵀ) ⊕ C(A)

### AI/ML Applications
- **Whitening**: Transform data to orthogonal features
- **Weight initialization**: Orthogonal init for RNNs
- **Attention**: Scaled dot-product with orthogonal queries
- **Batch normalization**: Related to orthogonalization
- **Gram-Schmidt**: Used in QR-based training

---

## 4.2 Projections

### Orthogonal Projection onto Vector
- **Project v onto u**: proj_u(v) = ((v·u)/(u·u))u
- Component of v in direction of u
- **Perpendicular component**: v - proj_u(v)
- Minimizes distance from v to line through u

### Projection onto Subspace
- **Project b onto subspace W**
- Find p ∈ W closest to b
- **Orthogonality condition**: b - p ⊥ W
- **If W = span(a₁, ..., aₖ)**: p = Ax̂ where x̂ minimizes ||b - Ax||

### Projection Matrix
- **P = A(AᵀA)⁻¹Aᵀ**
- Projects onto column space of A
- **Properties**:
  - P² = P (idempotent)
  - Pᵀ = P (symmetric)
  - Eigenvalues ∈ {0, 1}
  - Pb = projection of b onto C(A)

### Projection with Orthonormal Basis
- **If columns of Q orthonormal**: P = QQᵀ
- Simpler formula (no inverse needed)
- p = Q(Qᵀb) = Σ (b·qᵢ)qᵢ

### Perpendicular Projection
- **I - P**: Projects onto orthogonal complement
- Projects onto N(Aᵀ) (left null space)
- **Decomposition**: b = Pb + (I-P)b

### Least Squares Problem
- **Overdetermined system**: Ax = b (more equations than unknowns)
- Usually no exact solution
- **Least squares solution**: Minimize ||Ax - b||²
- **Normal equations**: AᵀAx̂ = Aᵀb
- **Solution**: x̂ = (AᵀA)⁻¹Aᵀb
- **Geometric interpretation**: Project b onto C(A)

### Pseudoinverse (Moore-Penrose)
- **A⁺ = (AᵀA)⁻¹Aᵀ** (for full column rank)
- **Via SVD**: A⁺ = VΣ⁺Uᵀ where Σ⁺ has 1/σᵢ on diagonal
- Generalizes inverse to non-square matrices
- **Least squares**: x̂ = A⁺b

### Weighted Least Squares
- **Minimize**: ||W(Ax - b)||²
- W: weight matrix
- **Solution**: x̂ = (AᵀWᵀWA)⁻¹AᵀWᵀWb

### Regularized Least Squares (Ridge Regression)
- **Minimize**: ||Ax - b||² + λ||x||²
- **Solution**: x̂ = (AᵀA + λI)⁻¹Aᵀb
- Adds penalty for large coefficients
- **Prevents overfitting**

### AI/ML Applications (EXTREMELY IMPORTANT)
- **Linear regression**: Least squares solution
- **Ridge regression**: L2 regularization
- **PCA**: Project data onto principal components
- **Nearest neighbor**: Project query onto data space
- **Attention mechanism**: Query projection onto key-value space
- **Optimization**: Projected gradient descent
- **Residuals**: Understanding model errors

---

# PART 5: ADVANCED TOPICS

## 5.1 Positive Definite Matrices

### Definition
- **Symmetric matrix A is positive definite if**:
  - xᵀAx > 0 for all x ≠ 0
- **Positive semi-definite**: xᵀAx ≥ 0

### Equivalent Conditions (Positive Definite)
1. All eigenvalues > 0
2. All pivots > 0
3. All leading principal minors > 0
4. A = BᵀB for some invertible B
5. Cholesky decomposition exists: A = LLᵀ

### Properties
- Sum of positive definite matrices is positive definite
- Inverse of positive definite is positive definite
- Principal submatrices are positive definite
- All diagonal entries > 0

### Tests for Positive Definiteness
1. **Eigenvalue test**: Compute eigenvalues, check all > 0
2. **Pivot test**: Gaussian elimination, check pivots > 0
3. **Determinant test**: All leading principal minors > 0
4. **Cholesky test**: Attempt Cholesky decomposition

### Covariance Matrices
- **Always positive semi-definite**
- Cov(X) = E[(X - μ)(X - μ)ᵀ]
- For sample: C = (1/n)XᵀX (if X is centered)
- Positive definite if data spans full space

### AI/ML Applications
- **Covariance matrices**: Gaussian distributions, PCA
- **Hessian matrices**: Second-order optimization
- **Kernel matrices**: Kernel methods, SVMs
- **Gram matrices**: Neural tangent kernels
- **Guarantees convergence**: Positive definite Hessian → convex function

---

## 5.2 Matrix Norms

### Vector Norms (Review)
- p-norm: ||x||_p = (Σ|xᵢ|ᵖ)^(1/p)
- L1, L2, L∞ norms

### Induced Matrix Norms
- **Definition**: ||A|| = max_{||x||=1} ||Ax||
- Largest factor by which A stretches any vector
- **L2 norm (spectral)**: ||A||₂ = σ_max (largest singular value)
- **L1 norm**: Max column sum
- **L∞ norm**: Max row sum

### Frobenius Norm
- **||A||_F = √(Σᵢⱼ Aᵢⱼ²) = √(Σᵢ σᵢ²)**
- Like L2 norm for vectors, applied to matrices
- **Not induced norm**
- Easy to compute

### Nuclear Norm
- **||A||_* = Σᵢ σᵢ** (sum of singular values)
- Convex surrogate for rank
- Used in matrix completion

### Properties
- Submultiplicativity: ||AB|| ≤ ||A|| ||B||
- ||Ax|| ≤ ||A|| ||x||
- ||cA|| = |c| ||A||

### Condition Number
- **κ(A) = ||A|| ||A⁻¹||**
- For L2 norm: κ(A) = σ_max/σ_min
- Measures sensitivity to perturbations
- **Well-conditioned**: κ(A) ≈ 1
- **Ill-conditioned**: κ(A) >> 1

### AI/ML Applications
- **Regularization**: Nuclear norm for low-rank
- **Frobenius norm**: Weight decay in neural networks
- **Spectral norm**: Lipschitz constraints, stability
- **Condition number**: Numerical stability of algorithms
- **Gradient clipping**: Norm-based clipping

---

## 5.3 Matrix Calculus

### Derivatives with Respect to Vectors

**Scalar to Vector**:
- ∂f/∂x where f: ℝⁿ → ℝ, result is gradient vector
- **Gradient**: ∇f = [∂f/∂x₁, ..., ∂f/∂xₙ]ᵀ

**Vector to Vector**:
- ∂f/∂x where f: ℝⁿ → ℝᵐ, result is Jacobian matrix
- **Jacobian**: J = [∂fᵢ/∂xⱼ], m×n matrix

**Scalar to Matrix**:
- ∂f/∂X where f: ℝᵐˣⁿ → ℝ
- Result has same shape as X

### Important Gradient Formulas
1. ∇(aᵀx) = a
2. ∇(xᵀAx) = (A + Aᵀ)x = 2Ax (if A symmetric)
3. ∇(||x||²) = 2x
4. ∇(Ax) = Aᵀ (transpose!)
5. ∇_X(tr(AX)) = Aᵀ
6. ∇_X(tr(XᵀAX)) = (A + Aᵀ)X
7. ∇_X(tr(XAXA)) = (XA + XAᵀ)A + AᵀXᵀA + AXᵀAᵀ

### Chain Rule
- **Composition**: If y = f(x) and z = g(y), then
- ∂z/∂x = (∂z/∂y)(∂y/∂x)
- **Backpropagation uses chain rule extensively**

### Hessian Matrix
- **Second derivatives**: H = [∂²f/∂xᵢ∂xⱼ]
- Symmetric for smooth functions
- **Positive definite Hessian**: f is strictly convex
- **Newton's method**: Uses Hessian for optimization

### Kronecker Product
- **A ⊗ B**: Block matrix with A_ij * B
- Used in vectorization identities
- vec(AXB) = (Bᵀ ⊗ A)vec(X)

### AI/ML Applications (CRITICAL)
- **Backpropagation**: Chain rule for gradients
- **Gradient descent**: Uses ∇f for updates
- **Newton's method**: Uses Hessian
- **Automatic differentiation**: Computational graphs
- **Loss functions**: Computing gradients w.r.t. parameters

---

## 5.4 Tensors and Multilinear Algebra

### Tensors
- **Generalization of matrices** to higher dimensions
- Order-0: scalar
- Order-1: vector
- Order-2: matrix
- Order-3+: higher-order tensors
- **Notation**: T ∈ ℝⁿ¹ˣⁿ²ˣ...ˣⁿᵈ

### Tensor Operations
1. **Mode-n product**: Multiply tensor by matrix along mode n
2. **Outer product**: v ⊗ w ⊗ u creates order-3 tensor
3. **Contraction**: Generalization of matrix multiplication
4. **Reshaping**: Matricization, vectorization

### Tensor Decompositions
1. **CP decomposition** (CANDECOMP/PARAFAC):
   - Sum of rank-1 tensors
   - T = Σᵢ aᵢ ⊗ bᵢ ⊗ cᵢ

2. **Tucker decomposition**:
   - Core tensor with factor matrices
   - Higher-order SVD

3. **Tensor Train (TT) decomposition**:
   - Chain of 3D tensors
   - Efficient representation

### AI/ML Applications
- **Neural networks**: Activations are tensors (batch × height × width × channels)
- **Convolutional layers**: 4D weight tensors
- **Tensor decomposition**: Model compression
- **Attention tensors**: (batch × heads × seq_len × seq_len)
- **Tucker decomposition**: Compressing fully-connected layers

---

## 5.5 Sparse Matrices

### Definition
- Most entries are zero
- **Sparsity**: Fraction of zero entries
- Store only non-zero values + indices

### Storage Formats
1. **COO (Coordinate)**: (row, col, value) triplets
2. **CSR (Compressed Sparse Row)**: Row pointers + column indices + values
3. **CSC (Compressed Sparse Column)**: Column pointers + row indices + values
4. **LIL (List of Lists)**: Each row is a list

### Sparse Matrix Operations
- Matrix-vector multiplication: O(nnz) instead of O(n²)
- Matrix addition: Union of non-zero patterns
- Matrix multiplication: Potentially less sparse

### Iterative Methods for Sparse Systems
1. **Conjugate Gradient**: For symmetric positive definite
2. **GMRES**: For general systems
3. **BiCGSTAB**: For non-symmetric
4. **Jacobi/Gauss-Seidel**: Simple iterative methods

### Graph Representation
- **Adjacency matrix**: Usually sparse
- **Laplacian matrix**: Degree matrix - adjacency
- **Incidence matrix**: Edges vs vertices

### AI/ML Applications
- **Graph neural networks**: Adjacency matrices
- **Embeddings**: Word-document matrices (TF-IDF)
- **Attention masks**: Sparse attention patterns
- **Feature matrices**: Many zeros in high-dimensional data
- **Efficient computation**: Sparse operations in libraries

---

## 5.6 Randomized Linear Algebra

### Motivation
- **Large-scale problems**: n × n matrices where n is huge
- Exact algorithms: O(n³) too slow
- Randomized algorithms: O(n² polylog(n)) or better

### Randomized SVD
**Algorithm**:
1. Sample random matrix Ω (n×k where k << n)
2. Compute Y = AΩ (approximate range)
3. Compute QR decomposition: Y = QR
4. Compute B = QᵀA (small matrix)
5. Compute SVD of B: B = ŨΣVᵀ
6. Return U = QŨ, Σ, V

**Advantages**:
- Much faster for low-rank approximation
- Single pass through data possible
- Good for streaming data

### Random Projections
- **Johnson-Lindenstrauss lemma**: Can project to lower dimensions while preserving distances
- Random matrix R ∈ ℝᵏˣⁿ where k << n
- y = Rx preserves ||x|| approximately

### Sketching
- Compress matrix while preserving properties
- Row/column sampling
- Random linear combinations

### AI/ML Applications
- **Dimensionality reduction**: Fast random projections
- **Large-scale PCA**: Randomized SVD
- **Streaming algorithms**: Process data once
- **Hash tables**: Locality-sensitive hashing
- **Neural networks**: Random feature methods

---

## 5.7 Numerical Considerations

### Floating-Point Arithmetic
- **Machine epsilon**: Smallest ε such that 1 + ε ≠ 1
- Double precision: ε ≈ 2.2 × 10⁻¹⁶
- **Roundoff errors**: Accumulate in long computations

### Numerical Stability
- **Stable algorithm**: Errors don't grow exponentially
- **Backward stable**: Computed result is exact answer to slightly perturbed problem
- Example: Gaussian elimination with pivoting is stable

### Common Pitfalls
1. **Loss of significance**: Subtracting nearly equal numbers
2. **Overflow/underflow**: Numbers too large/small
3. **Ill-conditioning**: Small input changes → large output changes
4. **Divide by zero**: Singular or near-singular matrices

### Best Practices
1. **Avoid explicit inverse**: Solve Ax = b instead of x = A⁻¹b
2. **Use QR over normal equations**: More stable for least squares
3. **Pivoting**: Partial or full pivoting in elimination
4. **Scaling**: Equilibrate matrices before solving
5. **Regularization**: Add small λI to avoid singularity

### Condition Number Impact
- **Well-conditioned (κ ≈ 1)**: Loss of ~log₁₀(κ) digits
- **Ill-conditioned (κ = 10¹⁰)**: Loss of ~10 digits
- Check condition number before solving

### AI/ML Applications
- **Training stability**: Batch normalization, gradient clipping
- **Weight initialization**: Avoid exploding/vanishing gradients
- **Mixed precision training**: Use lower precision carefully
- **Regularization**: Improves conditioning
- **Numerical differentiation**: Finite differences vs autodiff

---

# PART 6: APPLICATIONS TO AI/ML

## 6.1 Principal Component Analysis (PCA)

### Mathematical Foundation
**Goal**: Find directions of maximum variance

**Algorithm**:
1. Center data: X̃ = X - mean
2. Compute covariance: C = (1/n)X̃ᵀX̃
3. Find eigenvalues/eigenvectors of C
4. Sort by eigenvalue (descending)
5. Principal components = top k eigenvectors
6. Project: Z = X̃V_k

**Via SVD** (preferred):
1. Center data: X̃
2. Compute SVD: X̃ = UΣVᵀ
3. Principal components = columns of V
4. Projected data = UΣ = X̃V
5. Variance explained = σᵢ²

### Why SVD is Better
- More numerically stable
- Directly gives projections
- Handles non-square data naturally
- Singular values = √(variance)

### Choosing Number of Components
- **Scree plot**: Plot eigenvalues, look for "elbow"
- **Variance explained**: Keep k components explaining ≥ 90% variance
- **Cross-validation**: Test downstream task performance

### Applications
- Dimensionality reduction
- Data visualization (project to 2D/3D)
- Noise reduction
- Feature extraction
- Data compression

---

## 6.2 Linear Regression

### Model
- **y = Xβ + ε**
- X: n×p design matrix (features)
- β: p×1 coefficient vector
- ε: n×1 error vector

### Ordinary Least Squares (OLS)
- **Minimize**: ||Xβ - y||²
- **Normal equations**: XᵀXβ̂ = Xᵀy
- **Solution**: β̂ = (XᵀX)⁻¹Xᵀy
- **Geometric**: Project y onto column space of X

### Via QR Decomposition
- X = QR where Q orthogonal, R upper triangular
- β̂ = R⁻¹Qᵀy
- **More stable** than normal equations

### Via SVD
- X = UΣVᵀ
- β̂ = VΣ⁻¹Uᵀy = X⁺y
- Most stable method
- Handles multicollinearity

### Ridge Regression (L2)
- **Minimize**: ||Xβ - y||² + λ||β||²
- **Solution**: β̂ = (XᵀX + λI)⁻¹Xᵀy
- Adds regularization
- Improves conditioning

### Lasso Regression (L1)
- **Minimize**: ||Xβ - y||² + λ||β||₁
- Produces sparse solutions
- Feature selection
- No closed form (use optimization)

---

## 6.3 Neural Networks (Linear Algebra View)

### Forward Pass
- **Layer computation**: h = σ(Wx + b)
- W: weight matrix
- x: input vector
- b: bias vector
- σ: activation function

### Matrix Formulation (Batch)
- **X**: n×d (batch size × input dim)
- **W**: d×m (input × output dim)
- **H = σ(XW + b)**: n×m (batch × output)
- All samples processed in parallel

### Backpropagation
- **Chain rule**: ∂L/∂W = (∂L/∂H)(∂H/∂W)
- Gradient flows backward through layers
- **∂L/∂W = XᵀδH** where δH = ∂L/∂H ⊙ σ'(Z)
- Matrix-matrix multiplication

### Weight Update
- **Gradient descent**: W ← W - η∂L/∂W
- η: learning rate
- Moves in direction of steepest descent

### Convolutional Layers
- Can be expressed as matrix multiplication
- **Toeplitz matrix**: Implements convolution
- In practice: Use efficient conv operations

---

## 6.4 Attention Mechanism

### Scaled Dot-Product Attention
- **Query Q**, **Key K**, **Value V** matrices
- **Attention scores**: A = softmax(QKᵀ/√d_k)
- **Output**: Z = AV
- **Interpretation**: Weighted combination of values

### Multi-Head Attention
- **Multiple parallel attentions**:
  - Q_i = XW^Q_i, K_i = XW^K_i, V_i = XW^V_i
  - head_i = Attention(Q_i, K_i, V_i)
- **Concatenate**: MultiHead = Concat(head_1, ..., head_h)W^O
- Different heads learn different relationships

### Why Scaled by √d_k
- Prevents dot products from getting too large
- Keeps softmax gradients reasonable
- **Variance control**: If entries ~ N(0,1), dot product ~ N(0, d_k)
- Scaling by 1/√d_k makes variance ~ 1

### Linear Algebra Operations
- All operations are matrix multiplications
- Q, K, V: learned linear transformations
- Attention: softmax of matrix product
- Highly parallelizable

---

## 6.5 Embeddings and Representations

### Word Embeddings
- **Map words to vectors**: word → v ∈ ℝᵈ
- Captures semantic relationships
- Similar words → similar vectors (cosine similarity)

### Embedding Matrix
- **E ∈ ℝᵛˣᵈ**: vocabulary × embedding dimension
- Each row = embedding for one word
- Look up: v = E[word_id]

### Linear Relationships
- **King - Man + Woman ≈ Queen**
- Linear algebra in semantic space
- **Analogy**: a - b ≈ c - d

### Dimensionality Reduction
- Embeddings compress vocabulary space
- PCA/SVD on co-occurrence matrices
- Matrix factorization (Word2Vec)

---

## 6.6 Gaussian Processes

### Definition
- **Distribution over functions**
- Specified by mean function and covariance function
- Any finite set of function values is Gaussian

### Kernel Matrix
- **K**: n×n matrix where K_ij = k(x_i, x_j)
- k: kernel function (e.g., RBF)
- Must be positive semi-definite
- Encodes similarity between data points

### Prediction
- **Posterior mean**: Uses matrix inverse (or Cholesky)
- **Posterior covariance**: Involves kernel matrix operations
- **Requires**: Solving linear systems with kernel matrix

### Computational Challenges
- **O(n³)** for matrix inversion
- **O(n²)** storage for kernel matrix
- Approximations: Sparse GPs, inducing points

---

## 6.7 Recommender Systems

### Matrix Completion
- **User-item matrix**: Mostly missing entries
- **Goal**: Predict missing entries
- **Assumption**: Low-rank structure

### Matrix Factorization
- **R ≈ UV ᵀ**
- U: user factors (users × k)
- V: item factors (items × k)
- k << min(users, items)

### Optimization
- **Minimize**: ||R - UVᵀ||² on observed entries
- Add regularization: + λ(||U||² + ||V||²)
- Alternating least squares or SGD

### SVD-based Methods
- Fill missing entries (e.g., with mean)
- Compute truncated SVD
- Iteratively refine

---

# PART 7: COMPUTATIONAL TECHNIQUES

## 7.1 Iterative Methods

### For Linear Systems Ax = b

**Jacobi Method**:
- Split A = D + L + U (diagonal + lower + upper)
- x^(k+1) = D⁻¹(b - (L+U)x^(k))
- Simple but slow convergence

**Gauss-Seidel**:
- Use updated values immediately
- x^(k+1) = (D+L)⁻¹(b - Ux^(k))
- Faster than Jacobi

**Successive Over-Relaxation (SOR)**:
- Accelerated Gauss-Seidel
- Introduces relaxation parameter ω

**Conjugate Gradient**:
- For symmetric positive definite A
- Krylov subspace method
- Convergence in ≤ n iterations (theory)
- Much faster in practice

**GMRES** (Generalized Minimal Residual):
- For general (non-symmetric) systems
- Minimizes residual in Krylov subspace

### For Eigenvalue Problems

**Power Iteration**:
- Finds dominant eigenvalue/eigenvector
- Iterate: v^(k+1) = Av^(k) / ||Av^(k)||
- Converges to eigenvector with largest |λ|

**Inverse Power Iteration**:
- Finds smallest eigenvalue
- Iterate with A⁻¹

**Rayleigh Quotient Iteration**:
- Accelerated power iteration
- Cubic convergence

**QR Algorithm**:
- For all eigenvalues
- Repeatedly: A = QR, then A ← RQ
- Converges to Schur form

**Lanczos Algorithm**:
- For symmetric matrices
- Builds tridiagonal matrix with same eigenvalues
- Basis for many eigenvalue solvers

---

## 7.2 Parallel and Distributed Linear Algebra

### Parallelizable Operations
- Matrix-matrix multiplication: Block algorithms
- Matrix-vector multiplication: Each component independent
- Element-wise operations: Embarrassingly parallel

### Communication Patterns
- **Broadcast**: Send data to all processors
- **Reduce**: Combine data from all processors
- **All-reduce**: Combine and broadcast result

### Distributed Matrices
- **Block distribution**: Divide matrix into blocks
- **Cyclic distribution**: Assign entries in round-robin
- **Block-cyclic**: Combination for load balancing

### GPU Acceleration
- Massive parallelism (thousands of threads)
- Best for: matrix multiplication, convolutions
- Libraries: cuBLAS, cuDNN, cuSPARSE

---

# SUMMARY: KEY CONCEPTS FOR AI/ML

## Must-Know (Absolute Essentials)
1. **Vectors**: Addition, scalar multiplication, dot product, norms
2. **Matrices**: Multiplication, transpose, inverse, rank
3. **Linear systems**: Solving Ax = b, least squares
4. **Eigenvalues/Eigenvectors**: Computing, geometric meaning
5. **SVD**: Decomposition, low-rank approximation, pseudoinverse
6. **Projections**: Orthogonal projections, least squares
7. **Orthogonality**: Orthogonal/orthonormal sets, Gram-Schmidt
8. **Matrix calculus**: Gradients, Jacobians, chain rule

## Very Important (Deep Learning Essentials)
1. **Matrix decompositions**: QR, Cholesky, LU
2. **Positive definite matrices**: Covariance matrices
3. **Norms**: Vector and matrix norms, Frobenius, spectral
4. **Condition number**: Numerical stability
5. **Backpropagation**: Chain rule in matrix form
6. **Attention mechanism**: Scaled dot-product attention
7. **PCA**: Via eigendecomposition and SVD

## Important (Advanced Topics)
1. **Tensor operations**: For deep learning
2. **Sparse matrices**: Graph neural networks
3. **Randomized algorithms**: Large-scale problems
4. **Iterative methods**: Conjugate gradient
5. **Numerical stability**: Avoiding pitfalls

---

# CONCEPT DEPENDENCY GRAPH

```
Level 1 (Foundations):
├── Vectors (basic operations)
├── Dot product & norms
└── Matrices (basic operations)
    ↓
Level 2 (Core Concepts):
├── Linear independence
├── Span & basis
├── Linear transformations
├── Matrix multiplication
└── Transpose & inverse
    ↓
Level 3 (Systems & Spaces):
├── Vector spaces & subspaces
├── Linear systems (Gaussian elimination)
├── Four fundamental subspaces
└── Rank-nullity theorem
    ↓
Level 4 (Decompositions):
├── Eigenvalues & eigenvectors
├── Diagonalization
├── Orthogonality & Gram-Schmidt
├── Projections & least squares
└── QR decomposition
    ↓
Level 5 (Advanced Decompositions):
├── SVD (Singular Value Decomposition) ⭐
├── Cholesky decomposition
├── LU decomposition
└── Schur decomposition
    ↓
Level 6 (Special Topics):
├── Positive definite matrices
├── Matrix norms & condition number
├── Matrix calculus
└── Numerical considerations
    ↓
Level 7 (Advanced Applications):
├── Tensors & multilinear algebra
├── Sparse matrices
├── Randomized linear algebra
└── Parallel algorithms
    ↓
Level 8 (AI/ML Applications):
├── PCA (via SVD)
├── Linear regression
├── Neural network forward/backward pass
├── Attention mechanism
├── Gaussian processes
└── Matrix factorization
```

---

# LEARNING ROADMAP BY PRIORITY

## 🔴 CRITICAL PATH (Week 1-2)
**You cannot proceed without these:**

### Week 1 Part 1 (Days 1-3):
1. ✅ Vector operations (addition, scalar multiplication)
2. ✅ Linear combinations
3. 👉 **Dot product** ← YOU ARE HERE
4. Vector norms (L1, L2, L∞)
5. Span
6. Linear independence
7. Basis and dimension

### Week 1 Part 2 (Days 4-6):
8. Matrix operations (multiplication, transpose)
9. Matrix-vector multiplication
10. Inverse and determinant
11. Gaussian elimination
12. Solving linear systems
13. Rank and four fundamental subspaces

### Week 2 (Days 7-12):
14. Eigenvalues and eigenvectors ⭐
15. Characteristic equation
16. Diagonalization
17. Orthogonality and orthonormal bases
18. Gram-Schmidt process
19. Orthogonal projections
20. Least squares
21. QR decomposition
22. **SVD (Singular Value Decomposition)** ⭐⭐⭐
23. **PCA implementation**

---

## 🟡 IMPORTANT (Week 3-4)
**Essential for deep learning:**

### Week 3:
1. Positive definite matrices
2. Cholesky decomposition
3. Matrix norms (Frobenius, spectral, nuclear)
4. Condition number
5. Numerical stability considerations
6. Matrix calculus (gradients, Jacobians)
7. Chain rule for matrices

### Week 4:
8. Hessian matrices
9. Second-order optimization
10. Covariance matrices deep dive
11. Whitening transformations
12. Change of basis
13. Coordinate systems

---

## 🟢 ADVANCED (Week 5-6)
**For research and specialized applications:**

1. Tensor operations and notation
2. Tensor decompositions (CP, Tucker)
3. Sparse matrices and operations
4. Iterative methods (CG, GMRES)
5. Randomized linear algebra
6. Sketching and random projections
7. Parallel matrix computations

---

# IMPLEMENTATION CHECKLIST

## Phase 1: Basic Operations (Week 1, Days 1-3)
```python
# Vector operations
□ vector_add(v1, v2)
□ vector_scalar_multiply(scalar, vector)
□ dot_product(v1, v2)
□ vector_norm(v, p=2)  # L1, L2, L∞
□ normalize(v)
□ angle_between_vectors(v1, v2)
□ projection_onto_vector(v, u)

# Linear combinations
□ linear_combination(coefficients, vectors)
□ is_in_span(target, vectors)

# Testing independence
□ is_linearly_independent(vectors)
```

## Phase 2: Matrix Operations (Week 1, Days 4-6)
```python
# Basic matrix operations
□ matrix_add(A, B)
□ matrix_scalar_multiply(scalar, A)
□ matrix_multiply(A, B)
□ matrix_transpose(A)
□ identity_matrix(n)
□ zero_matrix(m, n)

# Matrix-vector operations
□ matrix_vector_multiply(A, v)
□ outer_product(v, w)

# Properties
□ trace(A)
□ determinant(A)  # 2x2, 3x3, general
□ matrix_inverse(A)
□ rank(A)

# Linear systems
□ gaussian_elimination(A, b)
□ row_echelon_form(A)
□ reduced_row_echelon_form(A)
□ solve_linear_system(A, b)
□ find_null_space_basis(A)
```

## Phase 3: Advanced Operations (Week 2)
```python
# Eigenvalues and eigenvectors
□ characteristic_polynomial(A)
□ eigenvalues(A)
□ eigenvectors(A, lambda_i)
□ diagonalize(A)
□ matrix_power(A, k)  # Using diagonalization

# Orthogonality
□ gram_schmidt(vectors)
□ qr_decomposition(A)
□ is_orthogonal(vectors)
□ is_orthonormal(vectors)

# Projections
□ project_onto_subspace(b, A)
□ projection_matrix(A)
□ least_squares_solution(A, b)
□ pseudoinverse(A)

# SVD and PCA
□ svd(A)  # Full implementation
□ low_rank_approximation(A, k)
□ pca_fit(X, n_components)
□ pca_transform(X, components)
□ pca_explained_variance(singular_values)
```

## Phase 4: Specialized (Week 3-4)
```python
# Decompositions
□ lu_decomposition(A)
□ cholesky_decomposition(A)

# Matrix properties
□ is_positive_definite(A)
□ matrix_norm(A, ord='fro')  # Frobenius
□ matrix_norm(A, ord=2)      # Spectral
□ condition_number(A)

# Matrix calculus
□ gradient_vector(f, x)
□ jacobian_matrix(f, x)
□ hessian_matrix(f, x)
```

---

# MATHEMATICAL FORMULAS QUICK REFERENCE

## Vector Operations
```
Dot product:           a · b = Σ aᵢbᵢ = ||a|| ||b|| cos(θ)
L2 norm:              ||v||₂ = √(Σ vᵢ²)
L1 norm:              ||v||₁ = Σ |vᵢ|
Cosine similarity:     cos(θ) = (a·b)/(||a|| ||b||)
Projection:            proj_u(v) = ((v·u)/(u·u))u
```

## Matrix Operations
```
Matrix multiplication: (AB)ᵢⱼ = Σₖ AᵢₖBₖⱼ
Transpose:            (Aᵀ)ᵢⱼ = Aⱼᵢ
Trace:                tr(A) = Σᵢ Aᵢᵢ
Determinant (2×2):    det([a b; c d]) = ad - bc
Inverse (2×2):        A⁻¹ = (1/det(A))[d -b; -c a]
```

## Eigenvalues
```
Characteristic eq:     det(A - λI) = 0
Eigenvector:          Av = λv
Diagonalization:      A = PDP⁻¹ where D = diag(λ₁,...,λₙ)
Matrix power:         A^k = PD^kP⁻¹
```

## SVD and Decompositions
```
SVD:                  A = UΣVᵀ
Low-rank approx:      A_k = Σᵢ₌₁ᵏ σᵢuᵢvᵢᵀ
QR:                   A = QR (Q orthogonal, R upper triangular)
Cholesky:             A = LLᵀ (for positive definite A)
LU:                   A = LU (L lower, U upper triangular)
```

## Least Squares
```
Normal equations:      AᵀAx̂ = Aᵀb
Solution:             x̂ = (AᵀA)⁻¹Aᵀb = A⁺b
Ridge regression:     x̂ = (AᵀA + λI)⁻¹Aᵀb
Projection matrix:    P = A(AᵀA)⁻¹Aᵀ
```

## Matrix Calculus
```
∇(aᵀx):              = a
∇(xᵀAx):             = (A + Aᵀ)x = 2Ax (if A symmetric)
∇(||x||²):           = 2x
∇_X(tr(AX)):         = Aᵀ
∇_X(||AX - B||²_F):  = 2Aᵀ(AX - B)
```

---

# CONNECTION TO AI/ML ALGORITHMS

## Neural Networks
```
Forward pass:          h^(l) = σ(W^(l)h^(l-1) + b^(l))
Backpropagation:       ∂L/∂W^(l) = (h^(l-1))ᵀ δ^(l)
Weight update:         W ← W - η∂L/∂W
Batch processing:      H = XW (matrix multiplication)
```

## Transformer Attention
```
Attention scores:      A = softmax(QKᵀ/√d_k)
Output:               Z = AV
Multi-head:           MultiHead = Concat(head₁,...,head_h)W^O
Where:                Q = XW^Q, K = XW^K, V = XW^V
```

## PCA
```
Covariance:           C = (1/n)X̃ᵀX̃ (X̃ is centered)
Via eigendecomp:      C = VΛVᵀ (eigenvectors in V)
Via SVD:              X̃ = UΣVᵀ
Principal comps:      Columns of V
Projection:           Z = X̃V_k (keep k components)
Variance explained:   σᵢ²/Σσⱼ²
```

## Linear Regression
```
Model:                y = Xβ + ε
OLS solution:         β̂ = (XᵀX)⁻¹Xᵀy
Via QR:               β̂ = R⁻¹Qᵀy where X = QR
Via SVD:              β̂ = VΣ⁻¹Uᵀy where X = UΣVᵀ
Ridge:                β̂ = (XᵀX + λI)⁻¹Xᵀy
```

## Recommender Systems
```
Matrix factorization: R ≈ UVᵀ
Loss:                 L = ||R_obs - UVᵀ_obs||² + λ(||U||² + ||V||²)
User embedding:       u_i is row i of U
Item embedding:       v_j is row j of V
Prediction:           r̂ᵢⱼ = uᵢᵀvⱼ
```

---

# STUDY TIPS & STRATEGIES

## Visual Learning
- **Always visualize in 2D/3D** when possible
- Draw vectors, transformations, projections
- Use color coding for different concepts
- Animate transformations (use matplotlib, manim)

## Connections
- Link every concept to previous ones
- Ask: "How does this relate to ML?"
- Build concept maps showing relationships
- Write explanations in your own words

## Practice Problems
- Do exercises immediately after learning
- Start with simple cases (2×2, 3×3)
- Progress to general n×n
- Implement before looking at solutions

## Implementation
- Code everything from scratch first
- Then compare with library implementations
- Understand complexity (time and space)
- Test on various inputs (edge cases)

## Proof Techniques
- Direct proof: Assume premises, show conclusion
- Proof by contradiction: Assume negation, derive contradiction
- Proof by induction: Base case + inductive step
- Constructive proof: Build explicit example

## Common Mistakes to Avoid
- Confusing row vs column vectors
- Forgetting matrix multiplication is not commutative
- Mixing up transpose order: (AB)ᵀ = BᵀAᵀ
- Assuming all matrices are invertible
- Not checking dimensions before operations
- Using matrix inverse instead of solving systems
- Ignoring numerical stability issues

---

# RESOURCES MAPPED TO CONCEPTS

## Vectors & Basic Operations
- **3Blue1Brown**: Essence of Linear Algebra (videos 1-3)
- **Khan Academy**: Vector basics
- **Axler Chapter 1**: Vector spaces

## Matrices & Transformations
- **3Blue1Brown**: Videos 4-7
- **Strang Lectures 1-5**: MIT 18.06
- **Axler Chapters 3-5**: Linear maps

## Eigenvalues & SVD
- **3Blue1Brown**: Videos 13-16
- **Strang Lectures 21-29**: MIT 18.06
- **Trefethen & Bau**: Numerical Linear Algebra (Chapters 4-5)

## Applications to ML
- **Bishop**: Pattern Recognition & ML (Chapter 12: PCA)
- **Goodfellow et al.**: Deep Learning (Chapter 2: Linear Algebra)
- **Murphy**: Machine Learning (Chapters on linear models)

## Numerical Methods
- **Trefethen & Bau**: Numerical Linear Algebra (comprehensive)
- **Golub & Van Loan**: Matrix Computations (advanced)

---

# VALIDATION QUESTIONS

## After Week 1:
1. Can you explain the geometric meaning of dot product?
2. What's the difference between span and linear independence?
3. How do you test if vectors form a basis?
4. Solve a 3×3 linear system by hand
5. Explain the four fundamental subspaces

## After Week 2:
1. What are eigenvalues geometrically?
2. When is a matrix diagonalizable?
3. Explain SVD in your own words
4. Implement PCA from scratch
5. Why is SVD preferred over eigendecomposition?

## After Week 3-4:
1. What makes a matrix positive definite?
2. Explain matrix conditioning
3. Derive backpropagation using chain rule
4. When would you use Cholesky vs LU?
5. How does attention mechanism use linear algebra?

---

# YOUR NEXT IMMEDIATE STEPS

## Today (Complete Day 01):
1. ✅ Review what you've learned: vectors, addition, scalar mult, linear combinations
2. 👉 **Learn dot product** (1-2 hours)
   - Watch 3Blue1Brown video
   - Read Axler section on inner products
   - Understand geometric interpretation
3. 👉 **Implement dot product functions** (1 hour)
   - dot_product(v1, v2)
   - angle_between_vectors(v1, v2)
   - projection_onto_vector(v, u)
4. 👉 **Learn vector norms** (1 hour)
   - L1, L2, L∞ norms
   - Implement norm functions
   - Understand applications to ML

## Tomorrow (Day 02):
1. **Span** (theory + visualization)
2. **Linear independence** (start)
3. Matrix operations (basic)

## This Week Goal:
- Complete all Phase 1 and Phase 2 implementations
- Understand first 13 concepts in critical path
- Be ready for eigenvalues in Week 2

---

# FINAL NOTES

This comprehensive map contains **ALL** linear algebra concepts you need for AI/ML engineering, from foundations to research-level topics.

**Learning Strategy**:
1. **Follow the critical path first** (red concepts)
2. **Don't skip fundamentals** - they compound
3. **Implement everything** - understanding comes from doing
4. **Connect to ML applications** constantly
5. **Review regularly** - linear algebra requires practice

**Timeline**:
- Week 1-2: Critical path (foundations + SVD/PCA)
- Week 3-4: Important topics (decompositions, matrix calculus)
- Week 5-6: Advanced topics (as needed for projects)

**Remember**:
- Linear algebra is the **language** of machine learning
- Every neural network operation is linear algebra
- Deep understanding here = faster progress later
- **SVD and eigendecomposition are the most important** for ML

You're currently at the very beginning (dot product is next). With 7 hours/day, you'll master the essentials in 2 weeks. Stay focused, implement everything, and connect concepts constantly.

**Ready to continue? Start with dot product!** 🚀