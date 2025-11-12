# Week 01 - Linear Algebra Deep Dive (Part 1)

  

**Phase:** Phase 1 - Mathematical Foundations

**Dates:** 2025-10-13 to 2025-10-18

**Focus:** Vector Spaces, Linear Independence, Basis, and Matrix Operations

  

---

  

## 🎯 Learning Objectives

  

- [ ] Master vector space axioms and subspace properties with rigorous proofs

- [ ] Understand linear independence, span, basis, and dimension deeply

- [ ] Implement matrix operations from scratch (no NumPy linear algebra functions)

- [ ] Complete 15+ proof-based exercises from Axler/MIT OCW

- [ ] Begin PCA project foundation with data preparation

- [ ] Write first blog post: "Vector Spaces: The Foundation of Linear Algebra"

  

---

  

## 📚 Resources

  

### Primary

- **Textbook:** Linear Algebra Done Right by Sheldon Axler (Chapter 1: Vector Spaces)
- [[Linear Algebra Done Right by Sheldon Axler.pdf]]

- **Textbook:** Introduction to Linear Algebra by Gilbert Strang (Chapters 1-2)
- [[Introduction to Linear Algebra 6th edition_02.pdf]]

- **Video:** MIT 18.06 Linear Algebra - Lectures 1-3 (Gilbert Strang)

- **Video:** 3Blue1Brown - Essence of Linear Algebra (Videos 1-3)

  

### Supplementary

- MIT OCW 18.06 Problem Sets 1-2

- Khan Academy: Linear Algebra review (if needed)

- Interactive Linear Algebra textbook (online, for visualizations)

  

### Problem Sets

- Axler Chapter 1 Exercises: 1-20 (focus on odd-numbered)

- MIT OCW 18.06 Problem Set 1: Problems 1-5

- Custom proof exercises (provided in daily logs)

  

---

  

## 📖 Key Topics

  

### Topic 1: Vector Spaces and Subspaces

**Math Concepts:**

- Vector space definition (8 axioms)

- Examples: ℝⁿ, polynomial spaces, function spaces

- Subspace definition and properties

- Sum and direct sum of subspaces

  

**Applications:**

- Feature spaces in machine learning

- Solution spaces of linear systems

- Kernel and image of linear transformations (preview)

  

**Proofs to Master:**

- Prove the zero vector is unique in any vector space

- Prove that a subspace must contain the zero vector

- Prove the intersection of subspaces is a subspace

  

---

  

### Topic 2: Linear Independence, Span, and Basis

**Math Concepts:**

- Linear combinations and span

- Linear independence definition

- Basis: linearly independent spanning set

- Dimension of a vector space

- Coordinates relative to a basis

  

**Applications:**

- Feature selection in ML (removing dependent features)

- Dimensionality reduction foundations

- Rank of matrices and data matrices

  

**Proofs to Master:**

- Prove that if vectors are linearly dependent, one can be written as a combination of others

- Prove that all bases of a vector space have the same size (dimension)

- Prove the Spanning Lemma (removing dependent vectors maintains span)

  

---

  

### Topic 3: Matrix Operations and Transformations

**Math Concepts:**

- Matrix-vector multiplication as linear transformation

- Matrix-matrix multiplication

- Transpose properties

- Special matrices: identity, diagonal, symmetric

  

**Applications:**

- Weight matrices in neural networks

- Data transformation and preprocessing

- Linear layers in deep learning

  

**Implementation Focus:**

- All operations implemented from scratch

- Understand computational complexity

- Vectorization strategies

  

---

  

## 💻 Implementation Tasks

  

### Week 1 Core Implementations

```python

# Task 1: Vector Operations

def vector_add(v1, v2):

    """Add two vectors element-wise"""

def vector_scalar_multiply(scalar, vector):

    """Multiply vector by scalar"""

def dot_product(v1, v2):

    """Compute dot product of two vectors"""

def vector_norm(v, p=2):

    """Compute p-norm of vector (default L2)"""

  

# Task 2: Matrix Operations

def matrix_multiply(A, B):

    """Multiply matrices A and B (implement the definition)"""

def matrix_transpose(A):

    """Return transpose of matrix A"""

def matrix_vector_multiply(A, v):

    """Multiply matrix A by vector v"""

def identity_matrix(n):

    """Create n×n identity matrix"""

  

# Task 3: Linear Independence and Span

def is_linearly_independent(vectors):

    """Check if set of vectors is linearly independent"""

def gram_schmidt(vectors):

    """Orthogonalize vectors using Gram-Schmidt process"""

def find_basis(vectors):

    """Find basis from a spanning set (remove dependent vectors)"""

  

# Task 4: Gaussian Elimination (Foundation)

def row_echelon_form(A):

    """Reduce matrix to row echelon form"""

def solve_linear_system(A, b):

    """Solve Ax = b using Gaussian elimination"""

  

# Task 5: Visualizations

def visualize_vectors_2d(vectors, labels=None):

    """Visualize vectors in 2D space"""

def visualize_span_2d(v1, v2):

    """Visualize span of two vectors"""

def visualize_linear_transformation(A):

    """Show how matrix A transforms the unit square"""

```

  

---

  

## 📊 Daily Breakdown

  

### Day 1 (Monday) - Vector Spaces Foundation

- Theory: Vector space definition, axioms, examples

- Problems: Axler exercises 1, 2, 4, 5, 7

- Implementation: Vector operations (add, scalar mult, dot product)

- Project: Set up PCA project structure, download MNIST

  

### Day 2 (Tuesday) - Subspaces and Linear Combinations

- Theory: Subspaces, sums of subspaces

- Problems: Axler exercises 8, 9, 10, 12

- Implementation: Matrix operations (multiply, transpose)

- Project: Explore MNIST data, compute basic statistics

  

### Day 3 (Wednesday) - Linear Independence

- Theory: Linear independence, spanning sets

- Problems: Axler exercises 13, 15, 17, MIT PS1 problems

- Implementation: Linear independence checker, Gram-Schmidt

- Project: Center data, compute covariance matrix structure

  

### Day 4 (Thursday) - Basis and Dimension

- Theory: Basis definition, dimension theorem

- Problems: Axler exercises 18, 19, 20, proofs

- Implementation: Gaussian elimination, row reduction

- Project: Plan eigenvalue computation approach

  

### Day 5 (Friday) - Integration Day

- Review: Connect all Week 1 concepts

- Problems: Challenge problems, additional proofs

- Implementation: Complete all Week 1 tasks, refactor code

- Project: Test implementations on sample data

  

### Day 6 (Saturday) - Validation and Blog

- Validation: Run all code tests, verify against NumPy

- Problems: Any incomplete exercises

- Implementation: Add documentation, unit tests

- Project: Document Week 1 progress

- Blog: Complete "Vector Spaces" blog post draft

  

---

  

## 🎯 Project Milestone

  

**Week 1 Contribution to PCA Project:**

- [ ] Set up project repository structure

- [ ] Download and explore MNIST dataset

- [ ] Implement data loading and preprocessing

- [ ] Center data (subtract mean)

- [ ] Visualize sample images

- [ ] Compute and visualize covariance matrix (preview)

- [ ] Document mathematical foundations needed

  

**Deliverable:**

Clean Jupyter notebook showing data exploration and mathematical setup for PCA

  

---

  

## ✅ Validation Checkpoints

  

### Daily Self-Check

- Can I explain today's concepts without looking at notes?

- Did I complete proof exercises honestly (no premature peeking)?

- Do my implementations match NumPy results?

- Did I write in my learning journal?

  

### End of Week 1 Validation

**Mathematical Understanding:**

- [ ] Can derive/prove vector space properties

- [ ] Can determine linear independence of any vector set

- [ ] Can explain basis and dimension intuitively and formally

- [ ] Can perform Gaussian elimination manually

  

**Implementation Skills:**

- [ ] All Week 1 functions implemented and tested

- [ ] Code is well-documented with docstrings

- [ ] Implementations match NumPy (within numerical precision)

- [ ] Can explain time complexity of each operation

  

**Problem-Solving:**

- [ ] Completed at least 15 exercises from Axler

- [ ] Worked through 3+ complete proofs

- [ ] Can create own examples for each concept

  

**Project Progress:**

- [ ] PCA project foundation established

- [ ] Data pipeline working

- [ ] Mathematical foundations documented

  

---

  

## 📝 Blog Post Outline

  

**Title:** "Vector Spaces: The Foundation of Linear Algebra"

  

**Sections:**

1. Introduction: Why vector spaces matter in AI/ML

2. What is a vector space? (8 axioms explained intuitively)

3. Subspaces: Spaces within spaces

4. Linear independence: The key to understanding dimensions

5. Basis: The minimal spanning set

6. Connections to machine learning (feature spaces, data matrices)

7. Code examples: Implementing basic operations

8. What's next: Linear transformations and matrices

  

---

  

## 🔗 Links to Create

  

- [[Day-01-Vector-Spaces-Foundation]]

- [[Day-02-Subspaces-Linear-Combinations]]

- [[Day-03-Linear-Independence]]

- [[Day-04-Basis-Dimension]]

- [[Day-05-Integration-Review]]

- [[Day-06-Validation-Blog]]

- [[Project-01-PCA-Image-Compression]]

- [[Blog-01-Vector-Spaces]]

  

---

  

## 📈 Progress Tracking

  

**Theory Completion:** 0/6 days

**Problems Solved:** 0/15+

**Implementations:** 0/5 tasks

**Blog Progress:** 0% (Draft)

**Project Progress:** 0% (Setup)

  

---

  

## 🎓 Week 1 Success Criteria

  

By end of Week 1, you should be able to:

1. ✅ Define and work with vector spaces rigorously

2. ✅ Determine if vectors are linearly independent

3. ✅ Find basis and dimension of any vector space

4. ✅ Implement matrix operations from scratch

5. ✅ Solve linear systems using Gaussian elimination

6. ✅ Explain concepts clearly in blog post

7. ✅ Have working PCA project foundation

  

**If you can do all of the above, you're ready for Week 2!**

  

---

  

## 💭 Reflection Prompts (End of Week)

  

1. What was the most challenging mathematical concept this week?

2. Which implementation was hardest? Why?

3. How do vector spaces connect to machine learning? (in your own words)

4. What proof technique did you find most useful?

5. What would you do differently next week?

6. Rate your confidence: Math (1-10), Coding (1-10), Overall (1-10)

  

---

  

**Next Week Preview:** Week 02 will cover eigenvalues, eigenvectors, SVD, and complete the PCA project!