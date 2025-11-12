# Daily Log - October 13, 2025 (Day 01)

  

**Week:** [[Week-01-Linear-Algebra-Part-1]]

**Total Hours Today:** 7

**Focus:** Vector Spaces, Linear Independence, Matrix Operations from Scratch

  

---

  

## ⏰ Schedule

  

**Hours 1-2 (Theory): Vector Spaces Foundation**

- [ ] Read Axler Chapter 1, Sections 1.A, 1.B, 1.C (Vector spaces, subspaces)

- [ ] Watch 3Blue1Brown: "Vectors, what even are they?" (10 min)

- [ ] Watch 3Blue1Brown: "Linear combinations, span, and basis vectors" (10 min)

- [ ] Take detailed notes on vector space axioms

- [ ] Create own examples in ℝ² and ℝ³

- [ ] Understand: Why each of the 8 axioms is necessary

  

**Key Concepts to Master:**

- Vector space definition (8 axioms: commutativity, associativity, identity, inverse, etc.)

- Subspace definition (3 conditions: contains 0, closed under addition, closed under scalar mult)

- Examples: ℝⁿ, polynomial spaces Pₙ, function spaces

- Zero vector uniqueness

  

---

  

**Hour 3 (Problems): Proofs and Exercises**

- [ ] Axler Exercise 1.A: Problems 1, 2, 4, 5, 7

- [ ] Prove: The zero vector is unique in any vector space

- [ ] Prove: A subspace must contain the zero vector

- [ ] Prove: If S is a subspace and v ∈ S, then -v ∈ S

  

**Problem-Solving Strategy:**

1. Write down what you know (given)

2. Write down what you need to prove (goal)

3. Use definitions explicitly

4. Check your logic at each step

  

**Validation:** Can you explain each proof to someone else?

  

---

  

**Hours 4-5 (Implementation): Matrix Operations from Scratch**

- [ ] Set up development environment: `week1_day1_linear_algebra.ipynb`

- [ ] Implement vector operations:

  ```python

  - vector_add(v1, v2)

  - vector_scalar_multiply(scalar, vector)

  - dot_product(v1, v2)

  - vector_norm(v, p=2)

  ```

- [ ] Implement matrix operations:

  ```python

  - matrix_multiply(A, B)

  - matrix_transpose(A)

  - matrix_vector_multiply(A, v)

  - identity_matrix(n)

  ```

- [ ] Test all functions with simple examples

- [ ] Compare results with NumPy (validation)

- [ ] Add docstrings and comments

  

**Implementation Notes:**

- NO using NumPy's linear algebra functions (np.linalg)

- CAN use basic NumPy arrays and indexing

- Focus on correctness first, optimization later

  

---

  

**Hour 6 (Project): PCA Project Setup**

- [ ] Create project structure:

  ```

  project_1_pca/

  ├── data/

  ├── notebooks/

  │   └── pca_exploration.ipynb

  ├── src/

  │   └── pca.py

  └── README.md

  ```

- [ ] Download MNIST dataset (use keras.datasets or torchvision)

- [ ] Load and explore data:

  - Check dimensions

  - Visualize 10 sample digits

  - Compute basic statistics (mean, std)

- [ ] Write down PCA pipeline steps

- [ ] Identify what math you need to learn (eigenvalues, covariance)

  

---

  

**Hour 7 (Reading/Blog): Visual Learning & Reflection**

- [ ] Watch 3Blue1Brown: "Linear transformations and matrices" (10 min)

- [ ] Start blog post draft: "Vector Spaces: The Foundation of Linear Algebra"

  - Introduction: Why vector spaces matter in ML

  - Explain vector space definition in your own words

  - Include 2-3 examples with visualizations

  - Connect to machine learning (feature spaces)

- [ ] Daily reflection in learning journal:

  - What was hardest today?

  - What "clicked"?

  - What needs more review tomorrow?

  - Rate understanding: Math (1-10), Code (1-10)

  

---

  

## ✅ Completed Today

- [ ] Read Axler Chapter 1 (Sections 1.A-1.C)

- [ ] Watched 3 3Blue1Brown videos

- [ ] Completed 5+ proof exercises

- [ ] Implemented 8 functions from scratch

- [ ] Set up PCA project structure

- [ ] Downloaded and explored MNIST

- [ ] Started blog post draft

- [ ] Completed daily reflection

  

---

  

## 💡 Key Insights

- **Vector space axioms**: (Write your insights here after study)

- **Subspace intuition**: (What makes a subset a subspace?)

- **Matrix multiplication**: (Why is it defined this way?)

- **Connection to ML**: (How do vector spaces relate to features?)

  

---

  

## ❓ Questions/Blockers

- [ ] Which vector space axiom is hardest to understand?

- [ ] Any proof that doesn't make sense?

- [ ] Implementation challenges?

- [ ] Questions about PCA project?

  

**Action items for tomorrow:**

- Review any unclear concepts

- Ask in forums/communities if stuck

  

---

  

## 🔗 Links Created

- [[Axler-Chapter-1-Notes]]

- [[Vector-Space-Axioms]]

- [[Matrix-Operations-Implementation]]

- [[PCA-Project-Setup]]

- [[Blog-01-Vector-Spaces-Draft]]

  

---

  

## 📊 Progress Tracking

**Theory:** ⬜⬜⬜⬜⬜⬜ (0/6 sections)

**Problems:** ⬜⬜⬜⬜⬜ (0/5 exercises)

**Implementation:** ⬜⬜⬜⬜⬜⬜⬜⬜ (0/8 functions)

**Project:** ⬜ (0% setup)

  

---

  

**Energy Level:** ⭐⭐⭐⭐⭐

**Focus Quality:** ⭐⭐⭐⭐⭐

**Confidence:** ⭐⭐⭐⭐⭐

  

---

  

## 🎯 Tomorrow's Preview (Day 02)

**Focus:** Subspaces, sums of subspaces, more matrix operations

**Key concepts:** Direct sums, intersection of subspaces

**Implementation:** Complete any Day 1 tasks, start linear independence checker

  

---

  

**Notes:**

(Add any additional observations, thoughts, or reminders here)

[^1]: 
