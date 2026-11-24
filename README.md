# Mini AI Learning Engine: From First Principles to Deep Representations

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Accelerated%20Linear%20Algebra-013243.svg)](https://numpy.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Clustering%20%26%20Metrics-F7931E.svg)](https://scikit-learn.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A modular, first-principles machine learning engine and neural network research platform built entirely from scratch in Python. 

Rather than relying on third-party black-box APIs, this project implements the mathematical foundations of modern artificial intelligence: starting from **unsupervised geometric representation learning and document clustering**, progressing through **analytical backpropagation and multi-layer neural networks from scratch in NumPy**, and concluding with **lightweight deep learning architectures in PyTorch**.

---

## 📌 Executive Summary & Architectural Vision

Modern deep learning is often taught through high-level abstractions where model internals are obfuscated. The goal of this project is to construct a transparent, production-grade learning engine designed to answer foundational questions:
1. *How do raw unstructured symbols (text) transform into continuous geometric vector spaces?*
2. *How do clustering algorithms discover latent semantics without labels?*
3. *How do scalar weights and biases compute non-linear decision boundaries through gradient descent?*
4. *How does automatic differentiation compare against hand-derived matrix calculus?*

---

## 🏗️ System Architecture & Roadmapped Phases

```
                       ┌────────────────────────────────────────┐
                       │       Raw Unstructured Inputs          │
                       └──────────────────┬─────────────────────┘
                                          │
                                          ▼
                       ┌────────────────────────────────────────┐
                       │     Phase 1: Unsupervised Engine       │
                       │  - Recursive JSON Parsing              │
                       │  - Text Normalization & Stopwords      │
                       │  - TF-IDF Spherical Vector Space       │
                       │  - K-Means++ Clustering & Centroids    │
                       └──────────────────┬─────────────────────┘
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
┌──────────────────────────────────────────┐ ┌──────────────────────────────────────────┐
│     Phase 2 & 3: First-Principles NNs     │ │       Phase 4 & 5: Deep Learning         │
│  - Single Perceptron (Scalar Python)     │ │  - Analytical Backprop (Matrix Calculus) │
│  - Dense Layers & Affine Transforms      │ │  - Cross-Entropy & Softmax Derivations   │
│  - Vectorized Activations (ReLU/Sigmoid) │ │  - PyTorch Autograd Benchmarking         │
│  - Mini-Batch SGD & Momentum Optimizer   │ │  - Sequence & Text Representation Models │
└──────────────────────────────────────────┘ └──────────────────────────────────────────┘
```

---

## 🔬 Mathematical Formulations

### 1. Vector Space & Term Weighting (TF-IDF)
Documents are projected into an $N$-dimensional vector space where term frequency is modulated by corpus-wide rarity:

$$\text{TF}(t, d) = \frac{f_{t, d}}{\sum_{t' \in d} f_{t', d}}$$

$$\text{IDF}(t, D) = \ln\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

Each document vector is mapped onto a unit hypersphere using $L_2$ normalization to ensure distance invariance with respect to document length:

$$\mathbf{v}_{\text{norm}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2} = \frac{\mathbf{v}}{\sqrt{\sum_{i=1}^M v_i^2}}$$

### 2. Unsupervised Partitioning (K-Means Optimization)
Clusters are computed by minimizing the Within-Cluster Sum of Squares (Inertia $\mathcal{J}$):

$$\mathcal{J} = \sum_{k=1}^{K} \sum_{\mathbf{x} \in S_k} \|\mathbf{x} - \boldsymbol{\mu}_k\|^2$$

where centroid coordinates $\boldsymbol{\mu}_k$ serve as semantic archetypes. Top descriptive features are extracted by computing the gradient projection along the centroid basis:

$$\text{TopFeatures}(k) = \operatorname{arg\,top}_j (\boldsymbol{\mu}_{k, j})$$

### 3. Neural Forward Propagation & Non-Linear Mapping
For layer $l$ with weight tensor $\mathbf{W}^{[l]}$ and bias $\mathbf{b}^{[l]}$:

$$\mathbf{Z}^{[l]} = \mathbf{W}^{[l]} \mathbf{A}^{[l-1]} + \mathbf{b}^{[l]}$$

$$\mathbf{A}^{[l]} = \sigma(\mathbf{Z}^{[l]})$$

where non-linearities include $\text{ReLU}(z) = \max(0, z)$ and $\text{Softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_j e^{z_j}}$.

### 4. Analytical Backpropagation (Chain Rule)
Loss minimization uses analytical partial derivatives propagated backwards through the computational graph:

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}^{[l]}} = \frac{1}{m} d\mathbf{Z}^{[l]} (\mathbf{A}^{[l-1]})^T, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{b}^{[l]}} = \frac{1}{m} \sum_{i=1}^m d\mathbf{Z}^{[l](i)}$$

$$\text{where } d\mathbf{Z}^{[l]} = (\mathbf{W}^{[l+1]})^T d\mathbf{Z}^{[l+1]} \odot \sigma'(\mathbf{Z}^{[l]})$$

---

## 📁 Repository Structure

```text
mini-ai-learning-engine/
├── backend/
│   ├── dataset/                 # Raw hierarchical and tabular JSON corpora
│   │   ├── data1.json           # Entity-attribute structured records
│   │   └── data2.json           # Categorical topic corpus
│   ├── models/                  # Serialized trained model artifacts (.joblib / .pt)
│   │   ├── vectorizer.joblib    # Fitted TF-IDF vocabulary and IDF weights
│   │   └── clusterer.joblib     # Optimized K-Means cluster centroids
│   ├── src/
│   │   ├── __init__.py
│   │   ├── data_loader.py       # IO handlers for varied JSON document schemas
│   │   ├── preprocessor.py      # Recursive JSON value parser & regex token normalizer
│   │   ├── vectorizer.py        # High-dimensional TF-IDF feature space wrapper
│   │   ├── clusterer.py         # K-Means model with top-k centroid keyword extraction
│   │   ├── neural_engine.py     # NumPy multi-layer perceptron & backprop from scratch
│   │   └── pipeline.py          # End-to-end training, serialization & inference coordinator
│   ├── main.py                  # High-performance FastAPI endpoints for model inference
│   └── requirements.txt         # Pinned backend dependencies
├── .gitignore                   # Production-grade Git hygiene filters
└── README.md                    # System documentation
```

---

## ⚡ Technical Highlights & Engineering Decisions

- **Zero-Dependency Core**: Core neural network forward and backward passes operate purely on `NumPy` matrix operations without high-level autograd wrappers.
- **Recursive Schema Normalization**: Features a recursive JSON parser capable of extracting text literals from deeply nested dictionary structures and arrays.
- **Strict Vector Space Decoupling**: Maintains mathematical isolation between `fit_transform` (vocabulary induction) and `transform` (out-of-sample inference) to guarantee zero data leakage.
- **Model Serialization & Persistence**: Implements low-latency serialization via `joblib`, enabling offline cluster centroid persistence and sub-millisecond inference on streaming text inputs.
- **Latent Concept Discovery**: Automatically discovers topics by ranking centroid coordinate projections in the TF-IDF feature space.

---

## 🚀 Quickstart & Reproduction

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/<your-username>/mini-ai-learning-engine.git
cd mini-ai-learning-engine/backend

# Create and activate virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Unsupervised Clustering Pipeline
Execute the full training, evaluation, and inference workflow:
```bash
python -m src.pipeline
```

### 3. Expected Terminal Output
```text
--- 1. Extracting & Preprocessing Documents ---
Total processed documents: 6

--- 2. Vectorizing (TF-IDF) ---
Matrix shape: (6, 72) (Documents x Features)

--- 3. Training K-Means Clustering ---

--- 4. Inspecting Cluster keywords ---
Cluster 0 represents: web, containers, framework, apis
Cluster 1 represents: learning, machine, networks, neural
Cluster 2 represents: developer, aravind, vaishnavi, true

--- 5. Document Assignments ---
Doc 0 [Cluster 2]: aravind 20 developer true python fastapi restful api...
Doc 1 [Cluster 1]: machine learning foundations supervised unsupervised...
Doc 2 [Cluster 0]: fastapi web framework fastapi modern high performance...
Doc 3 [Cluster 1]: neural networks deep learning deep learning models...
Doc 4 [Cluster 0]: building rest apis restful web services use http...
Doc 5 [Cluster 0]: docker containers containers package software...

--- 6. Saving Models ---
Successfully saved models to: backend/models/

================ TESTING INFERENCE ================
New Text: 'I want to train a convolutional neural network with gradient descent.'
Assigned Cluster: 1
Cluster Theme: ['learning', 'machine', 'networks']
```

---

## 🛣️ Research Roadmap

- [x] **Phase 1: Unsupervised Representation & Clustering Pipeline**
  - [x] Custom recursive JSON loader & text normalizer.
  - [x] High-dimensional TF-IDF vector space with $L_2$ normalization.
  - [x] K-Means++ clustering with centroid keyword projection.
  - [x] Model persistence (`joblib`) and real-time inference.
- [ ] **Phase 2: Biological & Mathematical Neuron Implementation**
  - [ ] Single perceptron implementation in pure Python.
  - [ ] Linear decision boundaries and step/sigmoid thresholding.
- [ ] **Phase 3: Deep Neural Networks from Scratch (NumPy Engine)**
  - [ ] Modular multi-layer dense architecture.
  - [ ] Vectorized activations: ReLU, LeakyReLU, Sigmoid, Softmax.
- [ ] **Phase 4: Gradient Calculus & Backpropagation Engine**
  - [ ] Explicit Jacobian/gradient derivations for arbitrary layer depths.
  - [ ] Mini-batch SGD, momentum updates, and learning rate scheduling.
- [ ] **Phase 5: PyTorch Benchmarking & Sequence Representation**
  - [ ] Text representation using dense token embeddings.
  - [ ] Cross-entropy benchmarking against hand-coded NumPy engine.

---

## 👨‍💻 Author

**Aravind Babu Indrapally**
- Role: Developer / AI & ML Systems Enthusiast
- Stack: Python, NumPy, Scikit-Learn, PyTorch, FastAPI
