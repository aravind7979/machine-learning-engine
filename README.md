# Mini AI Learning Engine

A modular Python machine learning engine built to explore AI fundamentals from first principles. 

This repository documents my progressive journey in building learning systems from scratch: starting with **unsupervised representation learning and document clustering**, and evolving into **custom neural networks, backpropagation, and deep learning architectures**.

---

## 🚀 Implemented Phases

### Phase 1: Unsupervised Document Clustering
An end-to-end unsupervised document clustering and inference pipeline without external AI APIs or pretrained models.
- **Recursive JSON Parsing**: Custom document parser in `data_loader.py` and `preprocessor.py` that recursively traverses arbitrary nested JSON objects and arrays to extract clean text.
- **Text Preprocessing**: Lowercasing, punctuation removal via regex, stop-word filtering, and whitespace normalization.
- **TF-IDF Vector Space**: Converts raw text documents into high-dimensional numerical vectors using Term Frequency–Inverse Document Frequency with $L_2$ normalization.
- **K-Means Clustering**: Automatically groups documents into semantic clusters based on vector distance using K-Means++ initialization.
- **Centroid Keyword Extraction**: Analyzes cluster centroid weights to extract the top-N defining keywords for each cluster, revealing discovered topics.
- **Model Persistence & Inference**: Saves both the fitted vectorizer and trained K-Means model to disk via `joblib`, enabling instant cluster prediction for brand-new, unseen text inputs.

### Phase 2: Biological & Mathematical Neuron from Scratch
A pure Python implementation of an artificial neuron (Perceptron) built without external machine learning libraries.
- **Mathematical Linear Combination**: Implements the scalar weighted sum $z = \sum (w_i \cdot x_i) + b$ using pure Python data structures.
- **Activation Function (Sigmoid)**: Implements $\sigma(z) = \frac{1}{1 + e^{-z}}$ from mathematical first principles using Python's `math` module, mapping linear outputs into smooth probabilities $[0, 1]$.
- **Logic Gate Modeling**: Verified non-linear decision boundary modeling by solving the boolean **AND gate** ($w = [3.0, 3.0], b = -4.5$), demonstrating how weights encode feature importance and bias shifts the decision threshold.

### Phase 3: NumPy-Based Neural Network (Vectorized Forward Propagation)
Scaled from a single scalar neuron to a vectorized multi-layer neural network using NumPy linear algebra.
- **Modular `DenseLayer` Architecture**: Implements fully connected layers in `dense_layer.py` using matrix multiplication ($\mathbf{Z} = \mathbf{X} \cdot \mathbf{W} + \mathbf{b}$) to process entire sample batches simultaneously without Python loops.
- **Symmetry Breaking Initialization**: Initializes weight matrices with small scaled random values (`np.random.randn * 0.1`) and zero-initialized biases to prevent identical neuron updates.
- **Vectorized Activations**: Supports element-wise **ReLU** ($\max(0, z)$) and **Sigmoid** activations across matrix outputs.
- **Multi-Layer Forward Pass**: Stacks a hidden layer (`2 → 3`, ReLU) and output layer (`3 → 1`, Sigmoid), validating tensor shape transformations `(4, 2) → (4, 3) → (4, 1)` and inspecting pre-/post-ReLU activations.

---

## 📁 Project Structure

```text
Machine-Learning/
├── backend/
│   ├── dataset/
│   │   ├── data1.json            # Profile & skills entity data
│   │   └── data2.json            # Technical documents corpus
│   ├── models/
│   │   ├── vectorizer.joblib     # Saved TF-IDF vocabulary & IDF weights
│   │   └── clusterer.joblib      # Saved K-Means cluster centroids
│   ├── src/
│   │   ├── data_loader.py        # JSON file loading module
│   │   ├── preprocessor.py       # Recursive text extraction & cleaning
│   │   ├── vectorizer.py         # Modular TF-IDF vectorizer class
│   │   ├── clusterer.py          # K-Means model & centroid keyword extractor
│   │   ├── neuron.py             # Single artificial neuron from scratch (Pure Python)
│   │   ├── dense_layer.py        # Vectorized NumPy DenseLayer & multi-layer forward pass
│   │   └── pipeline.py           # End-to-end training and inference pipeline
│   ├── main.py                   # FastAPI backend setup
│   └── requirements.txt          # Project dependencies
├── .gitignore                    # Git hygiene rules
└── README.md                     # Project documentation
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Numerical Computing:** NumPy, Math (Native)
- **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `KMeans`)
- **Serialization:** Joblib
- **Backend API:** FastAPI, Uvicorn

---

## ⚡ How to Run

### 1. Run the Clustering & Inference Pipeline (Phase 1)
```bash
python -m src.pipeline
```

### 2. Run the Manual Neuron (Phase 2)
```bash
python src/neuron.py
```
**Neuron Output (AND Gate Truth Table):**
```text
Inputs [0, 0] -> 0.0109  (~0, False)
Inputs [0, 1] -> 0.1824  (~0, False)
Inputs [1, 0] -> 0.1824  (~0, False)
Inputs [1, 1] -> 0.8175  (~1, True)
```

### 3. Run the Vectorized Neural Network (Phase 3)
```bash
python src/dense_layer.py
```
**Multi-Layer Forward Pass Output:**
```text
Raw Hidden Z (before ReLU):
 [[ 0.          0.          0.        ]
 [ 0.15230299 -0.02341534 -0.0234137 ]
 [ 0.04967142 -0.01382643  0.06476885]
 [ 0.2019744  -0.03724177  0.04135516]]

After ReLU:
 [[0.         0.         0.        ]
 [0.15230299 0.         0.        ]
 [0.04967142 0.         0.06476885]
 [0.2019744  0.         0.04135516]]

Input Batch Shape:         (4, 2)
Hidden Layer Output Shape: (4, 3)
Final Output Shape:        (4, 1)

Predictions:
 [[0.5       ]
 [0.50601268]
 [0.50120086]
 [0.50748807]]
```

---

## 🛣️ Experimental Roadmap

- [x] **Phase 1: Unsupervised Document Clustering** (TF-IDF, K-Means, Persistence, Inference)
- [x] **Phase 2: Implement a single neuron manually using Python**
- [x] **Phase 3: NumPy-based neural network (Vectorized forward propagation)**
- [ ] **Phase 4: Small feed-forward neural network with dataset training**
- [ ] **Phase 5: Basic backpropagation from scratch (Gradient descent & chain rule)**
- [ ] **Phase 6: Small PyTorch models**
- [ ] **Phase 7: Small text neural network**

---

## 👨‍💻 Author

**Aravind Babu Indrapally**  
Founder & Developer
