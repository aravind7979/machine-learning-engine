# Mini AI Learning Engine

A modular Python machine learning engine built to explore AI fundamentals from first principles. 

This repository documents my progressive journey in building learning systems from scratch: starting with **unsupervised representation learning and document clustering**, and evolving into **custom neural networks, backpropagation, and deep learning architectures**.

---

## 🚀 Current Implementation: Phase 1 — Unsupervised Document Clustering

Phase 1 implements an end-to-end, unsupervised document clustering and inference pipeline without external AI APIs or pretrained language models.

### Key Features Implemented:
- **Recursive JSON Parsing**: Custom document parser in `data_loader.py` and `preprocessor.py` that recursively traverses arbitrary nested JSON objects and arrays to extract clean text.
- **Text Preprocessing**: Lowercasing, punctuation removal via regex, stop-word filtering, and whitespace normalization.
- **TF-IDF Vector Space**: Converts raw text documents into high-dimensional numerical vectors using Term Frequency–Inverse Document Frequency with $L_2$ normalization.
- **K-Means Clustering**: Automatically groups documents into semantic clusters based on vector distance using K-Means++ initialization.
- **Centroid Keyword Extraction**: Analyzes cluster centroid weights to extract the top-N defining keywords for each cluster, revealing discovered topics.
- **Model Persistence & Inference**: Saves both the fitted vectorizer and trained K-Means model to disk via `joblib`, enabling instant cluster prediction for brand-new, unseen text inputs.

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
│   │   └── pipeline.py           # End-to-end training and inference pipeline
│   ├── main.py                   # FastAPI backend setup
│   └── requirements.txt          # Project dependencies
├── .gitignore                    # Git hygiene rules
└── README.md                     # Project documentation
```

---

## 🛠️ Tech Stack

- **Language:** Python 3.10+
- **Numerical Computing:** NumPy
- **Machine Learning:** Scikit-Learn (`TfidfVectorizer`, `KMeans`)
- **Serialization:** Joblib
- **Backend API:** FastAPI, Uvicorn

---

## ⚡ How to Run

### 1. Setup Virtual Environment
```bash
# Navigate to backend
cd backend

# Create and activate virtual environment
python -m venv venv

# Windows (PowerShell/CMD):
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Clustering & Inference Pipeline
```bash
python -m src.pipeline
```

### 3. Pipeline Output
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
Doc 0 [Cluster 2]: aravind 20 developer true python fastapi restful api aravind...
Doc 1 [Cluster 1]: machine learning foundations supervised unsupervised learnin...
Doc 2 [Cluster 0]: fastapi web framework fastapi modern high performance web fr...
Doc 3 [Cluster 1]: neural networks deep learning deep learning models use layer...
Doc 4 [Cluster 0]: building rest apis restful web services use http methods lik...
Doc 5 [Cluster 0]: docker containers containers package software dependencies t...

--- 5. Saving Models ---
Successfully saved models to: backend/models/

================ TESTING INFERENCE ================
New Text: 'I want to train a convolutional neural network with gradient descent.'
Assigned Cluster: 1
Cluster Theme: ['learning', 'machine', 'networks']
```

---

## 🛣️ Experimental Roadmap

- [x] **Phase 1: Unsupervised Document Clustering** (TF-IDF, K-Means, Persistence, Inference)
- [ ] **Phase 2: Implement a single neuron manually using Python**
- [ ] **Phase 3: NumPy-based neural network (Vectorized forward propagation)**
- [ ] **Phase 4: Small feed-forward neural network with dataset training**
- [ ] **Phase 5: Basic backpropagation from scratch (Gradient descent & chain rule)**
- [ ] **Phase 6: Small PyTorch models**
- [ ] **Phase 7: Small text neural network**

---

## 👨‍💻 Author

**Aravind Babu Indrapally**  
Founder & Developer
