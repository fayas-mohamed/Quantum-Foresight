Q-FORESIGHT

Hybrid Quantum-Classical Paraphrase Detection

Q-Foresight is a research project that explores the integration of quantum computing and classical machine learning techniques for semantic paraphrase detection.

The project combines Sentence-BERT embeddings, Variational Quantum Circuits (VQC), LightGBM and Deep Learning models to identify whether two sentences convey similar meanings.

Project Objectives

- Develop a hybrid quantum-classical approach for paraphrase detection.
- Extract semantic representations using Sentence-BERT.
- Explore Variational Quantum Circuits for quantum feature extraction.
- Compare classical and hybrid machine learning approaches.
- Evaluate model performance using multiple experimental seeds and qubit configurations.

Methodology

1. Dataset: Microsoft Research Paraphrase Corpus (MRPC), obtained through Hugging Face GLUE.
2. Sentence Embeddings: "all-mpnet-base-v2" for generating 768-dimensional sentence embeddings.
3. Feature Extraction: Cosine similarity, L1 distance, L2 distance, Hadamard product and absolute difference.
4. Quantum Processing: Supervised Variational Quantum Circuits using PennyLane.
5. Hybrid Feature Fusion: Integration of classical features and quantum circuit outputs.
6. Classification: LightGBM, Multi-Layer Perceptron (MLP) and ensemble learning.
7. Evaluation: Accuracy, Precision, Recall and Weighted F1-score.

Technologies Used

- Python
- Sentence Transformers (SBERT)
- PyTorch
- PennyLane
- LightGBM
- Scikit-learn
- Hugging Face Datasets

Experimental Configuration

Components  and Configuration
Sentence model - all-mpnet-base-v2
Embedding dimension - 768
Quantum qubits - 4, 6, 8
VQC layers - 3
Quantum shots - Analytic expectation values
Random seeds - 42, 7, 2025
Classical classifier - LightGBM
Deep learning model -  MLP

Project Structure

Q-Foresight/
│
├── README.md
├── q_foresight_mrpc.py
└── requirements.txt

Research Focus

This project investigates the potential of combining quantum feature extraction with classical machine learning for semantic paraphrase detection.

The experiments compare classical models, quantum-enhanced models and ensemble approaches under different quantum circuit configurations.

Author

Fayas S Mohamed

B.Tech Computer Science and Engineering
TKM College of Engineering, Kollam

Research Interests: Quantum Computing,NLP and Hybrid Quantum-Classical Systems.
