# Vision-Language Image Captioning and Robustness Analysis

This project implements and evaluates **image captioning systems** using custom vision-language models. 
The work spans three major parts: building a custom encoder-decoder model, studying robustness under image occlusion, and classifying generated captions using transformer-based architectures.

---

## 🎯 Project Overview

The project aims to generate captions for images and evaluate model robustness under perturbations. 
It explores both **custom-built encoder-decoder architectures** and **pretrained transformer models** to balance performance and efficiency.

### Key Objectives
- Develop a custom encoder-decoder model for image captioning  
- Compare performance with a pretrained vision-language model (SmolVLM)  
- Evaluate robustness under **image occlusion**  
- Build a caption classification system using BERT  

---

## 🏗️ Model Architectures

### Part A: Custom Encoder-Decoder Captioning Model
- **Encoder**: Vision Transformer (ViT) `google/vit-small-patch16-224`
- **Feature Projection**: Linear layer + ReLU to map ViT output to GPT-2 decoder input
- **Decoder**: Pretrained GPT-2 with autoregressive generation
- **Cross-Attention Module**: Multi-head attention to connect visual features with text generation
- **Freezing Strategy**: First 6 ViT layers frozen for efficiency

**Training Details:**
- Optimizer: AdamW  
- Learning Rate: 5e-5  
- Batch Size: 16  
- Epochs: 5  
- Loss Function: CrossEntropyLoss  
- Techniques: Mixed Precision (FP16), Gradient Accumulation, Dynamic Padding

### Part B: Robustness under Image Occlusion
- Analyzed captioning performance at occlusion levels: 0%, 10%, 50%, 80%  
- Compared **Custom Model** vs **SmolVLM**

**Findings:**
- Custom model is 3x–5x more robust under occlusion  
- BLEU metric most sensitive to occlusion  
- SmolVLM suffers severe performance drop at higher occlusions  

### Part C: Caption Classification with BERT
- **Encoder**: `bert-base-uncased` (frozen)  
- **Classification Head**: Feedforward network with ReLU, dropout=0.3, and softmax output  
- **Task**: Distinguish captions from custom vs SmolVLM models under perturbations  

**Results:**
- Validation Accuracy: 97.8%  
- Test Accuracy: 98.4%  
- Robust generalization across unseen perturbations  

---

## 📊 Results Summary

### Captioning Performance
| Model       | BLEU   | ROUGE-L | METEOR |
|-------------|--------|---------|--------|
| SmolVLM     | 0.0275 | 0.2244  | 0.1747 |
| Custom Model| 0.0444 | 0.2836  | 0.2082 |

### Occlusion Robustness (Decay %)
| Metric | Custom | SmolVLM |
|--------|--------|---------|
| BLEU   | ↓15.4% | ↓70.1%  |
| ROUGE-L| ↓4.2%  | ↓13.0%  |
| METEOR | ↓7.5%  | ↓15.7%  |

### Caption Classification
- Validation Accuracy: **97.85%**
- Test Accuracy: **98.39%**
- Perfect performance on custom model captions, stable on SmolVLM captions

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8+  
- CUDA-capable GPU (T4 or better recommended)  
- 12GB+ GPU memory  

### Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 📖 Usage

### 1. Image Captioning (Custom & SmolVLM)
```bash
jupyter notebook custom_captioning_model.ipynb
```

### 2. Robustness under Occlusion
```bash
jupyter notebook custom_captioning_model.ipynb
```

### 3. Caption Classification with BERT
```bash
jupyter notebook custom_captioning_model.ipynb
```

---

## 📁 Project Structure
```
├── custom_captioning_model.ipynb        # Custom encoder-decoder image captioning
├── custom_captioning_model.ipynb        # Image occlusion robustness analysis
├── custom_captioning_model.ipynb        # Caption classification with BERT
├── report.pdf     # Detailed technical report
├── README.md                 # Project documentation
├── requirements.txt          # Dependencies
```

---

## 🔮 Future Enhancements
- Extend to larger GPT-2 and ViT backbones  
- Explore multimodal pretraining for domain-specific data  
- Enhance robustness with adversarial occlusion training  
- Human evaluation of captions beyond automatic metrics  

---
