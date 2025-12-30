# 🤖 LLM Tokenization & BERT Analysis Project

A comprehensive Python project exploring Large Language Model (LLM) tokenization methods, BERT model architecture, and practical implementation for text classification using the IMDB dataset.

## 📋 Project Overview

This project demonstrates:
- Modern tokenization methods (Byte-Pair Encoding & WordPiece)
- BERT model architecture and components
- Dataset analysis and visualization
- BERT tokenizer deep dive
- Complete ML pipeline from data preprocessing to DataLoader creation

## 🎯 Learning Objectives

- ✅ Understanding LLM tokenization strategies
- ✅ BERT architecture (MLM, NSP, Special Tokens, Segment Embeddings)
- ✅ Dataset analysis and exploratory data analysis (EDA)
- ✅ HuggingFace transformers library usage
- ✅ PyTorch DataLoader creation for NLP tasks
- ✅ Practical implementation ready for model training

## 📦 Requirements

```bash
pip install torch transformers datasets pandas numpy matplotlib seaborn
```

**Dependencies:**
- Python 3.8+
- PyTorch
- Transformers (HuggingFace)
- Datasets (HuggingFace)
- Pandas, NumPy
- Matplotlib, Seaborn

## 🚀 Quick Start

```python
from transformers import BertTokenizer
from datasets import load_dataset

# Initialize
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
dataset = load_dataset('imdb')

# Run all tasks
python llm_tokenization_project.py
```

## 📚 Project Structure

```
├── llm_tokenization_project.py  # Main project file
├── README.md                     # This file
├── requirements.txt              # Dependencies
└── results/                      # Generated visualizations
    ├── imdb_analysis.png
    └── token_distribution.png
```

## 🔍 Tasks Breakdown

### Task A: Tokenization Methods
- Implementation of WordPiece tokenization
- Byte-Pair Encoding (BPE) demonstration
- Comparison of tokenization strategies

### Task B & C: Dataset Analysis
- Multi-dataset analysis (IMDB, Yelp, AG News)
- Statistical analysis (mean, median, std deviation)
- Comprehensive visualizations:
  - Label distribution
  - Text length histograms
  - Box plots by category
  - Cumulative distributions

### Task D & E: DataFrame Representation
- Pandas DataFrame creation from HuggingFace datasets
- Unique label identification
- Label mapping and interpretation

### Task F: Sample Extraction & Tokenization
- Extract positive/negative reviews
- Tokenize samples using BERT tokenizer
- Compare tokenization results

### Task G: Detailed Tokenization Analysis
- Token-by-token breakdown
- Input IDs and attention masks
- Position and token type identification

### Task H: Padding & Truncation
- Demonstrate padding behavior
- Show truncation for long sequences
- Compare different text lengths

### Task I: Batch Tokenization
- Batch processing demonstration
- Input IDs comparison across samples
- Attention mask analysis

### Task J: Max Length Comparison
- Compare max_length parameters (64, 128, 512)
- Analyze padding overhead
- Token count statistics

### Task K: Decoding Tokens
- Decode input_ids back to original text
- Verify encoding/decoding consistency
- Show special token handling

### Task L: Special Tokens
- [CLS] token demonstration
- [SEP] token usage
- Sentence pair encoding
- Token type IDs explanation

### Task M: batch_encode_plus
- Efficient batch encoding
- Benefits and use cases
- Output structure analysis

### Task N: Token Strings & Indices
- Detailed token information table
- Token IDs mapping
- Special vs content token identification

### Task O: Token Distribution Analysis
- Filter positive reviews
- Token length distribution
- Statistical analysis with visualizations
- Percentile calculations

### Task P: DataLoader Creation
- Train/validation/test split
- Custom Dataset class implementation
- DataLoader configuration
- Batch sampling demonstration

## 📊 Sample Outputs

### Dataset Statistics
```
📊 Dataset: imdb
  Total samples: 25,000
  Features: ['text', 'label']

🏷️ Labels: 2 classes
    Class 0: 12,500 (50.0%)
    Class 1: 12,500 (50.0%)

📝 Text Statistics:
  Mean length: 233.8 words
  Median: 174.0
  Min: 10, Max: 2,470
  Std: 169.5
```

### Tokenization Example
```
Original Text: This movie was absolutely fantastic! The acting was superb...
Tokens: ['[CLS]', 'this', 'movie', 'was', 'absolutely', 'fantastic', '!', '[SEP]']
Input IDs: [101, 2023, 3185, 2001, 7078, 10392, 999, 102]
Attention Mask: [1, 1, 1, 1, 1, 1, 1, 1]
```

### DataLoader Info
```
Dataset sizes:
  Train: 22,500
  Validation: 2,500
  Test: 25,000

DataLoaders created:
  Train batches: 1,407
  Val batches: 157
  Test batches: 1,563
  Batch size: 16
```

## 🎨 Visualizations

The project generates various visualizations:

1. **Label Distribution Bar Chart**
2. **Text Length Histogram**
3. **Box Plots by Category**
4. **Cumulative Distribution Curves**
5. **Token Length Distribution (Positive Reviews)**

## 🔬 Key Concepts Covered

### BERT Architecture
- **Masked Language Model (MLM)**: Predict masked tokens
- **Next Sentence Prediction (NSP)**: Sentence relationship
- **Bidirectional Encoding**: Context from both directions
- **Segment Embeddings**: Distinguish between sentences
- **Special Tokens**: [CLS], [SEP], [PAD], [MASK]

### Tokenization
- **WordPiece**: Subword tokenization used in BERT
- **Byte-Pair Encoding**: Merge frequent character pairs
- **Vocabulary**: Compact representation (20k-50k tokens)
- **OOV Handling**: Out-of-vocabulary word management

### Practical Considerations
- **Max Length**: Balance between context and efficiency
- **Padding**: Uniform batch sizes
- **Truncation**: Handle long sequences
- **Attention Mask**: Identify real vs padded tokens

## 🛠️ Usage Examples

### Run Specific Tasks

```python
# Task A: Tokenization methods
task_a_tokenization_methods()

# Task B-C: Dataset analysis
task_bc_dataset_analysis(['imdb', 'yelp_polarity'])

# Task F: Extract samples
task_f_extract_samples(dataset, tokenizer, n=5)

# Task O: Token distribution
task_o_positive_distribution(dataset, tokenizer)

# Task P: Create dataloaders
train_loader, val_loader, test_loader = task_p_create_dataloaders(dataset, tokenizer)
```

### Custom Dataset Analysis

```python
from datasets import load_dataset

# Load your dataset
custom_dataset = load_dataset('your_dataset_name')

# Analyze
analyzer = DatasetAnalyzer('your_dataset_name')
analyzer.load_data()
analyzer.analyze_dataset()
analyzer.visualize_dataset()
```

## 📈 Performance Metrics

- **Tokenization Speed**: ~1000 samples/second
- **Memory Usage**: Optimized batch processing
- **Scalability**: Handles datasets with 50k+ samples

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- HuggingFace for Transformers and Datasets libraries
- PyTorch team for the deep learning framework
- BERT paper: [Devlin et al., 2018](https://arxiv.org/abs/1810.04805)

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

## 🔗 Useful Resources

- [BERT Paper](https://arxiv.org/pdf/1810.04805)
- [HuggingFace Documentation](https://huggingface.co/docs)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Tokenization Guide](https://huggingface.co/learn/llm-course/chapter6/6)

---

**Made with ❤️ for NLP enthusiasts and learners**

⭐ Star this repository if you found it helpful!
