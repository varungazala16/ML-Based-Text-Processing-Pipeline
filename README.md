# Text Processing Pipeline

A comprehensive text processing pipeline that uses traditional ML techniques (no LLMs) to summarize large text, remove filler words, and extract meaning. Features multiple summarization algorithms for comparison.

## Features

- **Multiple Summarization Methods**:
  - TextRank (Graph-based ranking algorithm)
  - LSA (Latent Semantic Analysis)
  - TF-IDF (Term Frequency-Inverse Document Frequency)
  - K-means Clustering
  - Gensim TextRank (optional)
  - Sentence Embeddings (optional)

- **Filler Word Removal**: Automatically removes common filler words and phrases

- **Meaning Extraction**:
  - Key phrase extraction
  - Named Entity Recognition (NER)
  - Topic modeling (LDA)
  - Important sentence identification

## Installation

1. Clone the repository:

pip install -r requirements.txt. 
The pipeline will automatically download required NLTK data on first run.

## Usage

### Basic Usage
then
from text_processing_pipeline import TextProcessingPipeline

# Create pipeline instance
pipeline = TextProcessingPipeline()

# Process your text
text = "Your large text here..."
results = pipeline.process(text, num_sentences=5, remove_fillers=True)

# Access summaries
for summary in results['summaries']:
    print(f"{summary.method}: {summary.summary}")
    print(f"Compression: {summary.compression_ratio:.2%}\n")

# Access extracted meaning
meaning = results['meaning']
print(f"Key Phrases: {meaning.key_phrases}")
print(f"Named Entities: {meaning.named_entities}")
print(f"Topics: {meaning.topics}")### Run Demo

python text_processing_pipeline.py## Requirements

- Python 3.7+
- nltk
- scikit-learn
- numpy
- gensim (optional, for additional summarization features)

## Project Structure
