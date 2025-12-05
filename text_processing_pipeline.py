"""
Text Processing Pipeline without LLMs
Includes multiple summarizers, filler word removal, and meaning extraction
"""

import re
import string
from typing import List, Dict, Tuple
from collections import Counter
import numpy as np
from dataclasses import dataclass

# Traditional ML/NLP libraries (not LLMs)
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.stem import PorterStemmer
from nltk.tag import pos_tag
from nltk.chunk import ne_chunk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

try:
    from gensim.summarization import summarize as gensim_summarize
    from gensim.summarization import keywords as gensim_keywords
    from gensim import corpora, models
    GENSIM_AVAILABLE = True
except ImportError:
    GENSIM_AVAILABLE = False

# Try to import sentence-transformers (optional - may fail due to dependency issues)
SENTENCE_TRANSFORMERS_AVAILABLE = False
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception:
    # Silently fail - embedding summarizer will be unavailable
    # This catches ImportError, RuntimeError, and any other import-related errors
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# Download required NLTK data
required_resources = ['punkt', 'punkt_tab', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng', 'maxent_ne_chunker', 'words', 'stopwords']
for resource in required_resources:
    try:
        nltk.download(resource, quiet=True)
    except:
        pass


@dataclass
class SummaryResult:
    """Container for summarization results"""
    method: str
    summary: str
    num_sentences: int
    compression_ratio: float


@dataclass
class MeaningExtraction:
    """Container for extracted meaning"""
    key_phrases: List[str]
    named_entities: List[Tuple[str, str]]  # (entity, type)
    topics: List[Tuple[str, float]]  # (topic, weight)
    important_sentences: List[str]


class FillerWordRemover:
    """Removes filler words and cleans text"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        # Common filler words
        self.filler_words = {
            'um', 'uh', 'er', 'ah', 'like', 'you know', 'actually',
            'basically', 'literally', 'really', 'very', 'quite',
            'sort of', 'kind of', 'I mean', 'well', 'so', 'just'
        }
        self.stemmer = PorterStemmer()
    
    def remove_fillers(self, text: str) -> str:
        """Remove filler words from text"""
        # Convert to lowercase for matching
        text_lower = text.lower()
        
        # Remove common filler phrases
        for filler in sorted(self.filler_words, key=len, reverse=True):
            pattern = r'\b' + re.escape(filler) + r'\b'
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        return text
    
    def clean_text(self, text: str, remove_stopwords: bool = False) -> str:
        """Clean text: remove fillers, stopwords, and normalize"""
        # Remove fillers
        text = self.remove_fillers(text)
        
        if remove_stopwords:
            words = word_tokenize(text)
            words = [w for w in words if w.lower() not in self.stop_words]
            text = ' '.join(words)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        return text.strip()


class TextRankSummarizer:
    """TextRank algorithm for extractive summarization"""
    
    def __init__(self, similarity_threshold: float = 0.1):
        self.similarity_threshold = similarity_threshold
    
    def _sentence_similarity(self, sent1: List[str], sent2: List[str]) -> float:
        """Calculate similarity between two sentences"""
        if len(sent1) == 0 or len(sent2) == 0:
            return 0.0
        
        # Word overlap similarity
        set1 = set(sent1)
        set2 = set(sent2)
        
        if len(set1) == 0 or len(set2) == 0:
            return 0.0
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0
    
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """Extract summary using TextRank"""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        # Tokenize sentences
        tokenized_sentences = [word_tokenize(sent.lower()) for sent in sentences]
        
        # Build similarity matrix
        n = len(sentences)
        similarity_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    similarity_matrix[i][j] = self._sentence_similarity(
                        tokenized_sentences[i], tokenized_sentences[j]
                    )
        
        # PageRank-like algorithm
        scores = np.ones(n) / n
        
        for _ in range(10):  # Iterations
            new_scores = np.zeros(n)
            for i in range(n):
                for j in range(n):
                    if similarity_matrix[j][i] > 0:
                        new_scores[i] += similarity_matrix[j][i] * scores[j]
            scores = new_scores / (new_scores.sum() + 1e-10)
        
        # Get top sentences
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary_sentences = [sentences[i] for i in top_indices]
        return ' '.join(summary_sentences)


class LSASummarizer:
    """Latent Semantic Analysis for summarization"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
        self.svd = TruncatedSVD(n_components=1)
    
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """Extract summary using LSA"""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        # Create TF-IDF matrix
        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        
        # Apply SVD
        lsa_matrix = self.svd.fit_transform(tfidf_matrix)
        
        # Get sentence scores (absolute values in first component)
        scores = np.abs(lsa_matrix[:, 0])
        
        # Get top sentences
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary_sentences = [sentences[i] for i in top_indices]
        return ' '.join(summary_sentences)


class TFIDFSummarizer:
    """TF-IDF based summarization"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english')
    
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """Extract summary using TF-IDF"""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        # Create TF-IDF matrix
        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        
        # Calculate sentence scores (sum of TF-IDF scores)
        scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        
        # Get top sentences
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary_sentences = [sentences[i] for i in top_indices]
        return ' '.join(summary_sentences)


class ClusteringSummarizer:
    """K-means clustering based summarization"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=200, stop_words='english')
    
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """Extract summary using clustering"""
        sentences = sent_tokenize(text)
        # Filter out empty sentences
        sentences = [s.strip() for s in sentences if s and len(s.strip()) > 0]
        
        if len(sentences) <= num_sentences:
            return ' '.join(sentences) if sentences else text
        
        # Create TF-IDF vectors
        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        
        # Cluster sentences
        n_clusters = min(num_sentences, len(sentences))
        if n_clusters < 1:
            return text
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(tfidf_matrix)
        
        # Get closest sentence to each cluster center
        selected_indices = []
        for i in range(n_clusters):
            cluster_indices = np.where(clusters == i)[0]
            if len(cluster_indices) > 0:
                cluster_vectors = tfidf_matrix[cluster_indices]
                center = kmeans.cluster_centers_[i]
                distances = cosine_similarity(cluster_vectors, [center])
                closest_idx = cluster_indices[np.argmax(distances)]
                selected_indices.append(closest_idx)
        
        if not selected_indices:
            return text
        
        selected_indices = sorted(selected_indices)
        summary_sentences = [sentences[i] for i in selected_indices if i < len(sentences)]
        return ' '.join(summary_sentences) if summary_sentences else text


class EmbeddingSummarizer:
    """Sentence embedding based summarization"""
    
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers not available")
        self.model = SentenceTransformer(model_name)
    
    def summarize(self, text: str, num_sentences: int = 5) -> str:
        """Extract summary using sentence embeddings"""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return text
        
        # Get sentence embeddings
        embeddings = self.model.encode(sentences)
        
        # Calculate similarity to mean embedding (centroid)
        mean_embedding = np.mean(embeddings, axis=0)
        similarities = cosine_similarity(embeddings, [mean_embedding])
        scores = similarities.flatten()
        
        # Get top sentences
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        summary_sentences = [sentences[i] for i in top_indices]
        return ' '.join(summary_sentences)


class MeaningExtractor:
    """Extract meaning from text using various techniques"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=50, stop_words='english')
        self.stemmer = PorterStemmer()
    
    def extract_key_phrases(self, text: str, top_n: int = 10) -> List[str]:
        """Extract key phrases using TF-IDF"""
        if GENSIM_AVAILABLE:
            try:
                keywords = gensim_keywords(text, words=top_n, split=True)
                return keywords if isinstance(keywords, list) else keywords.split()
            except:
                pass
        
        # Fallback to TF-IDF
        words = word_tokenize(text.lower())
        words = [w for w in words if w.isalnum()]
        
        # Calculate word frequencies
        word_freq = Counter(words)
        
        # Get top words
        top_words = [word for word, _ in word_freq.most_common(top_n)]
        return top_words
    
    def extract_named_entities(self, text: str) -> List[Tuple[str, str]]:
        """Extract named entities using NLTK"""
        try:
            sentences = sent_tokenize(text)
            entities = []
            
            for sent in sentences:
                if not sent or len(sent.strip()) == 0:
                    continue
                words = word_tokenize(sent)
                if len(words) == 0:
                    continue
                pos_tags = pos_tag(words)
                tree = ne_chunk(pos_tags)
                
                for subtree in tree:
                    if hasattr(subtree, 'label'):
                        entity = ' '.join([token for token, pos in subtree.leaves()])
                        entity_type = subtree.label()
                        entities.append((entity, entity_type))
            
            return entities
        except Exception:
            # Return empty list if NER fails (e.g., missing resources)
            return []
    
    def extract_topics(self, text: str, num_topics: int = 3) -> List[Tuple[str, float]]:
        """Extract topics using LDA"""
        if not GENSIM_AVAILABLE:
            return []
        
        sentences = sent_tokenize(text)
        tokenized = [word_tokenize(sent.lower()) for sent in sentences]
        tokenized = [[w for w in sent if w.isalnum()] for sent in tokenized]
        
        if len(tokenized) < 2:
            return []
        
        # Create dictionary and corpus
        dictionary = corpora.Dictionary(tokenized)
        corpus = [dictionary.doc2bow(sent) for sent in tokenized]
        
        # Train LDA model
        lda_model = models.LdaModel(corpus, num_topics=num_topics, 
                                    id2word=dictionary, passes=10, random_state=42)
        
        # Get topics
        topics = []
        for idx, topic_str in lda_model.print_topics(-1):
            # Parse topic string: "0.123*word1 + 0.456*word2 + ..."
            words_and_weights = []
            for part in topic_str.split(' + '):
                if '*' in part:
                    weight_str, word = part.split('*', 1)
                    try:
                        weight = float(weight_str.strip())
                        word = word.strip().strip('"')
                        words_and_weights.append((word, weight))
                    except:
                        continue
            
            # Sort by weight and get top words
            words_and_weights.sort(key=lambda x: x[1], reverse=True)
            top_words = [word for word, _ in words_and_weights[:5]]
            avg_weight = sum(w for _, w in words_and_weights[:5]) / len(top_words) if top_words else 0.0
            topic_description = ', '.join(top_words)
            topics.append((topic_description, avg_weight))
        
        return topics
    
    def extract_important_sentences(self, text: str, num_sentences: int = 5) -> List[str]:
        """Extract most important sentences"""
        sentences = sent_tokenize(text)
        if len(sentences) <= num_sentences:
            return sentences
        
        # Use TF-IDF to score sentences
        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        scores = np.array(tfidf_matrix.sum(axis=1)).flatten()
        
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)
        
        return [sentences[i] for i in top_indices]
    
    def extract_all(self, text: str) -> MeaningExtraction:
        """Extract all meaning components"""
        return MeaningExtraction(
            key_phrases=self.extract_key_phrases(text),
            named_entities=self.extract_named_entities(text),
            topics=self.extract_topics(text),
            important_sentences=self.extract_important_sentences(text)
        )


class TextProcessingPipeline:
    """Main pipeline for text processing"""
    
    def __init__(self):
        self.filler_remover = FillerWordRemover()
        self.summarizers = {
            'textrank': TextRankSummarizer(),
            'lsa': LSASummarizer(),
            'tfidf': TFIDFSummarizer(),
            'clustering': ClusteringSummarizer(),
        }
        
        # Add embedding summarizer if available
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.summarizers['embedding'] = EmbeddingSummarizer()
            except:
                pass
        
        # Add Gensim summarizer if available
        if GENSIM_AVAILABLE:
            self.summarizers['gensim'] = None  # Special handling
        
        self.meaning_extractor = MeaningExtractor()
    
    def preprocess(self, text: str, remove_fillers: bool = True) -> str:
        """Preprocess text: remove fillers and clean"""
        if remove_fillers:
            text = self.filler_remover.clean_text(text)
        return text
    
    def summarize_all(self, text: str, num_sentences: int = 5) -> List[SummaryResult]:
        """Generate summaries using all available methods"""
        results = []
        original_sentences = len(sent_tokenize(text))
        
        for method_name, summarizer in self.summarizers.items():
            try:
                if method_name == 'gensim' and GENSIM_AVAILABLE:
                    # Gensim has different API
                    ratio = num_sentences / original_sentences if original_sentences > 0 else 0.2
                    summary = gensim_summarize(text, ratio=min(ratio, 0.5))
                    # Gensim might return None or empty string
                    if not summary or len(summary.strip()) == 0:
                        continue
                else:
                    summary = summarizer.summarize(text, num_sentences)
                    if not summary or len(summary.strip()) == 0:
                        continue
                
                summary_sentences = len(sent_tokenize(summary))
                compression = 1 - (summary_sentences / original_sentences) if original_sentences > 0 else 0
                
                results.append(SummaryResult(
                    method=method_name,
                    summary=summary,
                    num_sentences=summary_sentences,
                    compression_ratio=compression
                ))
            except Exception as e:
                print(f"Error with {method_name}: {e}")
                continue
        
        return results
    
    def process(self, text: str, num_sentences: int = 5, 
                remove_fillers: bool = True) -> Dict:
        """Complete pipeline: preprocess, summarize, extract meaning"""
        # Preprocess
        cleaned_text = self.preprocess(text, remove_fillers)
        
        # Summarize with all methods
        summaries = self.summarize_all(cleaned_text, num_sentences)
        
        # Extract meaning
        meaning = self.meaning_extractor.extract_all(cleaned_text)
        
        return {
            'original_length': len(text),
            'cleaned_length': len(cleaned_text),
            'summaries': summaries,
            'meaning': meaning,
            'cleaned_text': cleaned_text
        }


if __name__ == "__main__":
    # Sample text for demonstration
    sample_text = """
    Artificial intelligence has revolutionized many aspects of modern life. 
    Machine learning algorithms can process vast amounts of data to identify patterns 
    that would be impossible for humans to detect manually. Deep learning, a subset of 
    machine learning, uses neural networks with multiple layers to learn complex 
    representations of data. Natural language processing enables computers to understand 
    and generate human language. Computer vision allows machines to interpret and analyze 
    visual information from the world. These technologies are being applied in healthcare, 
    finance, transportation, and many other industries. The field continues to evolve 
    rapidly with new breakthroughs occurring regularly. Researchers are working on making 
    AI systems more explainable and trustworthy. Ethical considerations around AI 
    deployment are becoming increasingly important. The future of AI holds great promise 
    but also requires careful consideration of its implications. Machine learning models 
    require large datasets for training. Data quality is crucial for model performance. 
    Feature engineering plays an important role in machine learning pipelines. 
    Cross-validation helps prevent overfitting in machine learning models. 
    Hyperparameter tuning can significantly improve model accuracy. Ensemble methods 
    combine multiple models to achieve better results. Regularization techniques help 
    prevent overfitting in complex models. Transfer learning allows leveraging pre-trained 
    models for new tasks. Model interpretability is crucial for building trust in AI systems.
    """
    
    print("=" * 80)
    print("TEXT PROCESSING PIPELINE - DEMONSTRATION")
    print("=" * 80)
    
    # Create pipeline
    pipeline = TextProcessingPipeline()
    
    # Process text
    print("\nProcessing text...")
    results = pipeline.process(sample_text, num_sentences=5, remove_fillers=True)
    
    # Display results
    print(f"\nOriginal length: {results['original_length']} characters")
    print(f"Cleaned length: {results['cleaned_length']} characters")
    
    print("\n" + "=" * 80)
    print("SUMMARIES (Multiple Methods)")
    print("=" * 80)
    for summary_result in results['summaries']:
        print(f"\nMethod: {summary_result.method.upper()}")
        print(f"Compression: {summary_result.compression_ratio:.2%}")
        print(f"Summary: {summary_result.summary[:200]}...")
    
    print("\n" + "=" * 80)
    print("MEANING EXTRACTION")
    print("=" * 80)
    meaning = results['meaning']
    print(f"\nKey Phrases: {', '.join(meaning.key_phrases[:10])}")
    if meaning.named_entities:
        print(f"\nNamed Entities: {meaning.named_entities[:5]}")
    if meaning.topics:
        print(f"\nTopics:")
        for topic, weight in meaning.topics:
            print(f"  - {topic} (weight: {weight:.3f})")
    print(f"\nImportant Sentences:")
    for i, sent in enumerate(meaning.important_sentences[:3], 1):
        print(f"  {i}. {sent[:150]}...")
    
    print("\n" + "=" * 80)
    print("Pipeline executed successfully!")
    print("=" * 80)

