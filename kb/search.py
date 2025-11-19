"""
Knowledge Base Search Tool

Implements semantic and keyword-based search for finding related issues in the KB.
"""
import json
import os
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np


class KBSearchTool:
    """Tool for searching the knowledge base using semantic similarity."""
    
    def __init__(self, kb_path: str = None, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the KB search tool.
        
        Args:
            kb_path: Path to the knowledge base JSON file
            model_name: Name of the sentence transformer model for embeddings
        """
        if kb_path is None:
            # Default to knowledge_base.json in the kb directory
            current_dir = os.path.dirname(os.path.abspath(__file__))
            kb_path = os.path.join(current_dir, "knowledge_base.json")
        
        self.kb_path = kb_path
        self.kb_entries = self._load_kb()
        self.model = SentenceTransformer(model_name)
        self.embeddings = self._build_embeddings()
    
    def _load_kb(self) -> List[Dict[str, Any]]:
        """Load knowledge base from JSON file."""
        with open(self.kb_path, 'r') as f:
            return json.load(f)
    
    def _build_embeddings(self) -> np.ndarray:
        """Build embeddings for all KB entries."""
        # Create searchable text from each entry
        searchable_texts = []
        for entry in self.kb_entries:
            # Combine title and symptoms into searchable text
            text = f"{entry['title']} {' '.join(entry['symptoms'])}"
            searchable_texts.append(text)
        
        # Generate embeddings
        embeddings = self.model.encode(searchable_texts, convert_to_numpy=True)
        return embeddings
    
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Search the knowledge base for related issues.
        
        Args:
            query: The search query (ticket description)
            top_k: Number of top results to return
            
        Returns:
            List of matching KB entries with similarity scores
        """
        if not query or not query.strip():
            return []
        
        # Generate query embedding
        query_embedding = self.model.encode([query], convert_to_numpy=True)[0]
        
        # Calculate cosine similarity
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results with similarity scores
        results = []
        for idx in top_indices:
            entry = self.kb_entries[idx].copy()
            entry['similarity_score'] = float(similarities[idx])
            results.append(entry)
        
        return results
    
    def is_likely_known_issue(self, query: str, threshold: float = 0.5) -> bool:
        """
        Determine if a ticket is likely a known issue based on similarity threshold.
        
        Args:
            query: The ticket description
            threshold: Minimum similarity score to consider it a known issue
            
        Returns:
            True if likely a known issue, False otherwise
        """
        results = self.search(query, top_k=1)
        if not results:
            return False
        
        return results[0]['similarity_score'] >= threshold

