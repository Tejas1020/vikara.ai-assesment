"""
Support Ticket Triage Agent

Orchestrates the triage process using LLM and KB search tools.
"""
import os
import time
from typing import Dict, Any, List
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

from kb.search import KBSearchTool


class TriageAgent:
    """Agent that triages support tickets using LLM and KB search."""
    
    # Category options
    CATEGORIES = ["Billing", "Login", "Performance", "Bug", "Question/How-To"]
    
    # Severity levels
    SEVERITIES = ["Low", "Medium", "High", "Critical"]
    
    def __init__(self, model_name: str = None, kb_tool: KBSearchTool = None):
        """
        Initialize the triage agent.
        
        Args:
            model_name: Hugging Face model name (defaults to env var or flan-t5-base)
            kb_tool: KB search tool instance
        """
        self.model_name = model_name or os.getenv("MODEL_NAME", "google/flan-t5-base")
        self.kb_tool = kb_tool or KBSearchTool()
        
        # Initialize the LLM pipeline
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self.generator = pipeline(
                "text2text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=-1  # Use CPU (use 0 for GPU if available)
            )
        except Exception as e:
            print(f"Warning: Could not load model {self.model_name}: {e}")
            print("Falling back to rule-based classification")
            self.generator = None
    
    def _call_llm_with_retry(self, prompt: str, max_length: int = 150, max_retries: int = 3, delay: float = 1.0) -> str:
        """
        Call LLM with retry logic for transient failures.
        
        Args:
            prompt: The prompt to send to the LLM
            max_length: Maximum length of generated text
            max_retries: Maximum number of retry attempts
            delay: Delay between retries in seconds
            
        Returns:
            Generated text or empty string if all retries fail
        """
        if not self.generator:
            return ""
        
        for attempt in range(max_retries):
            try:
                result = self.generator(prompt, max_length=max_length, do_sample=False)
                return result[0]['generated_text'].strip()
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(delay * (attempt + 1))  # Exponential backoff
                    continue
                else:
                    print(f"Error calling LLM after {max_retries} attempts: {e}")
                    return ""
        return ""
    
    def _extract_summary(self, description: str) -> str:
        """Extract a 1-2 line summary from the ticket description."""
        if not description or len(description.strip()) == 0:
            return "Empty ticket description"
        
        # Use LLM if available, otherwise use simple truncation
        if self.generator:
            prompt = f"Summarize this support ticket in 1-2 sentences: {description[:500]}"
            result = self._call_llm_with_retry(prompt, max_length=150)
            if result:
                return result
        
        # Fallback: simple truncation with first sentence
        sentences = description.split('.')
        if len(sentences) > 0:
            summary = sentences[0].strip()
            if len(summary) > 200:
                summary = summary[:197] + "..."
            return summary
        return description[:200] if len(description) > 200 else description
    
    def _classify_category(self, description: str, kb_results: List[Dict]) -> str:
        """Classify the ticket category."""
        # If KB results exist, use the most common category from matches
        if kb_results and kb_results[0]['similarity_score'] > 0.4:
            categories = [r['category'] for r in kb_results[:3]]
            # Return most common category
            from collections import Counter
            most_common = Counter(categories).most_common(1)
            if most_common:
                return most_common[0][0]
        
        # Use LLM for classification if available
        if self.generator:
            prompt = f"""Classify this support ticket into one of these categories: {', '.join(self.CATEGORIES)}
            
Ticket: {description[:300]}

Category:"""
            result = self._call_llm_with_retry(prompt, max_length=20)
            if result:
                # Validate category
                for cat in self.CATEGORIES:
                    if cat.lower() in result.lower():
                        return cat
        
        # Fallback: keyword-based classification
        description_lower = description.lower()
        category_keywords = {
            "Billing": ["billing", "invoice", "payment", "charge", "subscription", "refund"],
            "Login": ["login", "password", "authentication", "access", "account", "2fa"],
            "Performance": ["slow", "loading", "timeout", "performance", "lag"],
            "Bug": ["error", "bug", "crash", "broken", "not working", "failed"],
            "Question/How-To": ["how", "how to", "question", "help", "guide", "tutorial"]
        }
        
        for category, keywords in category_keywords.items():
            if any(keyword in description_lower for keyword in keywords):
                return category
        
        return "Bug"  # Default category
    
    def _classify_severity(self, description: str, category: str) -> str:
        """Classify the ticket severity."""
        description_lower = description.lower()
        
        # Critical keywords
        critical_keywords = ["critical", "down", "outage", "security breach", "data loss", "cannot access"]
        if any(keyword in description_lower for keyword in critical_keywords):
            return "Critical"
        
        # High severity indicators
        high_keywords = ["urgent", "important", "blocking", "production", "customer facing", "payment"]
        if any(keyword in description_lower for keyword in high_keywords):
            return "High"
        
        # Medium severity - billing and login issues are typically medium
        if category in ["Billing", "Login"]:
            return "Medium"
        
        # Question/How-To is typically low
        if category == "Question/How-To":
            return "Low"
        
        # Default to Medium
        return "Medium"
    
    def _determine_next_action(self, is_known: bool, kb_results: List[Dict], category: str, severity: str) -> str:
        """Determine the recommended next action."""
        if is_known and kb_results:
            top_match = kb_results[0]
            action = top_match.get('recommended_action', 'Review ticket details')
            return f"Known issue ({top_match['id']}): {action}"
        
        # New issue - suggest action based on category and severity
        if severity == "Critical":
            return "Immediately escalate to on-call engineer; notify team lead"
        elif severity == "High":
            if category == "Bug":
                return "Escalate to backend team; request logs and error details"
            elif category == "Billing":
                return "Escalate to billing team; verify transaction details"
            else:
                return "Escalate to appropriate team lead; gather additional context"
        elif category == "Question/How-To":
            return "Respond with helpful documentation; link to relevant KB articles"
        else:
            return "Ask customer for more details (logs, screenshots, steps to reproduce)"
    
    def triage(self, description: str) -> Dict[str, Any]:
        """
        Triage a support ticket.
        
        Args:
            description: Free-text ticket description
            
        Returns:
            Dictionary with triage results
        """
        if not description or len(description.strip()) == 0:
            return {
                "summary": "Empty ticket description",
                "category": "Bug",
                "severity": "Low",
                "is_known_issue": False,
                "related_issues": [],
                "next_action": "Request more information from customer"
            }
        
        # Step 1: Search knowledge base
        kb_results = self.kb_tool.search(description, top_k=3)
        is_known = self.kb_tool.is_likely_known_issue(description, threshold=0.5)
        
        # Step 2: Extract summary
        summary = self._extract_summary(description)
        
        # Step 3: Classify category
        category = self._classify_category(description, kb_results)
        
        # Step 4: Classify severity
        severity = self._classify_severity(description, category)
        
        # Step 5: Determine next action
        next_action = self._determine_next_action(is_known, kb_results, category, severity)
        
        # Format related issues (only include if similarity is meaningful)
        related_issues = [
            {
                "id": r["id"],
                "title": r["title"],
                "similarity_score": round(r["similarity_score"], 3)
            }
            for r in kb_results
            if r["similarity_score"] > 0.3
        ]
        
        return {
            "summary": summary,
            "category": category,
            "severity": severity,
            "is_known_issue": is_known,
            "related_issues": related_issues,
            "next_action": next_action
        }

