"""Council deliberation logic"""
import asyncio
from typing import List, Dict, Any
from utils.llm_providers import LLMProvider


class CouncilDeliberation:
    """Handles the 3-stage council process"""
    
    def __init__(self, models: List[str], chairman: str, temperature: float = 0.7):
        self.models = models
        self.chairman = chairman
        self.temperature = temperature
        self.provider = LLMProvider()
    
    async def stage1_individual_responses(self, query: str, search_context: str = "") -> Dict[str, str]:
        """Stage 1: Get individual responses from all models
        
        Args:
            query: The user's question
            search_context: Formatted web search results (optional)
            
        Returns:
            Dictionary mapping model names to their responses
        """
        
        # Build the prompt based on whether we have search context
        if search_context and search_context.strip():
            # With web search results
            user_message = f"""You have access to the following recent web search results:

{search_context}

---

Based on the above search results and your knowledge, please provide a comprehensive answer to the following question. Reference the search results when relevant and cite specific information you use from them.

Question: {query}"""
            
            system_prompt = "You are a helpful AI assistant with access to recent web search results. Use both the provided search context and your knowledge to give accurate, up-to-date answers."
        
        else:
            # Without web search
            user_message = query
            system_prompt = "You are a helpful AI assistant. Provide a clear, accurate, and comprehensive answer to the user's question."
        
        # Prepare messages
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        # Call all models concurrently
        tasks = [
            self.provider.call_openrouter(model, messages, self.temperature)
            for model in self.models
        ]
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle any errors gracefully
        results = {}
        for model, response in zip(self.models, responses):
            if isinstance(response, Exception):
                results[model] = f"Error calling {model}: {str(response)}"
            else:
                results[model] = response
        
        return results
    
    async def stage2_peer_review(self, query: str, responses: Dict[str, str]) -> Dict[str, str]:
        """Stage 2: Models review and rank each other's responses
        
        Args:
            query: Original question
            responses: Dictionary of model responses from Stage 1
            
        Returns:
            Dictionary mapping model names to their review/rankings
        """
        
        # Anonymize responses (A, B, C, D format)
        response_list = list(responses.items())
        anonymous_responses = "\n\n".join([
            f"Response {chr(65+i)}:\n{resp}"
            for i, (_, resp) in enumerate(response_list)
        ])
        
        review_prompt = f"""Original question: {query}

Here are multiple AI responses to evaluate:

{anonymous_responses}

Please evaluate and rank these responses from best to worst based on:
1. **Accuracy** - Is the information correct and factual?
2. **Completeness** - Does it fully address the question?
3. **Clarity** - Is it well-organized and easy to understand?
4. **Insight** - Does it provide valuable perspective or analysis?

Provide your ranking in this format:
Best to Worst: A, B, C, D

Then explain your reasoning for the ranking."""

        messages = [
            {"role": "system", "content": "You are an expert evaluator of AI responses. Provide fair, objective assessments based on quality criteria."},
            {"role": "user", "content": review_prompt}
        ]
        
        # Get reviews from all models concurrently (lower temperature for more consistent evaluation)
        tasks = [
            self.provider.call_openrouter(model, messages, temperature=0.3)
            for model in self.models
        ]
        
        reviews = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Handle errors gracefully
        results = {}
        for model, review in zip(self.models, reviews):
            if isinstance(review, Exception):
                results[model] = f"Error calling {model} for review: {str(review)}"
            else:
                results[model] = review
        
        return results
    
    async def stage3_chairman_synthesis(self, query: str, responses: Dict[str, str], reviews: Dict[str, str]) -> str:
        """Stage 3: Chairman synthesizes final answer from all perspectives
        
        Args:
            query: Original question
            responses: Individual model responses from Stage 1
            reviews: Peer reviews from Stage 2
            
        Returns:
            Final synthesized answer from the chairman
        """
        
        # Format responses with model labels
        responses_text = "\n\n".join([
            f"**Response {chr(65+i)} ({model.split('/')[-1]})**:\n{resp}"
            for i, (model, resp) in enumerate(responses.items())
        ])
        
        # Format reviews
        reviews_text = "\n\n".join([
            f"**Review by {model.split('/')[-1]}**:\n{review}"
            for model, review in reviews.items()
        ])
        
        chairman_prompt = f"""You are the chairman of an AI council. Your task is to synthesize the best possible answer from multiple AI perspectives.

**Original Question:**
{query}

---

**INDIVIDUAL RESPONSES FROM COUNCIL MEMBERS:**

{responses_text}

---

**PEER REVIEWS AND RANKINGS:**

{reviews_text}

---

**Your Task as Chairman:**

1. Analyze all responses and identify the most accurate information
2. Consider the peer review rankings and feedback
3. Resolve any contradictions between responses
4. Identify common themes and unique insights
5. Synthesize a comprehensive, accurate final answer

**Provide your final synthesized answer that represents the best collective wisdom of the council:**"""

        messages = [
            {"role": "system", "content": "You are the chairman of an AI council. Synthesize multiple expert perspectives into the most accurate and comprehensive answer possible."},
            {"role": "user", "content": chairman_prompt}
        ]
        
        # Chairman uses moderate temperature for balanced synthesis
        final_answer = await self.provider.call_openrouter(
            self.chairman,
            messages,
            temperature=0.5
        )
        
        return final_answer
