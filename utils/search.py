"""Web search integration"""
from ddgs import DDGS
from typing import List, Dict
import streamlit as st

class WebSearch:
    """Web search handler"""
    
    @staticmethod
    def search_duckduckgo(query: str, max_results: int = 5) -> List[Dict]:
        """Search using DuckDuckGo"""
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                return [
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", "")
                    }
                    for r in results
                ]
        except Exception as e:
            st.error(f"Search error: {str(e)}")
            return []
    
    @staticmethod
    def format_search_results(results: List[Dict]) -> str:
        """Format search results for LLM context"""
        if not results:
            return "No search results found."
        
        formatted = "Web Search Results:\n\n"
        for i, result in enumerate(results, 1):
            formatted += f"{i}. {result['title']}\n"
            formatted += f"   URL: {result['url']}\n"
            formatted += f"   {result['snippet']}\n\n"
        
        return formatted
