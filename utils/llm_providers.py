"""LLM Provider integrations with dynamic model discovery"""
import httpx
import streamlit as st
from typing import List, Dict, Any

class LLMProvider:
    """Base class for LLM providers"""
    
    @staticmethod
    async def call_openrouter(model: str, messages: List[Dict], temperature: float = 0.7) -> str:
        """Call OpenRouter API"""
        api_key = st.secrets.get("OPENROUTER_API_KEY", "")
        
        if not api_key:
            return "Error: OpenRouter API key not configured"
        
        async with httpx.AsyncClient(timeout=60.0) as client:
            try:
                response = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": temperature,
                    }
                )
                response.raise_for_status()
                result = response.json()
                return result["choices"][0]["message"]["content"]
            except Exception as e:
                return f"Error calling {model}: {str(e)}"
    
    @staticmethod
    @st.cache_data(ttl=3600)  # Cache for 1 hour
    def get_available_models() -> Dict[str, List[str]]:
        """Dynamically fetch available models from OpenRouter"""
        api_key = st.secrets.get("OPENROUTER_API_KEY", "")
        
        if not api_key:
            # Fallback to basic list if no API key
            return {
                "OpenRouter": [
                    "openai/gpt-4o",
                    "anthropic/claude-3.5-sonnet",
                ]
            }
        
        try:
            # Fetch models from OpenRouter API
            response = httpx.get(
                "https://openrouter.ai/api/v1/models",
                headers={
                    "Authorization": f"Bearer {api_key}",
                },
                timeout=10.0
            )
            response.raise_for_status()
            data = response.json()
            
            # Define high-quality models we want to prioritize
            priority_models = [
                "openai/gpt-4o",
                "openai/gpt-4-turbo",
                "openai/gpt-4o-mini",
                "anthropic/claude-3.5-sonnet",
                "anthropic/claude-3-sonnet",
                "google/gemini-pro-1.5",
                "google/gemini-flash-1.5",
                "meta-llama/llama-3.1-405b-instruct",
                "meta-llama/llama-3.1-70b-instruct",
                "x-ai/grok-2",
                "mistralai/mistral-large",
                "qwen/qwen-2.5-72b-instruct",
                "deepseek/deepseek-chat",
            ]
            
            # Extract available model IDs
            available_models = []
            for model in data.get("data", []):
                model_id = model.get("id", "")
                
                # Only include priority models that are available
                if model_id in priority_models:
                    available_models.append(model_id)
            
            # Sort by priority order
            available_models.sort(key=lambda x: priority_models.index(x) if x in priority_models else 999)
            
            # If we found models, return them
            if available_models:
                return {"OpenRouter": available_models}
            
            # Fallback if no priority models found
            # Take first 10 chat models
            fallback_models = []
            for model in data.get("data", [])[:20]:
                model_id = model.get("id", "")
                # Filter for chat models only (exclude image/audio/etc)
                if any(provider in model_id for provider in ["openai", "anthropic", "google", "meta-llama", "mistral"]):
                    fallback_models.append(model_id)
                    if len(fallback_models) >= 10:
                        break
            
            return {"OpenRouter": fallback_models if fallback_models else ["openai/gpt-4o"]}
            
        except Exception as e:
            st.error(f"Error fetching models from OpenRouter: {str(e)}")
            # Fallback to safe defaults
            return {
                "OpenRouter": [
                    "openai/gpt-4o",
                    "openai/gpt-4-turbo",
                    "anthropic/claude-3.5-sonnet",
                    "google/gemini-pro-1.5",
                ]
            }
    
    @staticmethod
    def test_model_availability(model: str) -> bool:
        """Test if a specific model is available (optional utility)"""
        api_key = st.secrets.get("OPENROUTER_API_KEY", "")
        
        if not api_key:
            return False
        
        try:
            response = httpx.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "test"}],
                    "max_tokens": 1,
                },
                timeout=10.0
            )
            return response.status_code == 200
        except:
            return False
