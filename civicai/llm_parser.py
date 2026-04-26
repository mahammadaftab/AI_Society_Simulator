"""
CivicAI LLM Parser

Uses LiteLLM/OpenAI to convert unstructured news and text into
structured, quantitative modifiers (0-1) for the society state.
"""

from __future__ import annotations
import json
import logging
import os
from typing import Dict

try:
    import litellm
except ImportError:
    litellm = None

logger = logging.getLogger(__name__)

# Fallback modifiers if API key is not present or parsing fails
FALLBACK_MODIFIERS = {
    "recession": {"gdp_modifier": -0.05, "satisfaction_modifier": -0.1},
    "inflation": {"inflation_modifier": +0.03, "satisfaction_modifier": -0.05},
    "layoffs": {"employment_modifier": -0.05, "crime_modifier": +0.02},
    "stable": {"gdp_modifier": +0.01, "satisfaction_modifier": +0.02},
}

class LLMParser:
    def __init__(self, model: str = "gpt-3.5-turbo"):
        self.model = model
        self.has_key = os.environ.get("OPENAI_API_KEY") is not None

    def parse_news_to_modifiers(self, news_headlines: list[str]) -> Dict[str, float]:
        """
        Takes a list of news headlines and returns quantitative modifiers.
        If no API key is set, uses a simple deterministic keyword fallback.
        """
        combined_news = " ".join(news_headlines).lower()
        
        if not self.has_key or litellm is None:
            return self._deterministic_fallback(combined_news)
            
        prompt = f"""
        You are an economic sentiment analyzer. Read the following news headlines and
        output a JSON object with quantitative modifiers between -0.1 and 0.1 for the 
        following society metrics: gdp_modifier, inflation_modifier, employment_modifier, 
        satisfaction_modifier, crime_modifier.
        
        News: "{combined_news}"
        
        Output valid JSON only. Example: {{"gdp_modifier": -0.02, "satisfaction_modifier": -0.05}}
        """
        
        try:
            response = litellm.completion(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"}
            )
            result = json.loads(response.choices[0].message.content)
            
            # Ensure safe bounds and types
            safe_result = {}
            for k in ["gdp_modifier", "inflation_modifier", "employment_modifier", "satisfaction_modifier", "crime_modifier"]:
                val = float(result.get(k, 0.0))
                safe_result[k] = max(-0.2, min(0.2, val)) # Clamp to safe bounds
            return safe_result
            
        except Exception as e:
            logger.error(f"LLM parsing failed: {e}. Using fallback.")
            return self._deterministic_fallback(combined_news)

    def _deterministic_fallback(self, text: str) -> Dict[str, float]:
        """Simple keyword matching to ensure deterministic behavior without LLMs."""
        mods = {
            "gdp_modifier": 0.0,
            "inflation_modifier": 0.0,
            "employment_modifier": 0.0,
            "satisfaction_modifier": 0.0,
            "crime_modifier": 0.0
        }
        
        for keyword, effects in FALLBACK_MODIFIERS.items():
            if keyword in text:
                for k, v in effects.items():
                    mods[k] = mods.get(k, 0.0) + v
                    
        return mods
