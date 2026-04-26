"""
CivicAI Real-World Data Pipeline

Fetches and caches real historical data from the World Bank API (wbgapi)
to replace synthetic simulation environments with real-world bounds.
Provides normalized 0-1 metrics for the simulation state.
"""

from __future__ import annotations
import os
import json
import logging
from typing import Dict, Any

try:
    import wbgapi as wb
    import pandas as pd
except ImportError:
    wb = None
    pd = None

logger = logging.getLogger(__name__)

# Key World Bank Indicators we care about
INDICATORS = {
    'NY.GDP.MKTP.KD.ZG': 'gdp_growth',          # GDP growth (annual %)
    'FP.CPI.TOTL.ZG': 'inflation',              # Inflation, consumer prices (annual %)
    'SL.UEM.TOTL.ZS': 'unemployment',           # Unemployment, total (% of total labor force)
    'SP.DYN.LE00.IN': 'life_expectancy',        # Life expectancy at birth, total (years)
}

# Country to simulate (default to a global average or specific country like US, IN)
DEFAULT_ECONOMY = 'USA'

class RealWorldDataPipeline:
    def __init__(self, cache_file: str = "data_cache.json"):
        self.cache_file = cache_file
        self.data: Dict[str, Any] = {}
        self.current_year_index = 0
        self.years: list[str] = []
        
        self._load_or_fetch()

    def _load_or_fetch(self) -> None:
        if os.path.exists(self.cache_file):
            logger.info(f"Loading World Bank data from {self.cache_file}")
            with open(self.cache_file, 'r') as f:
                self.data = json.load(f)
                self.years = sorted(self.data.keys())
            return

        if wb is None or pd is None:
            logger.warning("wbgapi or pandas not installed. Using fallback mock data.")
            self._use_fallback()
            return

        logger.info("Fetching real World Bank data...")
        try:
            # Fetch last 20 years of data
            df = wb.data.DataFrame(list(INDICATORS.keys()), DEFAULT_ECONOMY, time=range(2000, 2023))
            
            # Process DataFrame into our cache format
            cache_data = {}
            for col in df.columns:
                year = col.replace('YR', '')
                year_data = {}
                for wb_code, friendly_name in INDICATORS.items():
                    val = df.loc[wb_code, col] if wb_code in df.index else None
                    if pd.isna(val):
                        val = 0.0
                    year_data[friendly_name] = float(val)
                cache_data[year] = year_data

            self.data = cache_data
            self.years = sorted(self.data.keys())
            
            with open(self.cache_file, 'w') as f:
                json.dump(self.data, f, indent=2)
                
        except Exception as e:
            logger.error(f"Failed to fetch World Bank data: {e}. Using fallback.")
            self._use_fallback()

    def _use_fallback(self) -> None:
        """Fallback to deterministic realistic historical data if API fails."""
        self.data = {
            "2008": {"gdp_growth": -0.1, "inflation": 3.8, "unemployment": 5.8, "life_expectancy": 78.0},
            "2009": {"gdp_growth": -2.6, "inflation": -0.4, "unemployment": 9.3, "life_expectancy": 78.3},
            "2010": {"gdp_growth": 2.7, "inflation": 1.6, "unemployment": 9.6, "life_expectancy": 78.5},
            "2011": {"gdp_growth": 1.6, "inflation": 3.2, "unemployment": 8.9, "life_expectancy": 78.6},
            "2012": {"gdp_growth": 2.3, "inflation": 2.1, "unemployment": 8.1, "life_expectancy": 78.8},
        }
        self.years = sorted(self.data.keys())

    def reset_to_year(self, year_index: int = 0) -> None:
        """Reset the internal pointer to a specific historical starting point."""
        self.current_year_index = max(0, min(year_index, len(self.years) - 1))

    def step_forward(self) -> Dict[str, float]:
        """Advance time and return the baseline real-world metrics for that year."""
        year = self.years[self.current_year_index]
        baseline = self.data[year]
        
        # Advance for next call, looping if necessary
        self.current_year_index = (self.current_year_index + 1) % len(self.years)
        
        return baseline

    def get_real_world_news(self) -> list[str]:
        """
        Returns a set of real-world unstructured news events corresponding
        to the current state of the world to be parsed by the LLM.
        """
        year = self.years[self.current_year_index]
        baseline = self.data[year]
        
        news = []
        if baseline["gdp_growth"] < 0:
            news.append(f"Global markets tumble as {DEFAULT_ECONOMY} enters recession.")
        if baseline["inflation"] > 4.0:
            news.append("Consumer prices hit record highs, squeezing household budgets.")
        if baseline["unemployment"] > 8.0:
            news.append("Jobless claims surge; mass layoffs reported in industrial sectors.")
            
        if not news:
            news.append("Economy shows signs of stable, moderate growth.")
            
        return news
