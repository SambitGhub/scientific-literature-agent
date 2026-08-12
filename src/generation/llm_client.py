import json
import logging
import os
import requests
from typing import Dict, Any, Optional

import ollama

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    genai = None

from config import settings

logger = logging.getLogger(__name__)

class LLMClient:
    """
    Unified LLM interface for calling Ollama (primary) or Gemini (fallback).
    """

    def __init__(self, backend: Optional[str] = None):
        """
        Initialize the LLMClient.
        
        Args:
            backend: The backend to use ('ollama' or 'gemini'). If None, defaults to config.LLM_BACKEND.
        """
        self.backend = backend or settings.LLM_BACKEND
        self.ollama_model = settings.OLLAMA_MODEL
        self.gemini_model = settings.GEMINI_MODEL
        self.ollama_host = settings.OLLAMA_BASE_URL
        
        if self.backend == 'gemini':
            if not HAS_GEMINI:
                logger.error("google-generativeai package not installed. Run: pip install google-generativeai")
                return
            api_key = os.getenv("GEMINI_API_KEY", "")
            if api_key:
                genai.configure(api_key=api_key)
            else:
                logger.warning("Gemini API key not found. Will use fallback or fail if called.")

    def check_availability(self) -> bool:
        """
        Test if the configured backend is reachable.
        
        Returns:
            bool: True if available, False otherwise.
        """
        if self.backend == "ollama":
            try:
                # Check ollama host
                client = ollama.Client(host=self.ollama_host)
                client.list()
                return True
            except Exception as e:
                logger.error(f"Ollama is not reachable at {self.ollama_host}: {e}")
                return False
        elif self.backend == "gemini":
            if not os.getenv("GEMINI_API_KEY"):
                logger.error("Gemini API key not configured in environment (GEMINI_API_KEY).")
                return False
            if not HAS_GEMINI:
                logger.error("google-generativeai package not installed.")
                return False
            try:
                model = genai.GenerativeModel(self.gemini_model)
                response = model.generate_content("Hello")
                return True if response.text else False
            except Exception as e:
                logger.error(f"Gemini API is not reachable: {e}")
                return False
        return False

    def generate(self, prompt: str, system_prompt: str = '', temperature: Optional[float] = None, max_tokens: Optional[int] = None) -> str:
        """
        Send a prompt to the LLM and return the generated text.
        
        Args:
            prompt: The user prompt.
            system_prompt: The system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            
        Returns:
            str: Generated text response.
        """
        if temperature is None:
            temperature = settings.LLM_TEMPERATURE
            
        if self.backend == 'ollama':
            return self._call_ollama(prompt, system_prompt, temperature=temperature)
        elif self.backend == 'gemini':
            return self._call_gemini(prompt, system_prompt, temperature=temperature, max_tokens=max_tokens)
        else:
            raise ValueError(f"Unsupported LLM backend: {self.backend}")

    def generate_structured(self, prompt: str, system_prompt: str = '', response_format: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate JSON-structured output. Parse JSON from response.
        
        Args:
            prompt: The user prompt.
            system_prompt: The system prompt.
            response_format: Dictionary containing the desired JSON schema or format instructions.
            
        Returns:
            Dict: Parsed JSON dictionary.
        """
        # Append a strong instruction to return ONLY valid JSON
        structured_system_prompt = system_prompt
        structured_system_prompt += "\n\nYou MUST return ONLY a valid JSON object. Do NOT include markdown blocks like ```json or any other text before or after."
        
        if response_format:
            structured_system_prompt += f"\n\nThe JSON must match this structure:\n{json.dumps(response_format, indent=2)}"
            
        response_text = self.generate(prompt, system_prompt=structured_system_prompt, temperature=0.1)
        
        try:
            # Try to strip markdown json wrapper if present
            clean_text = response_text.strip()
            if clean_text.startswith("```json"):
                clean_text = clean_text[7:]
            if clean_text.startswith("```"):
                clean_text = clean_text[3:]
            if clean_text.endswith("```"):
                clean_text = clean_text[:-3]
            clean_text = clean_text.strip()
            
            return json.loads(clean_text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from LLM response. Error: {e}\nResponse: {response_text}")
            # Fallback returning a raw representation or empty dict
            return {"error": "Failed to parse JSON", "raw_response": response_text}

    def _call_ollama(self, prompt: str, system_prompt: str, **kwargs) -> str:
        """Call the local Ollama instance."""
        try:
            client = ollama.Client(host=self.ollama_host)
            
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            options = {}
            if "temperature" in kwargs and kwargs["temperature"] is not None:
                options["temperature"] = kwargs["temperature"]
                
            response = client.chat(
                model=self.ollama_model,
                messages=messages,
                options=options
            )
            
            return response.get("message", {}).get("content", "")
            
        except Exception as e:
            logger.error(f"Ollama generation failed: {e}")
            raise

    def _call_gemini(self, prompt: str, system_prompt: str, **kwargs) -> str:
        """Call the Gemini API."""
        try:
            model = genai.GenerativeModel(self.gemini_model, system_instruction=system_prompt if system_prompt else None)
            
            generation_config = genai.types.GenerationConfig()
            if "temperature" in kwargs and kwargs["temperature"] is not None:
                generation_config.temperature = kwargs["temperature"]
            if "max_tokens" in kwargs and kwargs["max_tokens"] is not None:
                generation_config.max_output_tokens = kwargs["max_tokens"]
                
            response = model.generate_content(prompt, generation_config=generation_config)
            return response.text
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            raise


if __name__ == "__main__":
    # Demo block
    logging.basicConfig(level=logging.INFO)
    client = LLMClient()
    if client.check_availability():
        print("Backend available. Testing generation...")
        print("Response:", client.generate("What is 2+2?", system_prompt="You are a math tutor."))
        
        print("\nTesting structured generation...")
        schema = {"result": "number", "explanation": "string"}
        res = client.generate_structured("What is 5*5?", response_format=schema)
        print("Structured:", res)
    else:
        print("Backend not available. Cannot test generation.")
