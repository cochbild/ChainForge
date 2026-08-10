"""
    A custom model provider for ChainForge to support LM Studio hosted local models.
    
    LM Studio provides an OpenAI-compatible API endpoint for locally hosted models.
    This provider allows you to use any model loaded in LM Studio with ChainForge.
    
    NOTE: You must have LM Studio running with a model loaded before using this provider.
    By default, LM Studio runs on http://localhost:1235, but you may have configured
    a different port. Check LM Studio's Local Server settings for the port.
    
    WSL USERS: If ChainForge runs in WSL but LM Studio is on Windows, use the Windows
    host IP address instead of localhost (e.g., http://192.168.1.100:1235).
    Find Windows IP: ip route show | grep -i default | awk '{ print $3}' (in WSL)
"""
from chainforge.providers import provider
import requests
from typing import Optional, List, Dict, Any

# Constants
DEFAULT_BASE_URL = "http://172.23.128.1:1235"
UI_HELP = "ui:help"
UI_WIDGET = "ui:widget"
UI_PLACEHOLDER = "ui:placeholder"

# JSON schemas for the settings form
LM_STUDIO_SETTINGS_SCHEMA = {
  "settings": {
    "base_url": {
      "type": "string",
      "title": "Base URL",
      "description": f"The base URL of your LM Studio server (default: {DEFAULT_BASE_URL}). Include the protocol (http:// or https://) but not the /v1 path.",
      "default": DEFAULT_BASE_URL,
    },
    "temperature": {
      "type": "number",
      "title": "temperature",
      "description": "Controls the 'creativity' or randomness of the response.",
      "default": 0.7,
      "minimum": 0,
      "maximum": 2.0,
      "multipleOf": 0.01,
    },
    "max_tokens": {
      "type": "integer",
      "title": "max_tokens",
      "description": "Maximum number of tokens to generate in the response.",
      "default": 512,
      "minimum": 1,
      "maximum": 8192,
    },
    "top_p": {
      "type": "number",
      "title": "top_p",
      "description": "Nucleus sampling parameter. Controls diversity via nucleus sampling.",
      "default": 1.0,
      "minimum": 0,
      "maximum": 1.0,
      "multipleOf": 0.01,
    },
  },
  "ui": {
    "base_url": {
      UI_HELP: f"Default is {DEFAULT_BASE_URL}. Change this if LM Studio is running on a different host or port.",
      UI_PLACEHOLDER: DEFAULT_BASE_URL
    },
    "temperature": {
      UI_HELP: "Defaults to 0.7. Lower values make responses more focused and deterministic.",
      UI_WIDGET: "range"
    },
    "max_tokens": {
      UI_HELP: "Defaults to 512. Maximum number of tokens in the response.",
      UI_WIDGET: "range"
    },
    "top_p": {
      UI_HELP: "Defaults to 1.0. Lower values make responses more focused.",
      UI_WIDGET: "range"
    },
  }
}

def _get_windows_host_ip() -> str:
    """Try to detect Windows host IP when running in WSL."""
    try:
        import subprocess
        result = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=2
        )
        if result.returncode == 0:
            # Extract the default gateway IP (Windows host in WSL)
            for line in result.stdout.split('\n'):
                if 'default' in line:
                    parts = line.split()
                    if len(parts) >= 3:
                        return parts[2]
    except Exception:
        pass
    return None


def _get_available_model(base_url: str) -> str:
    """Fetch the first available model from LM Studio."""
    models_url = f"{base_url}/v1/models"
    try:
        models_response = requests.get(models_url, timeout=5)
    except requests.exceptions.ConnectionError as e:
        # Provide helpful error message for WSL users
        error_msg = f"Could not connect to LM Studio at {base_url}."
        if "localhost" in base_url or "127.0.0.1" in base_url:
            windows_ip = _get_windows_host_ip()
            if windows_ip:
                error_msg += f"\n\nWSL DETECTED: You're running ChainForge in WSL but trying to connect to 'localhost'."
                error_msg += f"\n'localhost' in WSL refers to WSL, not Windows where LM Studio is running."
                error_msg += f"\n\nSOLUTION: Change the Base URL setting to use your Windows host IP:"
                error_msg += f"\n  http://{windows_ip}:1235"
                error_msg += f"\n\n(Replace 1235 with your actual LM Studio port if different)"
            else:
                error_msg += "\n\nIf you're running ChainForge in WSL, use your Windows host IP instead of 'localhost'."
                error_msg += "\nFind Windows IP: ip route show | grep -i default | awk '{ print $3}' (in WSL)"
        error_msg += f"\n\nMake sure LM Studio is running and the server is started."
        raise ConnectionError(error_msg) from e
    
    if models_response.status_code != 200:
        raise ConnectionError(
            f"Could not fetch models from LM Studio. Status: {models_response.status_code}"
        )
    
    models_data = models_response.json()
    if not models_data.get("data") or len(models_data["data"]) == 0:
        raise ValueError("No models available in LM Studio. Please load a model first.")
    
    return models_data["data"][0]["id"]


def _normalize_base_url(base_url: str) -> str:
    """Normalize the base URL by removing trailing slashes and /v1."""
    base_url = base_url.rstrip('/')
    if base_url.endswith('/v1'):
        base_url = base_url[:-3]
    return base_url


def _build_messages(prompt: str, chat_history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Build the messages list for the API request."""
    messages = []
    if chat_history:
        messages.extend(chat_history)
    messages.append({"role": "user", "content": prompt})
    return messages


@provider(name="LM Studio",
          emoji="💻", 
          models=None,  # Models will be dynamically discovered or user-specified
          rate_limit="sequential",  # Sequential requests for local models
          settings_schema=LM_STUDIO_SETTINGS_SCHEMA)
def lm_studio_completion(
    prompt: str, 
    model: Optional[str] = None, 
    chat_history: Optional[List[Dict[str, Any]]] = None,
    base_url: str = DEFAULT_BASE_URL,
    temperature: float = 0.7,
    max_tokens: int = 512,
    top_p: float = 1.0,
    **kwargs
) -> str:
    """
    Calls LM Studio's OpenAI-compatible API endpoint.
    
    Args:
        prompt: The text prompt to send to the model
        model: Optional model name. If not specified, uses the first available model or default
        chat_history: Optional chat history in OpenAI format
        base_url: Base URL of LM Studio server
        temperature: Sampling temperature
        max_tokens: Maximum tokens to generate
        top_p: Nucleus sampling parameter
        **kwargs: Additional parameters to pass to the API
    
    Returns:
        The generated text response
    """
    # Normalize base URL
    base_url = _normalize_base_url(base_url)
    api_url = f"{base_url}/v1/chat/completions"
    
    # Get model if not specified
    if not model:
        try:
            model = _get_available_model(base_url)
            print(f"Using model: {model}")
        except requests.exceptions.RequestException as e:
            # Error message already handled in _get_available_model
            raise
    
    # Build messages
    messages = _build_messages(prompt, chat_history)
    
    # Prepare the request payload
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_p": top_p,
        **kwargs
    }
    
    print(f"Calling LM Studio model '{model}' at {api_url} with prompt '{prompt[:50]}...'")
    
    # Make the API request
    try:
        response = requests.post(
            api_url,
            json=payload,
            timeout=300,  # 5 minute timeout for local models
            headers={"Content-Type": "application/json"}
        )
        response.raise_for_status()
        response_data = response.json()
        
        if "choices" in response_data and len(response_data["choices"]) > 0:
            return response_data["choices"][0]["message"]["content"]
        raise ValueError("Unexpected response format from LM Studio API")
            
    except requests.exceptions.RequestException as e:
        raise ConnectionError(f"Error calling LM Studio API: {str(e)}")
    except KeyError as e:
        raise ValueError(f"Unexpected response format from LM Studio API. Missing key: {str(e)}")

