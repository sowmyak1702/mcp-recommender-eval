import ollama
  
MODEL = "qwen2.5:3b"   # later move this to config.py

def chat(messages, tools=None, model=MODEL):
      """Send messages (and optional tools) to the LLM. Return the reply message."""
      resp = ollama.chat(model=model, messages=messages, tools=tools)
      return resp.message