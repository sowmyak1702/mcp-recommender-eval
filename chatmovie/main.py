import asyncio, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from llm_adapter import chat

USER_ID = "sowmya"

SYSTEM = (
   "You are a friendly entertainment concierge. "
      "First call get_taste_profile. Then call search_movies, using the user's preferred "
      "genres and min_rating, but if the user asks for a specific genre, use that genre. "
      "The user's request always comes first; the profile only refines it. "
      "Recommend ONLY movies returned by search_movies, and explain why each fits. "
      "Never invent movie details."
  )

def to_ollama_tools(mcp_tools):
      """Convert MCP tool definitions to Ollama's format, hiding user_id from the model."""
      tools = []
      for t in mcp_tools:
          props = {k: v for k, v in t.inputSchema.get("properties", {}).items() if k != "user_id"}
          required = [r for r in t.inputSchema.get("required", []) if r != "user_id"]
          tools.append({"type": "function", "function": {
              "name": t.name,
              "description": t.description or "",
              "parameters": {"type": "object", "properties": props, "required": required},
          }})
      return tools

async def run_turn(session, messages, tools):
      for _ in range(5):                       # safety limit on tool-call rounds
          msg = chat(messages, tools)
          messages.append(msg)
          if not msg.tool_calls:
              return msg.content
          for call in msg.tool_calls:
              args = dict(call.function.arguments)
              args["user_id"] = USER_ID        # WE set the user, not the model
              print(f"  -> {call.function.name}({args})")
              result = await session.call_tool(call.function.name, args)
              messages.append({"role": "tool", "content": result.content[0].text})
      return "(stopped: too many tool calls)"

async def main():
      params = StdioServerParameters(command=sys.executable, args=["server.py"])
      async with stdio_client(params) as (read, write):
          async with ClientSession(read, write) as session:
              await session.initialize()
              tools = to_ollama_tools((await session.list_tools()).tools)
              messages = [{"role": "system", "content": SYSTEM}]
              print("Concierge ready. Type 'quit' to exit.")
              while True:
                  text = input("You: ").strip()
                  if text.lower() in ("quit", "exit"):
                      break
                  messages.append({"role": "user", "content": text})
                  print("Concierge:", await run_turn(session, messages, tools))

asyncio.run(main())