import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server_params = StdioServerParameters(
    command='python',
    args=["server.py",]
)


async def main():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Availabletools", [t.name for t in tools.tools])

            result = await session.call_tool("get_taste_profile", {"user_id":"sowmya"})
            print("current profile", result.content[0].text)

            result = await session.call_tool("update_taste_profile", {
                "user_id":"sowmya",
                "profile": {
                    "preferred_genres":{"drama":0.9},
                     "preferred_moods":{"cozy":0.9},
                       "disliked_genres":{"comedy":0.6},
                       "min_rating":6
                }
                     
                     

                }
            )
            print("update", result.content)

            result = await session.call_tool("get_taste_profile", {"user_id": "sowmya"})
            print("Profile updated ", result.content)

asyncio.run(main())