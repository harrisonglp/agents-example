# imports
import asyncio
import os
from pydantic_ai import Agent
from pydantic_ai.mcp import MCPServerStreamableHTTP
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider


# Required environment variables
MODEL_BASE_URL = os.environ.get("OPENAI_BASE_URL") # "https://aigateway.jhuapl.edu/v1"
MODEL_KEY = os.environ.get("OPENAI_API_KEY")

# Initialize our MCP server for weather data
weather_server = MCPServerStreamableHTTP("https://weather.chukai.io/mcp")

# Initialize our agent
agent = Agent(
    OpenAIChatModel("gpt-4o-mini"),
    system_prompt=("You are a helpful assistant that can check weather and retrieve user information."),
    toolsets=[weather_server]
)

# ---------------------------
# ----       Main       -----
# ---------------------------
async def main() -> None:
    result = await agent.run(
        "Use the MCP tool to get the current weather in Laurel, MD then print it."
    )
    print(result.output)


if __name__ == "__main__":
    asyncio.run(main())
