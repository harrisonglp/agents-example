# imports
from pydantic_ai import Agent, RunContext, ModelRetry, UnexpectedModelBehavior
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic import BaseModel, Field
from typing import Optional
import asyncio
import json
import os


# Required environment variables
MODEL_BASE_URL = os.environ.get("OPENAI_BASE_URL") # "https://aigateway.jhuapl.edu/v1"
MODEL_KEY = os.environ.get("OPENAI_API_KEY")


# Our custom data
weather_data = json.load(open("weather_data.json"))


# Our custom weather info type
class WeatherInfo(BaseModel):
    city: str
    condition: str
    temperature_celsius: int


# Initialize our agent
agent = Agent(
    OpenAIChatModel("gpt-4o-mini"),
    system_prompt=("You are a helpful assistant that can check weather and retrieve user information.")
)


# ---------------------------
# ----       CODE       -----
# ---------------------------
@agent.tool_plain
async def get_weather(city: str) -> str:
    """
    Retrieve the current weather for a city.

    Returns a human-readable weather description.
    """
    if city.lower() in weather_data:
        return f"The weather in {city} is: {weather_data[city.lower()]}"
    return f"Weather data not available for {city}"


# ---------------------------
# ----       Main       -----
# ---------------------------
async def main() -> None:
    agent = Agent(
        OpenAIChatModel("gpt-4o-mini"),
        system_prompt=("You are a helpful assistant that can check weather and retrieve user information.")
    )

    result = await agent.run(
        "What's the weather in Paris?", 
        output_type=WeatherInfo
    )
    print(result)

if __name__ == "__main__":
    asyncio.run(main())
