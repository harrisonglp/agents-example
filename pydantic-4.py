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
    system_prompt="You are a helpful assistant that can check weather and retrieve user information.",
    output_type=WeatherInfo, # Set a global output type for all agent runs
    output_retries=5 # Add a retry policy for outputs that fail validation, with up to 5 retries
)


# ---------------------------
# ----       CODE       -----
# ---------------------------
@agent.tool
async def get_weather(ctx: RunContext[str], city: Optional[str] = None) -> str:
    """
    Retrieve the current weather for a city.

    If a city name is provided, return the weather for that city.
    If no city is provided, use the user's injected city from the runtime context.
    Returns a human-readable weather description.
    """
    resolved_city = city or ctx.deps

    if resolved_city.lower() in weather_data:
        return f"The weather in {resolved_city} is: {weather_data[resolved_city.lower()]}"
    return f"Weather data not available for {resolved_city}"


@agent.output_validator
async def validate_weather(ctx: RunContext[str], result: WeatherInfo) -> WeatherInfo:
    if result.temperature_celsius < -50 or result.temperature_celsius > 50:
        print(f"Validation failed for temperature: {result}")
        raise ModelRetry(
            f"Temperature {result.temperature_celsius}°C is outside the valid range (-50 to 50)."
        )
    return result


# ---------------------------
# ----       Main       -----
# ---------------------------
async def main() -> None:
    try:
        result = await agent.run(
            "What's the weather?",
            deps="Washington"
        )
        print(result)
    except UnexpectedModelBehavior as e:
        print("Model failed validation")
        print(e)

if __name__ == "__main__":
    asyncio.run(main())
