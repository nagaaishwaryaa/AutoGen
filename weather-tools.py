import asyncio
import os
import requests
from dotenv import load_dotenv
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load keys from .env (only OpenAI & SerpAPI needed)
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")

# OpenAI model client
model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

# --- Tools ---

def get_weather(city: str) -> str:
    """Tool: Fetch live weather using Open-Meteo API"""
    # Step 1: get city coordinates from Open-Meteo geocoding API
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
    geo_resp = requests.get(geo_url).json()
    if "results" not in geo_resp:
        return f"❌ Could not find location: {city}"

    lat = geo_resp["results"][0]["latitude"]
    lon = geo_resp["results"][0]["longitude"]
    print(f"latitude = {lat}")

    print(f"longitude = {lon}")

    # Step 2: fetch current weather
    weather_url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
    )
    weather_resp = requests.get(weather_url).json()
    if "current_weather" not in weather_resp:
        return f"❌ Weather data not available for {city}"

    temp = weather_resp["current_weather"]["temperature"]
    wind = weather_resp["current_weather"]["windspeed"]

    return f"🌤️ {city.capitalize()}: {temp}°C, Wind {wind} km/h"


# --- Assistant with tools ---
assistant = AssistantAgent(
    name="smart_assistant",
    model_client=model_client,
    tools=[get_weather],  # register tools
)

# --- Run task ---
async def main():
   
    result2 = await assistant.run(task="What is the weather in New Delhi?")
    print("Weather reply:", result2.messages[-1].content)

    
if __name__ == "__main__":
    asyncio.run(main())
