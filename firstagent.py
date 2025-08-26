from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
import asyncio

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")

# Create model client
model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

# Create assistant agent
assistant = AssistantAgent(name="my_assistant", model_client=model_client)

# Async main function
async def main():
    result = await assistant.run(task="tell a joke about clowns. give only joke output")
    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(main())
