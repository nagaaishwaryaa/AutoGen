import asyncio
import os
from io import BytesIO

import requests
from PIL import Image
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import MultiModalMessage  # Correct import
from autogen_core import Image as AGImage
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load API key
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")

# Model client
model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

assistant = AssistantAgent(name="vision_assistant", model_client=model_client)

async def main():
    # Load and convert image
    pil_img = Image.open(BytesIO(requests.get("https://picsum.photos/300/200").content))
    ag_img = AGImage(pil_img)

    # Wrap instruction + image
    multimodal_msg = MultiModalMessage(
        content=["Please describe this image.", ag_img],
        source="user"
    )

    result = await assistant.run(task=multimodal_msg)
    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(main())
