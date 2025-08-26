import asyncio
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import Swarm
from autogen_agentchat.conditions import MaxMessageTermination
from dotenv import load_dotenv
import asyncio
import dotenv
import os
from autogen_agentchat.ui import Console

load_dotenv()
api_key = os.getenv("OPEN_API_KEY")



async def main() -> None:
    # Use GPT-4o as the model client
    model_client = OpenAIChatCompletionClient(model="gpt-4o",api_key=api_key)

    # Define agents
    ad_copy_agent = AssistantAgent(
        "AdCopyAgent",
        model_client=model_client,
        handoffs=["ContentAgent", "NewsAgent"],  # can hand off if needed
        system_message=(
            "You are AdCopyAgent. You specialize in writing short, catchy ad copies. "
            "If asked about content ideas or news, hand off to the right agent."
        ),
    )

    content_agent = AssistantAgent(
        "ContentAgent",
        model_client=model_client,
        handoffs=["AdCopyAgent", "NewsAgent"],
        system_message=(
            "You are ContentAgent. You create social media post ideas, reels, and trending content strategies. "
            "If asked about ad copy or news, hand off."
        ),
    )

    news_agent = AssistantAgent(
        "NewsAgent",
        model_client=model_client,
        handoffs=["AdCopyAgent", "ContentAgent"],
        system_message=(
            "You are NewsAgent. You analyze the latest digital marketing trends and summarize recent updates. "
            "If asked about ads or content, hand off."
        ),
    )

    # Termination condition: stop after 5 messages
    termination = MaxMessageTermination(5)

    # Build swarm team
    team = Swarm([ad_copy_agent, content_agent, news_agent], termination_condition=termination)

    # Run a task
    task = "Give me Instagram reel ideas for an organic skincare brand."

    await Console(
        team.run_stream(task=task)
    )


asyncio.run(main())