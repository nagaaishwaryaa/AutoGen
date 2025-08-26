import asyncio
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import MagenticOneGroupChat
from autogen_agentchat.ui import Console
import os
from dotenv import load_dotenv
import asyncio

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")


async def main() -> None:
    # Model client
    model_client = OpenAIChatCompletionClient(model="gpt-4o",api_key=api_key)

    # Define specialized agents
    bug_finder = AssistantAgent(
        "BugFinder",
        model_client=model_client,
        system_message="You are BugFinder. Identify bugs, inefficiencies, and potential errors in the given code."
    )

    optimizer = AssistantAgent(
        "PerformanceOptimizer",
        model_client=model_client,
        system_message="You are PerformanceOptimizer. Suggest optimizations to improve speed and efficiency."
    )

    clean_code_reviewer = AssistantAgent(
        "CleanCodeReviewer",
        model_client=model_client,
        system_message="You are CleanCodeReviewer. Improve readability, structure, and maintainability of the code."
    )

    # Create collaborative group chat
    team = MagenticOneGroupChat(
        [bug_finder, optimizer, clean_code_reviewer],
        model_client=model_client
    )

    # Example task: Debugging/refactoring
    task = """
    Here is a Python function that finds prime numbers up to n. 
    Please debug, optimize, and refactor it:

    def primes(n):
        primes = []
        for i in range(2, n+1):
            for j in range(2, i):
                if i % j == 0:
                    break
            else:
                primes.append(i)
        return primes
    """

    await Console(team.run_stream(task=task))


asyncio.run(main())
