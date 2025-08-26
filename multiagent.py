from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.messages import TextMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
import asyncio

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")

# Create model client
model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

# Create 3 assistant agents (unique names required)
script_assistant = AssistantAgent(
    name="script_agent",
    model_client=model_client,
    system_message="You are a script assistant. Write the script and characters for the story."
)

story_assistant = AssistantAgent(
    name="story_agent",
    model_client=model_client,
    system_message="You are a story writer. Write the story in an interesting manner with twists and turns."
)

conclusion_assistant = AssistantAgent(
    name="conclusion_agent",
    model_client=model_client,
    system_message="You are a conclusion specialist. Write the conclusion of the story."
)

# Build Team
team = RoundRobinGroupChat(
    [script_assistant, story_assistant, conclusion_assistant],
    max_turns=3
)

# Main task function
async def team_task():
    task = TextMessage(
        role="user",
        content="Write a story about the 101 dalmatians",
        source="user"
    )
    taskresult = await team.run(task=task)
    print(taskresult.messages[-1].content)

# Run the async function
if __name__ == "__main__":
    asyncio.run(team_task())
