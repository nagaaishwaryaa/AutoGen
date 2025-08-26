import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import DiGraphBuilder, GraphFlow
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
import asyncio

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")


async def main():
    # Initialize OpenAI client
    model_client = OpenAIChatCompletionClient(model="gpt-4.1-mini",api_key=api_key)

    # Step 1: Explainer
    agent_e = AssistantAgent(
        "Explainer",
        model_client=model_client,
        system_message="You are a teacher. Explain difficult concepts in simple, easy-to-understand language."
    )

    # Step 2a: Translator
    agent_t = AssistantAgent(
        "Translator",
        model_client=model_client,
        system_message="You are a translator. Translate the explanation into Hindi."
    )

    # Step 2b: Quiz Maker
    agent_q = AssistantAgent(
        "QuizMaker",
        model_client=model_client,
        system_message="You are a quiz creator. Generate 3 short multiple-choice questions based on the explanation."
    )

    # Step 3: Feedback (merges both)
    agent_f = AssistantAgent(
        "Feedback",
        model_client=model_client,
        system_message="You are a mentor. Review both the translation and quiz. Then provide study tips and guidance."
    )

    # Build directed graph with fan-out: Explainer -> (Translator, QuizMaker) -> Feedback
    builder = DiGraphBuilder()
    builder.add_node(agent_e).add_node(agent_t).add_node(agent_q).add_node(agent_f)

    # Fan-out edges
    builder.add_edge(agent_e, agent_t)
    builder.add_edge(agent_e, agent_q)

    # Both Translator and QuizMaker flow into Feedback
    builder.add_edge(agent_t, agent_f)
    builder.add_edge(agent_q, agent_f)

    graph = builder.build()

    # Create GraphFlow orchestration
    team = GraphFlow(
        participants=[agent_e, agent_t, agent_q, agent_f],
        graph=graph,
        termination_condition=MaxMessageTermination(8),
    )

    # Console to render the run
    # Run the pipeline
    task="Explain the concept of photosynthesis."
    await Console(team.run_stream(task=task))



asyncio.run(main())
    
