import asyncio
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.ui import Console
import os
from dotenv import load_dotenv

# Load API key from .env
load_dotenv()
api_key = os.getenv("OPEN_API_KEY")

# Tool functions
async def suggest_diet(condition: str) -> str:
    return f"For {condition}, eat more whole grains, vegetables, fruits, and lean protein."

async def suggest_exercise(goal: str) -> str:
    return f"For {goal}, try 30 minutes of light cardio and strength training 3–4 times per week."

async def doctor_consult(symptom: str) -> str:
    return f"For symptom '{symptom}', please consult a physician for detailed evaluation."


async def main() -> None:
    # Model client
    model_client = OpenAIChatCompletionClient(model="gpt-4o", api_key=api_key)

    # Selector agent
    triage_nurse = AssistantAgent(
        "Triage_Nurse",
        model_client,
        description=(
            "Acts as the selector. Based on the user's concern, "
            "decide whether to call Dietitian_Agent (for food/diet), "
            "Fitness_Agent (for exercise), or Doctor_Agent (for medical issues). "
            "Do NOT answer directly; only route to the correct agent(s)."
        ),
    )

    # Specialist agents
    dietitian = AssistantAgent(
        "Dietitian_Agent",
        model_client,
        tools=[suggest_diet],
        description="Handles questions about food, nutrition, and diet plans.",
    )

    fitness_coach = AssistantAgent(
        "Fitness_Agent",
        model_client,
        tools=[suggest_exercise],
        description="Handles questions about workouts, exercise, and physical activity.",
    )

    doctor = AssistantAgent(
        "Doctor_Agent",
        model_client,
        tools=[doctor_consult],
        description="Handles medical symptoms and gives general health advice. Only respond if Triage_Nurse selects you.",
    )

    # Termination condition
    termination = TextMentionTermination("TERMINATE")

    # Team with explicit selector
    team = SelectorGroupChat(
        [triage_nurse, dietitian, fitness_coach, doctor],
        model_client=model_client,
        termination_condition=termination,
    )

    # Run example
    await Console(
        team.run_stream(task="I feel low on energy and want advice on diet")
    )


# Entry point
asyncio.run(main())
