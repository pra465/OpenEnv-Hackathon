# baseline.py
# Runs an AI agent against all 3 tasks
# Uses OpenAI API — judges will run this to verify your scores

import os
from client import EnvClient
from models import Action

# ─────────────────────────────────────────────────────
# SETUP
# ─────────────────────────────────────────────────────
client = EnvClient(base_url="http://localhost:7860")

try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    USE_AI = True
except Exception:
    USE_AI = False
    print("⚠️  No OpenAI key found. Using dummy agent for testing.")


# ─────────────────────────────────────────────────────
# AGENT
# ─────────────────────────────────────────────────────
def get_agent_action(observation: dict) -> Action:
    """
    Takes an observation and returns an action.
    Replace dummy logic with real AI call later.
    """
    if USE_AI:
        # Real AI agent using OpenAI
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an AI agent completing tasks. "
                               "Respond with just your answer, nothing else."
                },
                {
                    "role": "user",
                    "content": f"Task: {observation['observation']['instructions']}\n"
                               f"Input: {observation['observation']['input_data']}"
                }
            ]
        )
        answer = response.choices[0].message.content.strip()
    else:
        # Dummy agent for testing without API key
        answer = "simple_answer"

    return Action(
        action_type="answer",
        value=answer,
        reasoning="Agent reasoning here",
        confidence=0.8
    )


# ─────────────────────────────────────────────────────
# RUN BASELINE
# ─────────────────────────────────────────────────────
def run_task(task_name: str) -> float:
    print(f"\n{'─'*40}")
    print(f"Running task: {task_name}")
    print(f"{'─'*40}")

    # Reset environment
    observation = client.reset(task_name=task_name)
    print(f"Instructions: {observation['observation']['instructions']}")

    total_reward = 0.0
    step = 0

    # Run episode
    while not observation.get("done", False):
        step += 1
        action = get_agent_action(observation)
        print(f"Step {step}: Agent says → '{action.value}'")

        observation = client.step(action)
        reward = observation.get("reward", 0.0)
        total_reward += reward
        print(f"         Reward → {reward}")

        # Safety limit
        if step >= 20:
            print("Max steps reached")
            break

    # Get final grader score
    grader_result = client.grader()
    final_score = grader_result.get("score", 0.0)
    print(f"\nFinal Score: {final_score}")
    return final_score


def main():
    print("="*40)
    print("BASELINE EVALUATION")
    print("="*40)

    # Check server is running
    try:
        health = client.health()
        print(f"Server status: {health['status']}")
    except Exception:
        print("❌ Server not running!")
        print("Start it with: uvicorn server.app:app --port 7860")
        return

    # Run all 3 tasks
    tasks = ["easy_task", "medium_task", "hard_task"]
    scores = {}

    for task in tasks:
        scores[task] = run_task(task)

    # Print summary
    print(f"\n{'='*40}")
    print("BASELINE RESULTS")
    print(f"{'='*40}")
    for task, score in scores.items():
        print(f"{task:20} → {score:.2f}")

    avg = sum(scores.values()) / len(scores)
    print(f"{'─'*40}")
    print(f"{'Average Score':20} → {avg:.2f}")


if __name__ == "__main__":
    main()