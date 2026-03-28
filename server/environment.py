# server/environment.py
# The core logic of your environment
# This is your KITCHEN — all the real work happens here

import uuid
from typing import Tuple
from models import Action, Observation, State, GraderResult


# ─────────────────────────────────────────────────────
# PLACEHOLDER TASKS
# Replace these with your real tasks later
# ─────────────────────────────────────────────────────

TASKS = {
    "easy_task": {
        "input": "This is an easy task. Agent must do something simple.",
        "correct_answer": "simple_answer",
        "max_steps": 3,
        "instructions": "Read the input and provide a simple answer."
    },
    "medium_task": {
        "input": "This is a medium task. Agent must reason carefully.",
        "correct_answer": "medium_answer",
        "max_steps": 5,
        "instructions": "Read the input and reason step by step."
    },
    "hard_task": {
        "input": "This is a hard task. Agent must think deeply.",
        "correct_answer": "hard_answer",
        "max_steps": 10,
        "instructions": "Read the input carefully and provide a detailed answer."
    }
}


class Environment:

    def __init__(self):
        self.episode_id = None
        self.step_count = 0
        self.task_name = None
        self.task_data = None
        self.current_score = 0.0
        self.is_complete = False

    # ─────────────────────────────────────────────────
    # RESET — Start a fresh episode
    # ─────────────────────────────────────────────────
    def reset(self, task_name: str = "easy_task") -> Observation:
        # Pick the task
        self.task_name = task_name
        self.task_data = TASKS.get(task_name, TASKS["easy_task"])

        # Reset episode state
        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.current_score = 0.0
        self.is_complete = False

        # Return what agent sees at the start
        return Observation(
            task_name=self.task_name,
            input_data=self.task_data["input"],
            context=None,
            steps_remaining=self.task_data["max_steps"],
            current_score=0.0,
            instructions=self.task_data["instructions"]
        )

    # ─────────────────────────────────────────────────
    # STEP — Agent takes an action
    # ─────────────────────────────────────────────────
    def step(self, action: Action) -> Tuple[Observation, float, bool]:
        self.step_count += 1

        # Grade the action
        grader_result = self._grade(action)

        # Update running score
        self.current_score += grader_result.score

        # Check if episode is over
        steps_remaining = self.task_data["max_steps"] - self.step_count
        self.is_complete = steps_remaining <= 0 or grader_result.is_correct

        # Build new observation
        observation = Observation(
            task_name=self.task_name,
            input_data=self.task_data["input"],
            context=grader_result.feedback,
            steps_remaining=max(steps_remaining, 0),
            current_score=self.current_score,
            instructions=self.task_data["instructions"]
        )

        return observation, grader_result.score, self.is_complete

    # ─────────────────────────────────────────────────
    # STATE — Return episode metadata
    # ─────────────────────────────────────────────────
    @property
    def state(self) -> State:
        return State(
            episode_id=self.episode_id or "not_started",
            step_count=self.step_count,
            task_name=self.task_name or "none",
            max_steps=self.task_data["max_steps"] if self.task_data else 0,
            is_complete=self.is_complete
        )

    # ─────────────────────────────────────────────────
    # GRADER — Score the agent's action
    # Replace this logic with your real grading later
    # ─────────────────────────────────────────────────
    def _grade(self, action: Action) -> GraderResult:
        correct = self.task_data["correct_answer"]
        agent_answer = action.value.strip().lower()

        # Perfect match
        if agent_answer == correct:
            return GraderResult(
                score=1.0,
                feedback="Perfect answer!",
                is_correct=True,
                partial_credits=["Exact match"],
                mistakes=[]
            )

        # Partial match — answer contains correct keyword
        elif correct in agent_answer:
            return GraderResult(
                score=0.5,
                feedback="Partially correct. Contains right idea.",
                is_correct=False,
                partial_credits=["Contains correct keyword"],
                mistakes=["Not precise enough"]
            )

        # Wrong answer
        else:
            return GraderResult(
                score=0.0,
                feedback=f"Incorrect. Expected: {correct}",
                is_correct=False,
                partial_credits=[],
                mistakes=["Wrong answer"]
            )

    # ─────────────────────────────────────────────────
    # FINAL SCORE — Called at end of episode
    # ─────────────────────────────────────────────────
    def get_final_score(self) -> float:
        if self.step_count == 0:
            return 0.0
        return round(self.current_score / self.step_count, 2)