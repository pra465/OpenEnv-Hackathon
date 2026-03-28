# models.py
# Defines the shape of data in our environment
# Think of these as TypeScript interfaces

from pydantic import BaseModel
from typing import Optional, List


# What the AGENT SENDS to the environment
# "What action does the agent take?"
class Action(BaseModel):
    action_type: str            # what kind of action
    value: str                  # the actual response/decision
    reasoning: Optional[str]    # why agent made this decision
    confidence: float = 1.0     # how confident is agent (0.0 - 1.0)


# What the ENVIRONMENT SENDS back to the agent
# "What does the agent see?"
class Observation(BaseModel):
    task_name: str              # which task is being run
    input_data: str             # the main content agent needs to process
    context: Optional[str]      # any extra context
    steps_remaining: int        # how many steps left in episode
    current_score: float        # running score so far
    instructions: str           # what agent is supposed to do


# Metadata about the current episode
# "What's the status right now?"
class State(BaseModel):
    episode_id: str             # unique ID for this session
    step_count: int             # how many steps taken
    task_name: str              # which task
    max_steps: int              # maximum steps allowed
    is_complete: bool           # is episode over?


# What the grader returns after evaluating agent's action
class GraderResult(BaseModel):
    score: float                # 0.0 to 1.0
    feedback: str               # why this score was given
    is_correct: bool            # pass or fail
    partial_credits: List[str]  # what agent got right
    mistakes: List[str]         # what agent got wrong