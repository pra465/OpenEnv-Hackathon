# server/app.py
# The waiter — wires your environment to HTTP endpoints
# Mostly boilerplate, you barely need to touch this

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from models import Action, Observation, State
from server.environment import Environment

app = FastAPI(
    title="My OpenEnv Environment",
    description="An RL environment built for the Meta PyTorch Hackathon",
    version="0.1.0"
)

# Allow all origins (needed for HuggingFace Spaces)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# One environment instance per server
env = Environment()


# ─────────────────────────────────────────────────────
# REQUIRED BY OPENENV SPEC
# ─────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/reset")
def reset(task_name: str = "easy_task"):
    observation = env.reset(task_name=task_name)
    return {
        "observation": observation.dict(),
        "reward": 0.0,
        "done": False,
        "info": {}
    }


@app.post("/step")
def step(action: Action):
    if env.episode_id is None:
        raise HTTPException(
            status_code=400,
            detail="Call /reset before /step"
        )
    observation, reward, done = env.step(action)
    return {
        "observation": observation.dict(),
        "reward": reward,
        "done": done,
        "info": {}
    }


@app.get("/state")
def state():
    return env.state.dict()


# ─────────────────────────────────────────────────────
# REQUIRED BY ROUND 1 SPEC
# ─────────────────────────────────────────────────────

@app.get("/tasks")
def tasks():
    return [
        {
            "name": "easy_task",
            "difficulty": "easy",
            "description": "Easy version of the task",
            "max_steps": 3
        },
        {
            "name": "medium_task",
            "difficulty": "medium",
            "description": "Medium version of the task",
            "max_steps": 5
        },
        {
            "name": "hard_task",
            "difficulty": "hard",
            "description": "Hard version of the task",
            "max_steps": 10
        }
    ]


@app.post("/grader")
def grader():
    return {
        "score": env.get_final_score(),
        "episode_id": env.episode_id,
        "steps_taken": env.step_count
    }


@app.post("/baseline")
def baseline():
    # Placeholder — real baseline script runs separately
    return {
        "message": "Run baseline.py directly",
        "tasks": ["easy_task", "medium_task", "hard_task"]
    }