# client.py
# How your agent talks to the environment
# This is what your baseline script imports

import requests
from models import Action, Observation, State


class EnvClient:

    def __init__(self, base_url: str = "http://localhost:7860"):
        self.base_url = base_url.rstrip("/")

    def health(self) -> dict:
        response = requests.get(f"{self.base_url}/health")
        return response.json()

    def reset(self, task_name: str = "easy_task") -> dict:
        response = requests.post(
            f"{self.base_url}/reset",
            params={"task_name": task_name}
        )
        return response.json()

    def step(self, action: Action) -> dict:
        response = requests.post(
            f"{self.base_url}/step",
            json=action.dict()
        )
        return response.json()

    def state(self) -> dict:
        response = requests.get(f"{self.base_url}/state")
        return response.json()

    def tasks(self) -> dict:
        response = requests.get(f"{self.base_url}/tasks")
        return response.json()

    def grader(self) -> dict:
        response = requests.post(f"{self.base_url}/grader")
        return response.json()