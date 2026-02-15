import json
import os

from openai import OpenAI

SYSTEM_PROMPT = """You are a scene generator for a robot manipulation simulator.
Given a task description, output a JSON object with two fields:

1. "robot": one of [franka, ur10, kinova_7dof, kinova_6dof, kinova_gen3, sawyer]. Pick the most appropriate robot for the task.
   - franka: 7-DOF arm with parallel-jaw gripper, good general-purpose manipulator
   - ur10: 6-DOF industrial arm, no gripper
   - kinova_7dof: 7-DOF arm with 3-finger gripper
   - kinova_6dof: 6-DOF arm with 3-finger gripper
   - kinova_gen3: 7-DOF arm, no gripper
   - sawyer: 7-DOF arm, no gripper
   If the user specifies a robot, use that one. Otherwise default to "franka".

2. "objects": a JSON array of objects to place on a table.

Each object must have:
- name: unique snake_case identifier
- shape: one of [cube, sphere, cylinder, cone, capsule]
- size: [x, y, z] for cube, [radius, height] for cylinder/cone/capsule, [radius] for sphere. Units in meters (typical object ~0.03-0.1m)
- color: [r, g, b] floats 0-1
- position: [x, y] relative to table center. x range: [-0.15, 0.15], y range: [-0.15, 0.15]. Objects will be placed on the table surface automatically.

Output ONLY valid JSON, no explanation."""


def parse_prompt(prompt: str) -> tuple[str, list[dict]]:
    """Parse a task prompt into a robot name and list of scene objects.

    Returns:
        (robot_name, objects_list) where robot_name is a key in ROBOT_REGISTRY.
    """
    client = OpenAI(
        api_key=os.environ.get("GEMINI_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    response = client.chat.completions.create(
        model="gemini-3-flash-preview",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    result = json.loads(response.choices[0].message.content)

    # Extract robot name (default to "franka")
    robot_name = "franka"
    if isinstance(result, dict):
        robot_name = result.get("robot", "franka")
        objects = result.get("objects", [])
        # Fallback: if no "objects" key, look for the first list value
        if not objects:
            for v in result.values():
                if isinstance(v, list):
                    objects = v
                    break
    else:
        objects = result

    return robot_name, objects
