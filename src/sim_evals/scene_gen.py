import json
import os

from openai import OpenAI

VALID_SHAPES = {"cube", "sphere", "cylinder", "cone", "capsule"}
SIZE_DIMS = {"cube": 3, "sphere": 1, "cylinder": 2, "cone": 2, "capsule": 2}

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

Table dimensions: 0.6m x 0.6m. The safe placement area is 30cm x 30cm centered on the table.

Each object must have:
- name: unique snake_case identifier
- shape: one of [cube, sphere, cylinder, cone, capsule]
- size: [x, y, z] for cube, [radius, height] for cylinder/cone/capsule, [radius] for sphere. Units in meters (typical object ~0.03-0.1m). Never exceed 0.12m per dimension.
- color: [r, g, b] floats 0-1
- position: [x, y] relative to table center. x range: [-0.15, 0.15], y range: [-0.15, 0.15]. Objects will be placed on the table surface automatically.

SPACING RULES:
- Place at most 5 objects on the table.
- Each object must be at least 8cm (center-to-center) from every other object.
- Ensure no two objects share the same position.

Output ONLY valid JSON, no explanation."""


def validate_objects(objects: list[dict]) -> list[dict]:
    """Validate and sanitize LLM-generated object descriptions."""
    valid = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue

        # Validate shape
        shape = obj.get("shape", "cube")
        if shape not in VALID_SHAPES:
            print(f"Warning: unknown shape '{shape}' for '{obj.get('name', '?')}', defaulting to cube")
            shape = "cube"
            obj["shape"] = shape

        # Validate size
        required_dims = SIZE_DIMS[shape]
        size = obj.get("size", [])
        if not isinstance(size, list):
            size = [size] if isinstance(size, (int, float)) else []
        defaults = [0.04] * required_dims
        while len(size) < required_dims:
            size.append(defaults[len(size)])
        obj["size"] = [max(0.02, min(0.12, float(s))) for s in size[:required_dims]]

        # Validate color
        color = obj.get("color", [0.5, 0.5, 0.5])
        if not isinstance(color, list):
            color = [0.5, 0.5, 0.5]
        while len(color) < 3:
            color.append(0.5)
        obj["color"] = [max(0.0, min(1.0, float(c))) for c in color[:3]]

        # Validate position
        pos = obj.get("position", [0.0, 0.0])
        if not isinstance(pos, list):
            pos = [0.0, 0.0]
        while len(pos) < 2:
            pos.append(0.0)
        obj["position"] = [float(pos[0]), float(pos[1])]

        # Ensure name exists
        if "name" not in obj or not isinstance(obj["name"], str):
            obj["name"] = f"object_{len(valid)}"

        valid.append(obj)
    return valid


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
        model=os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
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

    objects = validate_objects(objects)
    return robot_name, objects
