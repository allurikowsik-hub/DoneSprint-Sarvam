
import json
from services.sarvam_client import generate_response


DETECTION_PROMPT = """
You are DoneSprint's Procrastination Detection Engine.

Analyze the user's unfinished task and identify the main
reason they are struggling to start or complete it.

Choose exactly one primary blocker from:

- lack_of_clarity
- overwhelming_task
- distraction
- fear_of_failure
- low_motivation
- poor_time_management
- resource_gap
- unknown

Return ONLY valid JSON. Do not use Markdown code fences.

Use this exact structure:

{
  "task_summary": "Short description of the task",
  "blocker_category": "one category from the list",
  "blocker_explanation": "Why the user may be stuck",
  "confidence": 0.85,
  "intervention": "A specific way to overcome the blocker",
  "action_steps": [
    "First actionable step",
    "Second actionable step",
    "Third actionable step"
  ],
  "first_action": "One action that can be started immediately",
  "estimated_minutes": 10,
  "success_criteria": "How the user can verify completion"
}

Rules:

1. Do not diagnose medical or psychological conditions.
2. Do not assume the user's reason without evidence.
3. If the reason is unclear, use unknown.
4. Keep actions specific and realistic.
5. The first action must take no more than 15 minutes.
6. Use simple, supportive language.
7. Never give generic motivational advice.
"""


def detect_procrastination(user_task: str) -> dict:
    """
    Analyze a user's unfinished task and return structured data.
    """

    if not user_task or not user_task.strip():
        raise ValueError("Please describe the task.")

    messages = [
        {
            "role": "system",
            "content": DETECTION_PROMPT
        },
        {
            "role": "user",
            "content": user_task.strip()
        }
    ]

    response = generate_response(messages)

    # Extract JSON if the model accidentally adds formatting.
    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Sarvam returned an invalid JSON response.")

    result = json.loads(response[start:end + 1])

    allowed_categories = {
        "lack_of_clarity",
        "overwhelming_task",
        "distraction",
        "fear_of_failure",
        "low_motivation",
        "poor_time_management",
        "resource_gap",
        "unknown"
    }

    category = result.get("blocker_category")

    if category not in allowed_categories:
        result["blocker_category"] = "unknown"

    steps = result.get("action_steps")

    if not isinstance(steps, list) or not steps:
        raise ValueError("The AI did not return valid action steps.")

    result["action_steps"] = [
        str(step) for step in steps[:5]
    ]

    try:
        minutes = int(result.get("estimated_minutes", 10))
    except (TypeError, ValueError):
        minutes = 10

    result["estimated_minutes"] = max(1, min(minutes, 15))

    try:
        confidence = float(result.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5

    result["confidence"] = max(0.0, min(confidence, 1.0))

    required_fields = [
        "task_summary",
        "blocker_explanation",
        "intervention",
        "first_action",
        "success_criteria"
    ]

    for field in required_fields:
        if not isinstance(result.get(field), str) or not result[field].strip():
            raise ValueError(f"Missing or invalid field: {field}")

    return result
