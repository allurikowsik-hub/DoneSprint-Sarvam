
import json

from services.sarvam_client import generate_response


def create_sprint_plan(task: str, first_action: str) -> dict:
    if not task.strip():
        raise ValueError("Please enter a task.")

    prompt = """
You are DoneSprint's 15-Minute Focus Sprint Coach.

Create a practical plan that helps the user make progress in exactly
one 15-minute focus session.

Return ONLY valid JSON using this structure:

{
  "objective": "A clear outcome for this sprint",
  "steps": [
    "First small step",
    "Second small step",
    "Third small step"
  ],
  "distraction_rule": "One practical rule to avoid distractions",
  "success_criteria": "How the user can measure progress"
}

Rules:
- Make the objective realistic for 15 minutes.
- Prefer completing one small piece over planning the entire task.
- Use the supplied first action as the starting point when available.
- Keep steps specific and easy to follow.
- Do not give generic motivational advice.
- Use simple, supportive language.
- Return JSON only. No Markdown code fences.
"""

    user_message = f"""
User's task: {task}

Suggested first action: {first_action or "Choose the smallest useful action."}

Prepare the user's 15-minute sprint.
"""

    response = generate_response([
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_message}
    ])

    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Could not create a valid sprint plan.")

    plan = json.loads(response[start:end + 1])

    required_fields = [
        "objective",
        "steps",
        "distraction_rule",
        "success_criteria"
    ]

    for field in required_fields:
        if field not in plan:
            raise ValueError(f"Sprint plan is missing: {field}")

    if not isinstance(plan["steps"], list) or not plan["steps"]:
        raise ValueError("Sprint plan has no actionable steps.")

    plan["steps"] = [str(step) for step in plan["steps"][:5]]

    for field in ["objective", "distraction_rule", "success_criteria"]:
        if not isinstance(plan[field], str) or not plan[field].strip():
            raise ValueError(f"Invalid sprint plan field: {field}")

    return plan