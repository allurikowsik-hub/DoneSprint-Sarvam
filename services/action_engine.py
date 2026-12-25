
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from services.sarvam_client import generate_response


class InterviewQuestionsInput(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    level: Literal["fresher", "intermediate", "experienced"] = "fresher"
    count: int = Field(default=8, ge=3, le=15)


class ProjectReadmeInput(BaseModel):
    project_name: str = Field(min_length=2, max_length=100)
    description: str = Field(min_length=10, max_length=1000)
    tech_stack: list[str] = Field(min_length=1, max_length=15)
    features: list[str] = Field(min_length=1, max_length=20)


class StudyPlanInput(BaseModel):
    subject: str = Field(min_length=2, max_length=150)
    goal: str = Field(min_length=5, max_length=500)
    days: int = Field(default=7, ge=1, le=30)
    hours_per_day: float = Field(default=2, ge=0.5, le=8)


TOOL_SCHEMAS = {
    "generate_interview_questions": InterviewQuestionsInput,
    "create_project_readme": ProjectReadmeInput,
    "create_study_plan": StudyPlanInput,
}


def propose_action(user_request: str) -> dict:
    if not user_request or not user_request.strip():
        raise ValueError("Please describe what you want DoneSprint to do.")

    system_prompt = """
You are DoneSprint's Action Planner and Content Generator.

Choose exactly ONE approved tool:

1. generate_interview_questions
   Arguments: topic, level, count

2. create_project_readme
   Arguments: project_name, description, tech_stack, features

3. create_study_plan
   Arguments: subject, goal, days, hours_per_day

Return ONLY valid JSON in this exact structure:

{
  "tool_name": "approved tool name",
  "arguments": {},
  "explanation": "Why this action will help",
  "generated_content": "Complete Markdown output for the user"
}

Rules:
- Never invent a tool.
- Use only the three approved tools.
- Generate the complete requested content in generated_content.
- Make the content useful, clear and specific.
- Do not invent personal facts, repository URLs or credentials.
- Use reasonable defaults for missing optional information.
- Do not execute external actions.
- Return valid JSON only, without Markdown code fences.
"""

    response = generate_response([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_request.strip()}
    ])

    start = response.find("{")
    end = response.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("Could not understand the proposed action.")

    proposal = json.loads(response[start:end + 1])

    tool_name = proposal.get("tool_name")

    if tool_name not in TOOL_SCHEMAS:
        raise ValueError("This action is not approved.")

    schema = TOOL_SCHEMAS[tool_name]
    arguments = schema.parse_obj(proposal.get("arguments", {}))

    explanation = proposal.get("explanation", "")
    content = proposal.get("generated_content", "")

    if not isinstance(explanation, str) or not explanation.strip():
        explanation = "This action may help you make progress."

    if not isinstance(content, str) or not content.strip():
        raise ValueError("The AI did not generate the requested content.")

    return {
        "tool_name": tool_name,
        "arguments": arguments.dict(),
        "explanation": explanation,
        "generated_content": content.strip()
    }


def save_markdown(filename: str, content: str) -> str:
    output_dir = Path("generated")
    output_dir.mkdir(exist_ok=True)

    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", filename)
    safe_name = safe_name.strip("_") or "output"

    file_path = output_dir / f"{safe_name}.md"

    counter = 2
    while file_path.exists():
        file_path = output_dir / f"{safe_name}_{counter}.md"
        counter += 1

    file_path.write_text(content, encoding="utf-8")

    return str(file_path)


def execute_action(proposal: dict) -> dict:
    tool_name = proposal.get("tool_name")

    if tool_name not in TOOL_SCHEMAS:
        raise ValueError("This action is not approved.")

    schema = TOOL_SCHEMAS[tool_name]
    arguments = schema.parse_obj(proposal.get("arguments", {}))

    content = proposal.get("generated_content")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("There is no generated content to save.")

    if tool_name == "generate_interview_questions":
        filename = "interview_questions"

    elif tool_name == "create_project_readme":
        filename = f"readme_{arguments.project_name}"

    elif tool_name == "create_study_plan":
        filename = f"study_plan_{arguments.subject}"

    else:
        raise ValueError("Unsupported action.")

    saved_path = save_markdown(filename, content)

    return {
        "status": "success",
        "message": "Your output has been saved.",
        "file_path": saved_path,
        "content": content
    }