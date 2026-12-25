
from services.action_engine import propose_action, execute_action

request = "I have a Python developer interview. Create interview questions for a fresher."

print("\n1. Asking Sarvam to propose an action...\n")

proposal = propose_action(request)

print("PROPOSED ACTION:")
print(proposal)

print("\n2. Review the proposal above.")
approval = input("\nDo you approve this action? (yes/no): ").strip().lower()

if approval == "yes":
    print("\n3. Executing approved action...\n")

    result = execute_action(proposal)

    print("RESULT:", result["message"])
    print("SAVED FILE:", result["file_path"])
else:
    print("\nAction cancelled. Nothing was generated.")
