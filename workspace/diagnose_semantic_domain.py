
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

from app.world_model.semantic_normalizer import (
    semantic_identity,
    state_in_domain,
)


def model(expression):
    return f"""
def predict_next_state(state, action):
    return {{**state, 'has_next': {expression}}}

def is_goal_reached(state):
    return not state['has_next']
"""


def main():
    h1 = model(
        "state['last_page'] != state['page'] "
        "or state['per_page'] == 1"
    )

    h2 = model(
        "state['last_page'] != state['page'] "
        "or state['per_page'] <= 1"
    )

    domain = {
        "page": "finite_number",
        "last_page": "finite_number",
        "per_page": "finite_number",
        "has_next": "bool",
    }

    print("===== SEMANTIC IDENTITY =====")

    a = semantic_identity(h1, domain)
    b = semantic_identity(h2, domain)

    print("H1:", a.fingerprint)
    print("H2:", b.fingerprint)
    print("Equivalent:", a.fingerprint == b.fingerprint)

    print("\n===== DOMAIN VALIDATION =====")

    for value in [-1, 0, 0.5, 1, 2, 100]:
        accepted = state_in_domain(
            {"per_page": value},
            {"per_page": "finite_number"},
        )

        print(f"Value={value}: accepted={accepted}")

    print("\n===== POSITIVE INTEGER SUPPORT =====")

    try:
        result = state_in_domain(
            {"per_page": 1},
            {"per_page": "positive_integer"},
        )
        print("Supported:", result)

    except ValueError as exc:
        print("Supported: False")
        print("Reason:", str(exc))

    print("\n===== DIAGNOSTIC COMPLETE =====")
    print("Core modifications: 0")
    print("External API calls: 0")


if __name__ == "__main__":
    main()
