# Patched world model v1 (blocks walls, ignores outer bounds).

def predict_next_state(state, action):
    deltas = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }
    dx, dy = deltas.get(action, (0, 0))
    nx = state["x"] + dx
    ny = state["y"] + dy
    if [nx, ny] in state["walls"]:
        nx, ny = state["x"], state["y"]
    return {
        "x": nx,
        "y": ny,
        "width": state["width"],
        "height": state["height"],
        "walls": [list(w) for w in state["walls"]],
        "goal": list(state["goal"]),
        "steps": state["steps"] + 1,
    }


def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
