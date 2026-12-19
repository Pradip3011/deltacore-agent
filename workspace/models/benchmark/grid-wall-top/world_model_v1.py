# Initial naive world model (ignores grid bounds and walls).

def predict_next_state(state, action):
    deltas = {
        "UP": (0, -1),
        "DOWN": (0, 1),
        "LEFT": (-1, 0),
        "RIGHT": (1, 0),
    }
    dx, dy = deltas.get(action, (0, 0))
    return {
        "x": state["x"] + dx,
        "y": state["y"] + dy,
        "width": state["width"],
        "height": state["height"],
        "walls": [list(w) for w in state["walls"]],
        "goal": list(state["goal"]),
        "steps": state["steps"] + 1,
    }


def is_goal_reached(state):
    return [state["x"], state["y"]] == state["goal"]
