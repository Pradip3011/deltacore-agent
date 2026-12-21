def predict_next_state(state, action):
    deltas = {
        "UP": (1, 0),
        "DOWN": (-1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1),
    }
    dx, dy = deltas.get(action, (0, 0))
    nx = state["x"] + dx
    ny = state["y"] + dy
    
    if nx < 0 or nx >= state["height"] or ny < 0 or ny >= state["width"] or [nx, ny] in state["walls"]:
        nx = state["x"]
        ny = state["y"]
        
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