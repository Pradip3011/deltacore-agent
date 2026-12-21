def predict_next_state(state, action):
    return {"x": -0.5, "decision": state["x"] <= -1}

def is_goal_reached(state):
    return False
