def predict_next_state(state, action):
    return {**state, "has_next": state["page"] <= state["last_page"]}

def is_goal_reached(state):
    return not state["has_next"]
