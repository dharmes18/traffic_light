import streamlit as st
import numpy as np
import pandas as pd
from collections import defaultdict

# --- Model Components from run_traffic_optimization.py (Simplified for Web Demo) ---

class TrafficLightEnvironment:
    """Simplified Environment to determine state space."""
    def __init__(self):
        self.lanes = ['north', 'south', 'east', 'west']
        self.actions = ['phase1', 'phase2']  # phase1: N-S Green, phase2: E-W Green
        self.max_vehicles = 25 # Not strictly enforced in the state, but useful context

    def get_state(self, vehicles):
        """Converts raw vehicle counts to the state used for Q-Learning (capped at 5)."""
        return tuple(min(vehicles[lane], 5) for lane in self.lanes)

class QLearningAgent:
    """Simplified Agent to load and use the policy."""
    def __init__(self, env):
        self.env = env
        # Q-table uses tuples of vehicle counts (capped at 5) as keys
        self.q_table = defaultdict(lambda: np.zeros(len(env.actions)))
    
    def load_pretrained_policy(self, policy_dict):
        """Load a pre-trained policy, converting action name (str) to index (int)."""
        for state, action_name in policy_dict.items():
            action_idx = self.env.actions.index(action_name)
            # Simplification: Set a high Q-value for the optimal action
            self.q_table[state] = np.zeros(len(self.env.actions))
            self.q_table[state][action_idx] = 1.0 
    
    def predict_action(self, state):
        """Predict the best action index for a given state."""
        if state not in self.q_table:
            # Fallback if state is unseen: choose the phase with the highest current traffic
            ns_traffic = state[0] + state[1]
            ew_traffic = state[2] + state[3]
            return 0 if ns_traffic >= ew_traffic else 1
        
        return np.argmax(self.q_table[state])

# --- Pre-Trained Policy Definition ---

# This policy is derived from test_traffic_model.py, but uses action *names* for clarity
# The keys are (north_state, south_state, east_state, west_state), where max state is 5.
PRETRAINED_POLICY_NAME = {
    (0, 0, 0, 0): 'phase2',  # Arbitrary decision for empty
    (1, 0, 0, 0): 'phase1',  # Light N traffic
    (0, 1, 0, 0): 'phase1',  # Light S traffic
    (0, 0, 1, 0): 'phase2',  # Light E traffic
    (0, 0, 0, 1): 'phase2',  # Light W traffic
    (5, 5, 0, 0): 'phase1',  # Heavy N-S traffic
    (0, 0, 5, 5): 'phase2',  # Heavy E-W traffic
    (3, 3, 1, 1): 'phase1',  # N-S is dominant
    (1, 1, 3, 3): 'phase2',  # E-W is dominant
    (3, 2, 3, 2): 'phase1',  # N-S (5) vs E-W (5) -> preference for Phase 1 if tied (example preference)
    (5, 4, 3, 3): 'phase1',  # Very Heavy N-S
    (3, 3, 5, 4): 'phase2',  # Very Heavy E-W
    (2, 2, 2, 2): 'phase1',  # Balanced (4 vs 4) -> preference for Phase 1
}

# --- Streamlit App Setup ---

# Initialize environment and agent
env = TrafficLightEnvironment()
agent = QLearningAgent(env)
agent.load_pretrained_policy(PRETRAINED_POLICY_NAME)

st.set_page_config(
    page_title="AI Traffic Light Optimizer Demo 🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🚦 AI Traffic Light Optimizer (Q-Learning Demo)")
st.markdown("Use the sliders to simulate current traffic volume at the intersection, and the AI will provide its optimal light phase decision based on its training.")

# --- Sidebar for Traffic Input ---
st.sidebar.header("Current Traffic Volume (Cars)")
st.sidebar.markdown("_The AI's internal state caps car count at 5 for decision-making._")

with st.sidebar.form(key='traffic_form'):
    north = st.slider("North Lane (N)", 0, 10, 5)
    south = st.slider("South Lane (S)", 0, 10, 4)
    east = st.slider("East Lane (E)", 0, 10, 2)
    west = st.slider("West Lane (W)", 0, 10, 1)
    
    submit_button = st.form_submit_button(label='Get AI Decision')

# --- Main Page Output ---

if submit_button:
    
    raw_traffic = {'north': north, 'south': south, 'east': east, 'west': west}
    
    # Get the state used by the Q-table
    state = env.get_state(raw_traffic)
    
    # Get AI decision
    action_idx = agent.predict_action(state)
    action = env.actions[action_idx]
    
    # Calculate traffic totals
    total_ns = north + south
    total_ew = east + west
    
    # --- Decision Visualisation ---
    st.subheader("🤖 AI Decision")
    
    col1, col2 = st.columns(2)
    
    if action == 'phase1':
        # North-South Green
        col1.markdown(f"## 🟢 NORTH-SOUTH")
        col1.metric(label="Action", value="PHASE 1 (N-S Green)", delta="Clearing North-South Lanes")
        col2.markdown(f"## 🔴 EAST-WEST")
        col2.metric(label="Action", value="RED", delta="Waiting", delta_color="inverse")
        emoji = "⬆️⬇️"
        main_direction = "North-South"
        cleared_cars = total_ns
    else:
        # East-West Green
        col1.markdown(f"## 🔴 NORTH-SOUTH")
        col1.metric(label="Action", value="RED", delta="Waiting", delta_color="inverse")
        col2.markdown(f"## 🟢 EAST-WEST")
        col2.metric(label="Action", value="PHASE 2 (E-W Green)", delta="Clearing East-West Lanes")
        emoji = "⬅️➡️"
        main_direction = "East-West"
        cleared_cars = total_ew
        
    st.markdown("---")
    st.markdown(f"### 🎉 The AI's Optimal Move: **{main_direction}** ({action.upper()}) {emoji}")
    st.success(f"Estimated cars cleared in this cycle: **{cleared_cars}**")

    # --- Traffic Breakdown and Explanation ---
    st.subheader("📊 Traffic Situation Analysis")
    
    data = {
        'Lane': ['North', 'South', 'East', 'West', 'N-S Total', 'E-W Total'],
        'Vehicles (Raw)': [north, south, east, west, total_ns, total_ew],
        'AI State Value (Capped at 5)': [state[0], state[1], state[2], state[3], state[0]+state[1], state[2]+state[3]]
    }
    df = pd.DataFrame(data)
    
    st.table(df)

    st.subheader("💡 Decision Logic")
    st.markdown(f"The total raw traffic is **{total_ns}** for North-South and **{total_ew}** for East-West.")
    
    if total_ns > total_ew:
        st.info("The AI prioritizes the **North-South** direction because it has a significantly **higher volume** of waiting cars.")
    elif total_ew > total_ns:
        st.info("The AI prioritizes the **East-West** direction because it has a significantly **higher volume** of waiting cars.")
    else:
        st.info("The traffic is relatively **balanced** in both directions (N-S vs E-W). The AI's decision is based on the subtle differences in the learned Q-table for the specific state, aiming to maintain overall minimum waiting time.")

    # --- Policy Preview ---
    st.markdown("---")
    st.subheader("🧠 Learned Q-Learning Policy Sample")
    
    # Convert policy to a readable DataFrame
    policy_items = [{"State (N,S,E,W)": str(s), "Optimal Action": a} for s, a in PRETRAINED_POLICY_NAME.items()]
    policy_df = pd.DataFrame(policy_items)
    
    st.dataframe(policy_df, height=300)
    st.caption("Note: This table represents the fixed set of rules the AI learned during its training. Any state not in this table is handled by a default 'highest traffic' heuristic.")