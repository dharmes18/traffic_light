import numpy as np
import pandas as pd
import random
from collections import defaultdict

print("🧪 TRAFFIC AI MODEL TESTING INTERFACE")
print("=" * 50)

# Load your trained model components
class TrafficLightEnvironment:
    def __init__(self, traffic_data=None, use_real_data=True, max_vehicles=25):
        self.use_real_data = use_real_data
        self.traffic_data = traffic_data
        self.max_vehicles = max_vehicles
        self.lanes = ['north', 'south', 'east', 'west']
        self.actions = ['phase1', 'phase2']
        
        if use_real_data and traffic_data is not None:
            self.current_data_index = 0
            self.data_length = len(traffic_data)
        
        self.reset()
    
    def reset(self):
        self.vehicles = {lane: 0 for lane in self.lanes}
        self.waiting_times = {lane: 0 for lane in self.lanes}
        self.total_waiting_time = 0
        self.time_step = 0
        return self.get_state()
    
    def get_state(self):
        return tuple(min(self.vehicles[lane], 5) for lane in self.lanes)
    
    def set_traffic_manually(self, north=0, south=0, east=0, west=0):
        """MANUALLY SET TRAFFIC FOR TESTING"""
        self.vehicles = {
            'north': min(north, self.max_vehicles),
            'south': min(south, self.max_vehicles), 
            'east': min(east, self.max_vehicles),
            'west': min(west, self.max_vehicles)
        }
        return self.get_state()

class QLearningAgent:
    def __init__(self, env):
        self.env = env
        self.q_table = defaultdict(lambda: np.zeros(len(env.actions)))
    
    def load_pretrained_policy(self, policy_dict):
        """Load a pre-trained policy"""
        for state, action_idx in policy_dict.items():
            self.q_table[state] = np.zeros(len(self.env.actions))
            self.q_table[state][action_idx] = 1.0  # Set optimal action
    
    def predict_action(self, state):
        """Predict the best action for a given state"""
        return np.argmax(self.q_table[state])
    
    def get_optimal_policy(self):
        policy = {}
        for state in self.q_table:
            policy[state] = self.env.actions[np.argmax(self.q_table[state])]
        return policy

# Create environment and agent
env = TrafficLightEnvironment()
agent = QLearningAgent(env)

# Load your trained policy (from your previous results)
# Based on your output, these are the learned rules:
PRETRAINED_POLICY = {
    (0, 0, 0, 0): 1,  # phase2
    (0, 0, 1, 0): 1,  # phase2  
    (0, 0, 2, 0): 1,  # phase2
    (1, 0, 0, 0): 0,  # phase1
    (0, 1, 0, 0): 0,  # phase1
    (2, 0, 0, 0): 0,  # phase1
    (0, 0, 0, 1): 1,  # phase2
    (0, 0, 0, 2): 1,  # phase2
    (3, 2, 0, 0): 0,  # phase1 (more north-south traffic)
    (0, 0, 4, 3): 1,  # phase2 (more east-west traffic)
    (2, 1, 3, 2): 1,  # phase2 (slightly more east-west)
    (4, 3, 1, 1): 0,  # phase1 (clearly more north-south)
}

agent.load_pretrained_policy(PRETRAINED_POLICY)

def test_single_scenario():
    """Test the model with a single traffic scenario"""
    print("\n🚦 SINGLE SCENARIO TEST")
    print("-" * 30)
    
    # Get user input
    print("Enter current traffic situation:")
    north = int(input("North lane cars (0-10): ") or 0)
    south = int(input("South lane cars (0-10): ") or 0)
    east = int(input("East lane cars (0-10): ") or 0)
    west = int(input("West lane cars (0-10): ") or 0)
    
    # Set the traffic
    state = env.set_traffic_manually(north, south, east, west)
    
    # Get AI decision
    action_idx = agent.predict_action(state)
    action = env.actions[action_idx]
    
    # Display results
    print(f"\n📊 TRAFFIC SITUATION:")
    print(f"   North: {north} cars | South: {south} cars")
    print(f"   East:  {east} cars | West:  {west} cars")
    print(f"   State: {state}")
    
    print(f"\n🤖 AI DECISION:")
    if action == 'phase1':
        print(f"   🟢 NORTH-SOUTH: GREEN LIGHT")
        print(f"   🔴 EAST-WEST: RED LIGHT")
        print(f"   Letting {north + south} cars from North/South move")
    else:
        print(f"   🔴 NORTH-SOUTH: RED LIGHT") 
        print(f"   🟢 EAST-WEST: GREEN LIGHT")
        print(f"   Letting {east + west} cars from East/West move")
    
    # Explain the decision
    total_ns = north + south
    total_ew = east + west
    
    print(f"\n💡 DECISION EXPLANATION:")
    print(f"   North-South total: {total_ns} cars")
    print(f"   East-West total: {total_ew} cars")
    
    if total_ns > total_ew:
        print(f"   → More traffic in North-South direction")
    elif total_ew > total_ns:
        print(f"   → More traffic in East-West direction") 
    else:
        print(f"   → Equal traffic, using learned preference")
    
    return action, state

def test_multiple_scenarios():
    """Test multiple predefined scenarios"""
    print("\n📋 PREDEFINED TEST SCENARIOS")
    print("-" * 35)
    
    test_cases = [
        # (north, south, east, west, description)
        (5, 3, 1, 0, "Morning Rush - Heavy North-South"),
        (1, 2, 6, 4, "Evening Rush - Heavy East-West"), 
        (0, 0, 0, 0, "Empty Intersection"),
        (2, 2, 2, 2, "Balanced Traffic"),
        (8, 4, 1, 1, "Very Heavy North-South"),
        (1, 0, 7, 3, "Very Heavy East-West"),
        (3, 1, 3, 0, "Tie - Slight North-South bias"),
        (0, 2, 2, 3, "Tie - Slight East-West bias")
    ]
    
    results = []
    
    for north, south, east, west, description in test_cases:
        state = env.set_traffic_manually(north, south, east, west)
        action_idx = agent.predict_action(state)
        action = env.actions[action_idx]
        
        results.append({
            'scenario': description,
            'traffic': f"N:{north} S:{south} E:{east} W:{west}",
            'decision': action,
            'state': state
        })
        
        # Print result
        arrow = "⬅️" if action == 'phase1' else "➡️"
        print(f"{arrow} {description}")
        print(f"   Traffic: {north}-{south}-{east}-{west} → {action.upper()}")
    
    return results

def compare_with_traditional():
    """Compare AI vs Traditional fixed-time controller"""
    print("\n⚖️ AI vs TRADITIONAL COMPARISON")
    print("-" * 35)
    
    scenarios = [
        ("Rush Hour Peak", (8, 6, 2, 1)),
        ("Evening Traffic", (2, 1, 7, 5)),
        ("Balanced", (3, 3, 3, 3)),
        ("Light Traffic", (1, 0, 2, 1))
    ]
    
    print("Scenario           | AI Decision | Traditional | Better?")
    print("-------------------|-------------|-------------|---------")
    
    for name, traffic in scenarios:
        north, south, east, west = traffic
        state = env.set_traffic_manually(north, south, east, west)
        
        # AI decision
        ai_action = agent.predict_action(state)
        ai_phase = "N-S" if ai_action == 0 else "E-W"
        
        # Traditional (alternates every cycle)
        traditional_phase = "N-S" if (sum(traffic) % 2 == 0) else "E-W"
        
        # Which is better?
        total_ns = north + south
        total_ew = east + west
        
        if total_ns > total_ew:
            better_phase = "N-S"
        elif total_ew > total_ns:
            better_phase = "E-W"
        else:
            better_phase = "Equal"
        
        ai_correct = "✅" if ai_phase == better_phase else "❌"
        traditional_correct = "✅" if traditional_phase == better_phase else "❌"
        
        print(f"{name:18} | {ai_phase:^11} | {traditional_phase:^11} | AI:{ai_correct} Trad:{traditional_correct}")

def interactive_demo():
    """Interactive demo where you can try multiple scenarios"""
    print("\n🎮 INTERACTIVE DEMO MODE")
    print("-" * 25)
    print("Keep testing different scenarios (type 'quit' to exit)")
    
    while True:
        print("\n" + "="*40)
        try:
            north = input("\nNorth cars (0-10) or 'quit': ")
            if north.lower() == 'quit':
                break
            north = int(north) if north else 0
            
            south = int(input("South cars (0-10): ") or 0)
            east = int(input("East cars (0-10): ") or 0) 
            west = int(input("West cars (0-10): ") or 0)
            
            # Validate inputs
            if any(x < 0 or x > 10 for x in [north, south, east, west]):
                print("❌ Please enter numbers between 0-10")
                continue
                
            state = env.set_traffic_manually(north, south, east, west)
            action_idx = agent.predict_action(state)
            action = env.actions[action_idx]
            
            # Visual display
            print(f"\n🎯 RESULT:")
            if action == 'phase1':
                print("   🟢 🟢 🟢  NORTH-SOUTH GREEN  🟢 🟢 🟢")
                print("   🔴 🔴 🔴   EAST-WEST RED    🔴 🔴 🔴")
            else:
                print("   🔴 🔴 🔴  NORTH-SOUTH RED   🔴 🔴 🔴")
                print("   🟢 🟢 🟢   EAST-WEST GREEN  🟢 🟢 🟢")
                
            print(f"\n📊 Cars moving: {north + south if action == 'phase1' else east + west}")
            
        except ValueError:
            print("❌ Please enter valid numbers")
        except KeyboardInterrupt:
            print("\n👋 Demo ended")
            break

def main():
    """Main testing interface"""
    print("Choose testing mode:")
    print("1. Single Scenario Test")
    print("2. Multiple Predefined Tests") 
    print("3. AI vs Traditional Comparison")
    print("4. Interactive Demo")
    print("5. Run All Tests")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    if choice == '1':
        test_single_scenario()
    elif choice == '2':
        test_multiple_scenarios()
    elif choice == '3':
        compare_with_traditional()
    elif choice == '4':
        interactive_demo()
    elif choice == '5':
        test_single_scenario()
        test_multiple_scenarios() 
        compare_with_traditional()
        interactive_demo()
    else:
        print("Running all tests...")
        test_single_scenario()
        test_multiple_scenarios()
        compare_with_traditional()
        interactive_demo()

if __name__ == "__main__":
    main()