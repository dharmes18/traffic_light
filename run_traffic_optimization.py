import numpy as np
import matplotlib.pyplot as plt
import random
import pandas as pd
from collections import defaultdict

print("🚦 Traffic Light Optimization System Starting...")
print("📊 Loading your traffic dataset...")

# Load your dataset
try:
    traffic_df = pd.read_csv('my_traffic_data.csv')
    print(f"✅ Dataset loaded successfully: {traffic_df.shape[0]} rows, {traffic_df.shape[1]} columns")
    print(f"📅 Data range: {traffic_df['day'].nunique()} days, {traffic_df['hour'].nunique()} hours per day")
except:
    print("❌ Dataset not found. Creating a new one...")
    # Create dataset if not found
    hours = list(range(24)) * 7
    days = [f'Day_{i+1}' for i in range(7) for _ in range(24)]
    
    data = {
        'day': days,
        'hour': hours,
        'north': [max(0, int(pattern + np.random.randint(-3, 4))) 
                 for pattern in [8,6,4,2,1,3,15,35,45,40,35,30,25,22,28,35,42,48,40,32,25,18,12,9]*7],
        'south': [max(0, int(pattern + np.random.randint(-3, 4))) 
                 for pattern in [9,7,5,3,2,4,18,38,48,42,38,32,28,25,30,38,45,52,42,35,28,20,14,10]*7],
        'east': [max(0, int(pattern + np.random.randint(-3, 4))) 
                for pattern in [7,5,3,1,1,2,12,25,35,30,25,22,18,15,20,25,32,38,30,24,18,12,9,7]*7],
        'west': [max(0, int(pattern + np.random.randint(-3, 4))) 
                for pattern in [8,6,4,2,1,3,14,28,38,32,28,24,20,17,22,28,35,42,32,26,20,14,10,8]*7]
    }
    
    traffic_df = pd.DataFrame(data)
    traffic_df.to_csv('my_traffic_data.csv', index=False)
    print("✅ New dataset created: 'my_traffic_data.csv'")

print("\n📈 Dataset Summary:")
print(traffic_df.describe())

class TrafficLightEnvironment:
    def __init__(self, traffic_data=None, use_real_data=True, max_vehicles=25):
        self.use_real_data = use_real_data
        self.traffic_data = traffic_data
        self.max_vehicles = max_vehicles
        self.lanes = ['north', 'south', 'east', 'west']
        self.actions = ['phase1', 'phase2']  # Two traffic light phases
        
        if use_real_data and traffic_data is not None:
            self.current_data_index = 0
            self.data_length = len(traffic_data)
        
        self.reset()
    
    def reset(self):
        self.vehicles = {lane: 0 for lane in self.lanes}
        self.waiting_times = {lane: 0 for lane in self.lanes}
        self.total_waiting_time = 0
        self.time_step = 0
        
        if self.use_real_data and self.traffic_data is not None:
            self.current_data_index = 0
        
        return self.get_state()
    
    def get_state(self):
        return tuple(min(self.vehicles[lane], 5) for lane in self.lanes)  # Cap at 5 for state space
    
    def _generate_vehicles_real_data(self):
        if self.traffic_data is None or self.current_data_index >= self.data_length:
            self.current_data_index = 0  # Loop back to start
        
        current_data = self.traffic_data.iloc[self.current_data_index]
        
        for lane in self.lanes:
            if lane in current_data:
                hourly_vehicles = current_data[lane]
                probability = min(hourly_vehicles / 60.0, 0.8)
                
                if random.random() < probability and self.vehicles[lane] < self.max_vehicles:
                    self.vehicles[lane] += 1
        
        self.current_data_index += 1
    
    def _generate_vehicles_synthetic(self):
        for lane in self.lanes:
            if random.random() < 0.2 and self.vehicles[lane] < self.max_vehicles:
                self.vehicles[lane] += 1
    
    def _generate_vehicles(self):
        if self.use_real_data:
            self._generate_vehicles_real_data()
        else:
            self._generate_vehicles_synthetic()
    
    def step(self, action):
        self._generate_vehicles()
        
        # Process vehicles based on traffic light phase
        if action == 'phase1':
            # Green for north-south
            if self.vehicles['north'] > 0:
                self.vehicles['north'] -= 1
            if self.vehicles['south'] > 0:
                self.vehicles['south'] -= 1
        else:  # phase2
            # Green for east-west
            if self.vehicles['east'] > 0:
                self.vehicles['east'] -= 1
            if self.vehicles['west'] > 0:
                self.vehicles['west'] -= 1
        
        total_vehicles_waiting = sum(self.vehicles.values())
        reward = -total_vehicles_waiting  # Penalize waiting vehicles
        
        self.time_step += 1
        done = self.time_step >= 500  # Shorter episodes for faster training
        
        return self.get_state(), reward, done, {}
    
    def get_current_traffic_info(self):
        return {lane: self.vehicles[lane] for lane in self.lanes}

class QLearningAgent:
    def __init__(self, env, learning_rate=0.1, discount_factor=0.9, exploration_rate=1.0, 
                 exploration_decay=0.995, min_exploration_rate=0.01):
        self.env = env
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.exploration_rate = exploration_rate
        self.exploration_decay = exploration_decay
        self.min_exploration_rate = min_exploration_rate
        
        self.q_table = defaultdict(lambda: np.zeros(len(env.actions)))
        self.rewards = []
        self.avg_waiting_times = []
    
    def choose_action(self, state):
        if random.random() < self.exploration_rate:
            return random.choice(range(len(self.env.actions)))
        else:
            return np.argmax(self.q_table[state])
    
    def update_q_table(self, state, action, reward, next_state):
        current_q = self.q_table[state][action]
        max_next_q = np.max(self.q_table[next_state])
        
        new_q = current_q + self.learning_rate * (
            reward + self.discount_factor * max_next_q - current_q
        )
        
        self.q_table[state][action] = new_q
    
    def train(self, episodes=500):
        print(f"\n🎯 Training Q-Learning Agent for {episodes} episodes...")
        print("⏳ This may take a few minutes...")
        
        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            episode_waiting_times = []
            
            done = False
            while not done:
                action_idx = self.choose_action(state)
                action = self.env.actions[action_idx]
                
                next_state, reward, done, _ = self.env.step(action)
                self.update_q_table(state, action_idx, reward, next_state)
                
                state = next_state
                total_reward += reward
                episode_waiting_times.append(-reward)
            
            self.exploration_rate = max(
                self.min_exploration_rate,
                self.exploration_rate * self.exploration_decay
            )
            
            self.rewards.append(total_reward)
            avg_waiting_time = np.mean(episode_waiting_times) if episode_waiting_times else 0
            self.avg_waiting_times.append(avg_waiting_time)
            
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(self.rewards[-100:])
                print(f"   Episode {episode + 1}/{episodes} - "
                      f"Avg Reward: {avg_reward:.1f} - "
                      f"Exploration: {self.exploration_rate:.3f}")
        
        print("✅ Training completed!")
    
    def get_optimal_policy(self):
        policy = {}
        for state in self.q_table:
            policy[state] = self.env.actions[np.argmax(self.q_table[state])]
        return policy

class FixedTimeController:
    def __init__(self, env, phase_duration=10):
        self.env = env
        self.phase_duration = phase_duration
    
    def run_episode(self):
        state = self.env.reset()
        total_reward = 0
        waiting_times = []
        
        done = False
        time_step = 0
        while not done:
            action = 'phase1' if (time_step // self.phase_duration) % 2 == 0 else 'phase2'
            action_idx = self.env.actions.index(action)
            
            next_state, reward, done, _ = self.env.step(action)
            
            state = next_state
            total_reward += reward
            waiting_times.append(-reward)
            time_step += 1
        
        return total_reward, waiting_times

def plot_traffic_patterns(traffic_data):
    """Plot the traffic patterns from your dataset"""
    plt.figure(figsize=(15, 10))
    
    # Plot 1: 24-hour pattern for first day
    plt.subplot(2, 2, 1)
    first_day = traffic_data[traffic_data['day'] == 'Day_1']
    for lane in ['north', 'south', 'east', 'west']:
        plt.plot(first_day['hour'], first_day[lane], label=lane.capitalize(), marker='o', linewidth=2)
    
    plt.title('24-Hour Traffic Pattern (First Day)')
    plt.xlabel('Hour of Day')
    plt.ylabel('Vehicles per Hour')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(range(0, 24, 2))
    
    # Plot 2: Daily averages
    plt.subplot(2, 2, 2)
    daily_avg = traffic_data.groupby('day')[['north', 'south', 'east', 'west']].mean()
    daily_avg.plot(kind='bar', ax=plt.gca())
    plt.title('Average Daily Traffic Volume')
    plt.xlabel('Day')
    plt.ylabel('Average Vehicles per Hour')
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Heatmap of traffic by hour and day
    plt.subplot(2, 2, 3)
    traffic_pivot = traffic_df.pivot_table(values='north', index='hour', columns='day')
    plt.imshow(traffic_pivot, aspect='auto', cmap='YlOrRd')
    plt.colorbar(label='Vehicles per Hour')
    plt.title('Traffic Heatmap (North Lane)')
    plt.xlabel('Day')
    plt.ylabel('Hour of Day')
    plt.xticks(range(len(traffic_pivot.columns)), traffic_pivot.columns, rotation=45)
    plt.yticks(range(0, 24, 2))
    
    # Plot 4: Lane comparison
    plt.subplot(2, 2, 4)
    lane_totals = traffic_data[['north', 'south', 'east', 'west']].sum()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    plt.pie(lane_totals, labels=lane_totals.index, autopct='%1.1f%%', colors=colors)
    plt.title('Total Traffic Distribution by Lane')
    
    plt.tight_layout()
    plt.show()

def plot_training_results(q_agent, fixed_avg_wait):
    """Plot the training results and comparison"""
    plt.figure(figsize=(15, 10))
    
    # Plot 1: Training rewards
    plt.subplot(2, 3, 1)
    plt.plot(q_agent.rewards, alpha=0.7, color='blue')
    plt.title('Training Rewards per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Average waiting times
    plt.subplot(2, 3, 2)
    plt.plot(q_agent.avg_waiting_times, alpha=0.7, color='red')
    plt.title('Average Waiting Time per Episode')
    plt.xlabel('Episode')
    plt.ylabel('Average Waiting Time')
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Exploration rate decay
    plt.subplot(2, 3, 3)
    exploration_rates = [max(q_agent.min_exploration_rate, 
                           q_agent.exploration_rate * (q_agent.exploration_decay ** i))
                       for i in range(len(q_agent.rewards))]
    plt.plot(exploration_rates, alpha=0.7, color='green')
    plt.title('Exploration Rate Decay')
    plt.xlabel('Episode')
    plt.ylabel('Exploration Rate')
    plt.grid(True, alpha=0.3)
    
    # Plot 4: Performance comparison
    plt.subplot(2, 3, 4)
    ql_avg_wait = np.mean(q_agent.avg_waiting_times[-50:])
    
    methods = ['Q-Learning', 'Fixed-Time']
    waiting_times = [ql_avg_wait, fixed_avg_wait]
    colors = ['lightblue', 'lightcoral']
    
    bars = plt.bar(methods, waiting_times, color=colors, alpha=0.7)
    plt.title('Performance Comparison')
    plt.ylabel('Average Waiting Time')
    
    for bar, value in zip(bars, waiting_times):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{value:.2f}', ha='center', va='bottom')
    
    # Plot 5: Learning curve (moving average)
    plt.subplot(2, 3, 5)
    window_size = 20
    moving_avg = np.convolve(q_agent.avg_waiting_times, 
                            np.ones(window_size)/window_size, mode='valid')
    plt.plot(moving_avg, color='purple')
    plt.title('Learning Curve (Moving Average)')
    plt.xlabel('Episode')
    plt.ylabel('Moving Avg Waiting Time')
    plt.grid(True, alpha=0.3)
    
    # Plot 6: Improvement percentage
    plt.subplot(2, 3, 6)
    improvement = ((fixed_avg_wait - ql_avg_wait) / fixed_avg_wait) * 100
    plt.bar(['Improvement'], [improvement], color='lightgreen', alpha=0.7)
    plt.title('Performance Improvement')
    plt.ylabel('Improvement (%)')
    plt.text(0, improvement + 1, f'{improvement:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

def main():
    print("🚦 TRAFFIC LIGHT OPTIMIZATION SYSTEM")
    print("=" * 50)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    random.seed(42)
    
    # Step 1: Show traffic patterns
    print("\n📊 Step 1: Analyzing Traffic Patterns...")
    plot_traffic_patterns(traffic_df)
    
    # Step 2: Create environment with real data
    print("\n🛠️ Step 2: Setting Up Simulation Environment...")
    env = TrafficLightEnvironment(traffic_data=traffic_df, use_real_data=True)
    
    # Step 3: Train Q-learning agent
    print("\n🎯 Step 3: Training AI Agent...")
    q_agent = QLearningAgent(env, learning_rate=0.1, discount_factor=0.9)
    q_agent.train(episodes=300)  # Reduced for faster execution
    
    # Step 4: Test fixed-time controller
    print("\n⏱️ Step 4: Testing Fixed-Time Controller...")
    fixed_controller = FixedTimeController(env, phase_duration=10)
    fixed_rewards = []
    
    for i in range(50):
        reward, _ = fixed_controller.run_episode()
        fixed_rewards.append(reward)
        if (i + 1) % 10 == 0:
            print(f"   Completed {i + 1}/50 fixed-time episodes")
    
    fixed_avg_wait = -np.mean(fixed_rewards) / 500  # Convert to average per step
    
    # Step 5: Show results
    print("\n📈 Step 5: Generating Results...")
    plot_training_results(q_agent, fixed_avg_wait)
    
    # Step 6: Print final comparison
    ql_avg_wait = np.mean(q_agent.avg_waiting_times[-50:])
    improvement = ((fixed_avg_wait - ql_avg_wait) / fixed_avg_wait) * 100
    
    print("\n" + "=" * 60)
    print("🎉 FINAL RESULTS")
    print("=" * 60)
    print(f"📊 Fixed-Time Controller:")
    print(f"   • Average Waiting Time: {fixed_avg_wait:.2f} seconds")
    print(f"   • Strategy: Alternate every 10 seconds (fixed)")
    
    print(f"\n🤖 Q-Learning AI Controller:")
    print(f"   • Average Waiting Time: {ql_avg_wait:.2f} seconds")
    print(f"   • Training Episodes: {len(q_agent.rewards)}")
    print(f"   • Final Exploration Rate: {q_agent.exploration_rate:.3f}")
    
    print(f"\n💪 PERFORMANCE IMPROVEMENT:")
    print(f"   • {improvement:.1f}% reduction in waiting time")
    
    if improvement > 0:
        print(f"   • AI is {improvement:.1f}% more efficient!")
    else:
        print(f"   • Fixed-time performed better in this simulation")
    
    print(f"\n📋 Learned Policy Samples:")
    policy = q_agent.get_optimal_policy()
    sample_states = list(policy.keys())[:3]
    for state in sample_states:
        print(f"   State {state}: {policy[state]}")
    
    print("=" * 60)
    print("✅ Simulation Complete! Check the graphs for detailed analysis.")

if __name__ == "__main__":
    main()