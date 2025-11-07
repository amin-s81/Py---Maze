import numpy as np
import random
from collections import defaultdict

class MazeSolver:
	def __init__(self):
		# Maze layout from the working code
		self.maze = np.array([
			['A', 'B', 'W', 'W', 'W', 'W', 'W', 'W', 'W', 'W'],
			['W', 'W', 'W', 'F', 'W', 'B', 'W', 'W', 'W', 'W'],
			['F', 'W', 'W', 'W', 'W', 'B', 'F', 'W', 'W', 'W'],
			['B', 'B', 'W', 'B', 'B', 'W', 'B', 'W', 'W', 'W'],
			['W', 'F', 'B', 'W', 'B', 'F', 'B', 'B', 'B', 'W'],
			['W', 'W', 'B', 'W', 'B', 'W', 'W', 'W', 'W', 'W'],
			['W', 'W', 'W', 'W', 'W', 'W', 'W', 'W', 'W', 'W'],
			['W', 'F', 'W', 'W', 'W', 'W', 'B', 'B', 'B', 'B'],
			['W', 'B', 'B', 'B', 'B', 'B', 'W', 'W', 'W', 'W'],
			['W', 'W', 'W', 'W', 'W', 'W', 'W', 'B', 'F', 'T']
		])
		
		self.start_pos = (0, 0)
		self.target_pos = (9, 9)
		self.flag_positions = [(1, 3), (2, 0), (2, 6), (4, 1), (4, 5), (7, 1), (9, 8)]
		self.total_flags = len(self.flag_positions)
		
		# Reward structure from working code
		self.step_penalty = -10
		self.invalid_penalty = -200
		self.incomplete_penalty = -200
		self.flag_reward = 50
		self.target_reward = 1000
		self.timeout_penalty = -50
		self.max_steps = 300
		
		# Actions: 0=up, 1=right, 2=down, 3=left
		self.actions = [(-1, 0), (0, 1), (1, 0), (0, -1)]
		self.action_names = ['↑', '→', '↓', '←']
		
		self.reset()
	
	def reset(self):
		self.agent_pos = list(self.start_pos)
		self.collected_flags = set()
		self.steps = 0
		return self.get_state()
	
	def get_state(self):
		flags_binary = 0
		for i, flag_pos in enumerate(self.flag_positions):
			if flag_pos in self.collected_flags:
				flags_binary |= (1 << i)
		return (self.agent_pos[0], self.agent_pos[1], flags_binary)
	
	def is_valid_move(self, row, col):
		return (0 <= row < 10 and 0 <= col < 10 and
				self.maze[row, col] != 'B')
	
	def step(self, action):
		dr, dc = self.actions[action]
		new_row = self.agent_pos[0] + dr
		new_col = self.agent_pos[1] + dc
		
		reward = self.step_penalty
		done = False
		
		if self.is_valid_move(new_row, new_col):
			self.agent_pos = [new_row, new_col]
			
			# Check for flag collection
			pos_tuple = (new_row, new_col)
			if pos_tuple in self.flag_positions and pos_tuple not in self.collected_flags:
				self.collected_flags.add(pos_tuple)
				reward += self.flag_reward
			
			# Check if reached target
			if pos_tuple == self.target_pos:
				if len(self.collected_flags) == self.total_flags:
					reward += self.target_reward
					done = True
				else:
					reward += self.incomplete_penalty
		else:
			reward = self.invalid_penalty
		
		self.steps += 1
		
		# Episode timeout
		if self.steps > self.max_steps:
			done = True
			reward += self.timeout_penalty
		
		return self.get_state(), reward, done

class QLearningAgent:
	def __init__(self, learning_rate=0.1, discount_factor=0.95,
				 epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01):
		self.q_table = defaultdict(lambda: np.zeros(4))
		self.lr = learning_rate
		self.gamma = discount_factor
		self.epsilon = epsilon
		self.epsilon_decay = epsilon_decay
		self.epsilon_min = epsilon_min
	
	def choose_action(self, state):
		if random.random() < self.epsilon:
			return random.randint(0, 3)  # Explore
		else:
			return np.argmax(self.q_table[state])  # Exploit
	
	def update_q_value(self, state, action, reward, next_state):
		current_q = self.q_table[state][action]
		max_next_q = np.max(self.q_table[next_state])
		
		new_q = current_q + self.lr * (reward + self.gamma * max_next_q - current_q)
		self.q_table[state][action] = new_q
	
	def decay_epsilon(self):
		self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

def train_agent(episodes=5000, verbose_every=500):
	env = MazeSolver()
	agent = QLearningAgent()
	
	# Training metrics
	episode_rewards = []
	episode_steps = []
	success_rate = []
	best_path = []
	best_score = float('inf')
	successful_episodes = 0
	
	print("🚀 Starting Q-Learning Training...")
	print("=" * 50)
	
	for episode in range(episodes):
		state = env.reset()
		total_reward = 0
		path = [env.agent_pos.copy()]
		
		while True:
			action = agent.choose_action(state)
			next_state, reward, done = env.step(action)
			
			agent.update_q_value(state, action, reward, next_state)
			
			total_reward += reward
			path.append(env.agent_pos.copy())
			state = next_state
			
			if done:
				break
		
		# Track metrics
		episode_rewards.append(total_reward)
		episode_steps.append(env.steps)
		
		# Check if episode was successful
		if (len(env.collected_flags) == env.total_flags and
			tuple(env.agent_pos) == env.target_pos):
			successful_episodes += 1
			if env.steps < best_score:
				best_score = env.steps
				best_path = path.copy()
		
		# Calculate success rate over last 100 episodes
		if episode >= 99:
			recent_success = sum(1 for i in range(episode-99, episode+1))
			success_rate.append(recent_success)
		else:
			success_rate.append(0)
		
		agent.decay_epsilon()
		
		# Verbose output
		if (episode + 1) % verbose_every == 0:
			avg_reward = np.mean(episode_rewards[-verbose_every:])
			avg_steps = np.mean(episode_steps[-verbose_every:])
			current_success_rate = successful_episodes / (episode + 1) * 100
			
			print(f"Episode {episode+1:4d} | "
				  f"Avg Reward: {avg_reward:6.1f} | "
				  f"Avg Steps: {avg_steps:5.1f} | "
				  f"Success Rate: {current_success_rate:5.1f}% | "
				  f"Epsilon: {agent.epsilon:.3f}")
	
	print("=" * 50)
	print(f"✅ Training Complete!")
	print(f"🏆 Best Score: {best_score} steps")
	print(f"📊 Overall Success Rate: {successful_episodes/episodes*100:.1f}%")
	
	return agent, env, {
		'rewards': episode_rewards,
		'steps': episode_steps,
		'success_rate': success_rate,
		'best_path': best_path,
		'best_score': best_score
	}

def demonstrate_learned_policy(agent, env, showSteps=True, max_steps=100):
	if showSteps:
		print("🎯 Demonstrating Learned Policy...")
		print(f"Starting at: {env.agent_pos}")
		print("-" * 40)
	
	state = env.reset()
	path = [env.agent_pos.copy()]
	total_reward = 0
	
	for step in range(max_steps):
		action = np.argmax(agent.q_table[state])  # Always choose best action
		action_name = env.action_names[action]
		
		next_state, reward, done = env.step(action)
		path.append(env.agent_pos.copy())
		total_reward += reward
			
		if showSteps:
			print(f"Step {step+1:2d}: go {action_name} to {env.agent_pos} | "
				f"Reward: {reward:4.1f} | Flags: {len(env.collected_flags)}/{env.total_flags}")
		
		if done:
			break
		
		state = next_state
	
	if showSteps:
		print("-" * 40)
	print(f"🏁 Final Result:")
	print(f"   Total Steps: {env.steps}")
	print(f"   Total Reward: {total_reward}")
	print(f"   Flags Collected: {len(env.collected_flags)}/{env.total_flags}")
	print(f"   Reached Target: {tuple(env.agent_pos) == env.target_pos}")
	 
	return path

def main():
	print()
	
	# Train the agent
	agent, env, metrics = train_agent(episodes=5000, verbose_every=500)
	
	# Demonstrate learned policy
	print("\n" + "="*60)
	learned_path = demonstrate_learned_policy(agent, env, True)
 
	# Show best path from training
	if metrics['best_path']:
		env.reset()
		print("-" * 40)
		print(f"Best Path:")
		print(metrics['best_path'])
		print(f"Best Path length: {len(metrics['best_path'])-1} steps")
	
	return agent, env, metrics

if __name__ == "__main__":
	agent, env, metrics = main()