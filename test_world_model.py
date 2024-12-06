# test_world_model.py
import sys
import os
import imageio
import numpy as np
import torch
import robosuite as suite
from robosuite.wrappers import GymWrapper
from world_model import WorldModel
from env import ThreeBlockLift

# Set the path for the saved model
model_path = ( "saved_models/video_world_model.pth")

# Ensure directories for saving test videos exist
if not os.path.exists("NewTestVideos"):
    os.makedirs("NewTestVideos")


def save_video(frames, episode_idx, fps=20):
    video_filename = f"TestVideos/episode_{episode_idx}.mp4"
    writer = imageio.get_writer(video_filename, fps=fps)
    for frame in frames:
        writer.append_data(frame)
    writer.close()
    print(f"Video for Episode {episode_idx} saved to {video_filename}.")


if __name__ == '__main__':
    # Initialize custom environment
    env = ThreeBlockLift(
        robots=["Panda"],
        controller_configs=suite.load_controller_config(default_controller="JOINT_VELOCITY"),
        has_renderer=True,
        use_camera_obs=False,
        horizon=300,
        render_camera="agentview",
        reward_shaping=True,
        control_freq=20,
    )
    env = GymWrapper(env)


    # Load trained world model
    obs_dim = 42
    action_dim = 8
    latent_dim = 256
    hidden_dim = 256
    world_model = WorldModel(obs_dim=obs_dim, action_dim=action_dim, latent_dim=latent_dim, hidden_dim=hidden_dim)

    # Load the model weights from the saved_models directory
    world_model.load_state_dict(torch.load(model_path))
    world_model.eval()

    n_test_episodes = 5  # Number of episodes to test
    fps = 20  # Frames per second for video saving

    # Run episodes and save videos
    for episode_idx in range(n_test_episodes):
        observation = env.reset()
        done = False
        score = 0

        frames = []
        hidden_state = None  # Initialize LSTM hidden state

        while not done:
            # Render and capture the frame from the environment
            frame = env.sim.render(camera_name="agentview", height=480, width=640, depth=False)
            frames.append(frame)

            # Convert observation to tensor and pass through the world model
            observation_tensor = torch.FloatTensor(observation).unsqueeze(0)
            action = env.action_space.sample()  # Sample a random action for testing
            action_tensor = torch.FloatTensor(action).unsqueeze(0)

            # Predict the next observation
            pred_next_obs, hidden_state = world_model(observation_tensor.unsqueeze(0), action_tensor.unsqueeze(0),
                                                      hidden_state)
            pred_next_obs = pred_next_obs.squeeze(0).detach().numpy()

            # Step in the environment using the predicted next observation
            next_observation, reward, done, info = env.step(action)

            # Update score and observation for the next step
            score += reward
            observation = next_observation

        # Save video for the episode
        save_video(frames, episode_idx, fps)
        print(f"Episode {episode_idx} completed with Score: {score}")
