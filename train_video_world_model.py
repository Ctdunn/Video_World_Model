import os
import torch
import torch.nn as nn
import torch.optim as optim
#from torch.utils.tensorboard import SummaryWriter
from video_world_model_data_loader import get_video_data_loader
from video_world_model import VideoWorldModel
from weak_oracle import WeakOracle  # Import the weak oracle

# Initialize device and parameters
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define parameters
states_dir = "states"
videos_dir = "videos"
batch_size = 1
num_epochs = 200
learning_rate = 0.001
obs_dim = 42
action_dim = 8
latent_dim = 256
hidden_dim = 256
oracle_weight = 0.1  # Blending weight for the oracle guidance

# Initialize data loader, model, oracle, optimizer, criterion, and TensorBoard writer
data_loader = get_video_data_loader(states_dir, videos_dir, batch_size=batch_size)
model = VideoWorldModel(obs_dim=obs_dim, action_dim=action_dim, latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
oracle = WeakOracle(action_dim=action_dim)  # Initialize the weak oracle with action dimensions
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
criterion = nn.MSELoss()

# TensorBoard logging setup
log_dir = "runs/video_world_model_training"
#writer = SummaryWriter(log_dir)
print(f"Logging to TensorBoard at: {log_dir}")

# Training loop with oracle guidance
for epoch in range(num_epochs):
    epoch_loss = 0.0
    for frames, observations, actions, next_observations in data_loader:
        # Move data to the GPU
        frames, observations, actions, next_observations = frames.to(device), observations.to(device), actions.to(device), next_observations.to(device)

        # Zero the gradients
        optimizer.zero_grad()

        # Forward pass through the model
        pred_next_obs, pred_actions_tuple = model(frames, observations, actions)  # Unpack the tuple

        # Check structure and select the first element as pred_actions
        pred_actions = pred_actions_tuple[0] if isinstance(pred_actions_tuple, tuple) else pred_actions_tuple

        # Ensure pred_actions is reshaped to match the action_dim (should be [batch_size, action_dim])
        pred_actions = pred_actions.view(-1, action_dim)

        # Primary loss for next state prediction
        primary_loss = criterion(pred_next_obs, next_observations)

        # Obtain oracle action and ensure it’s a tensor
        oracle_action = torch.tensor(oracle.get_action(observations[0].cpu().numpy()), device=device, dtype=torch.float32).unsqueeze(0)

        # Blend the model's predicted actions with the oracle's suggested actions
        blended_action = (1 - oracle_weight) * pred_actions + oracle_weight * oracle_action

        # Auxiliary loss to align model actions with oracle actions
        oracle_loss = criterion(pred_actions, oracle_action)
        total_loss = primary_loss + oracle_weight * oracle_loss

        # Backward pass and optimization
        total_loss.backward()
        optimizer.step()

        # Accumulate epoch loss
        epoch_loss += total_loss.item()

    # Calculate and log average loss for the epoch
    avg_epoch_loss = epoch_loss / len(data_loader)
    print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_epoch_loss:.4f}")
    #writer.add_scalar("Loss/train", avg_epoch_loss, epoch)

# Save the trained model
save_dir = "saved_models"
os.makedirs(save_dir, exist_ok=True)
torch.save(model.state_dict(), os.path.join(save_dir, "video_world_model.pth"))
print(f"Model saved in {save_dir}/video_world_model.pth")


# Close the TensorBoard writer
#writer.close()
