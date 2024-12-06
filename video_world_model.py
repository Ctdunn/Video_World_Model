import torch
import torch.nn as nn

class VideoEncoder(nn.Module):
    def __init__(self, obs_dim=42, action_dim=8, latent_dim=256):
        super(VideoEncoder, self).__init__()
        # Define CNN layers
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8))  # Fixed output size of (8, 8) for each channel
        )


        # Calculate the flattened size after CNN and pooling
        example_input = torch.rand(1, 3, 64, 64)  # Use actual input size if different
        flattened_size = self.cnn(example_input).view(1, -1).size(1)
        print(f"Flattened CNN output size: {flattened_size}")

        # Fully connected layers for state and action
        self.obs_fc = nn.Linear(obs_dim, latent_dim)
        self.action_fc = nn.Linear(action_dim, latent_dim)
        self.fc_combined = nn.Linear(2 * latent_dim + flattened_size, latent_dim)

    def forward(self, frame, observation, action):
        # Process frame with CNN
        frame_features = self.cnn(frame).view(frame.size(0), -1)
        #print(f"Frame features shape: {frame_features.shape}")  # Debugging output

        # Process state data
        obs_features = torch.relu(self.obs_fc(observation))
        action_features = torch.relu(self.action_fc(action))
        #print(f"Obs features shape: {obs_features.shape}, Action features shape: {action_features.shape}")  # Debugging

        # Combine frame and state features
        combined = torch.cat([frame_features, obs_features, action_features], dim=-1)
        return torch.relu(self.fc_combined(combined))


class VideoDynamicsModel(nn.Module):
    def __init__(self, latent_dim=256, hidden_dim=256):
        super(VideoDynamicsModel, self).__init__()
        self.rnn = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.hidden_dim = hidden_dim

    def forward(self, latent, hidden_state=None):
        output, hidden_state = self.rnn(latent, hidden_state)
        return output, hidden_state


class VideoDecoder(nn.Module):
    def __init__(self, hidden_dim=256, output_dim=42):
        super(VideoDecoder, self).__init__()
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, hidden_state):
        return self.fc_out(hidden_state)


class VideoWorldModel(nn.Module):
    def __init__(self, obs_dim=42, action_dim=8, latent_dim=256, hidden_dim=256):
        super(VideoWorldModel, self).__init__()
        self.encoder = VideoEncoder(obs_dim, action_dim, latent_dim)
        self.dynamics_model = VideoDynamicsModel(latent_dim, hidden_dim)
        self.decoder = VideoDecoder(hidden_dim, obs_dim)

    def forward(self, frames, observations, actions, hidden_state=None):
        latents = []
        for t in range(frames.size(1)):
            latent = self.encoder(frames[:, t], observations[:, t], actions[:, t])
            latents.append(latent)

        latents = torch.stack(latents, dim=1)
        dynamics_output, hidden_state = self.dynamics_model(latents, hidden_state)
        next_observations = self.decoder(dynamics_output)
        return next_observations, hidden_state
