import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob
import imageio
import re


def extract_episode_number(filename):
    match = re.search(r'episode_(\d+)', filename)
    return int(match.group(1)) if match else None



class VideoWorldModelDataset(Dataset):
    def __init__(self, states_dir, videos_dir):
        # Collect and pair video and state files by episode number
        video_files = {extract_episode_number(f): os.path.join(videos_dir, f)
                       for f in os.listdir(videos_dir) if f.endswith(".mp4")}
        npy_files = {extract_episode_number(f): os.path.join(states_dir, f)
                     for f in os.listdir(states_dir) if f.endswith(".npy")}

        self.file_pairs = []
        for episode_number in set(video_files.keys()).intersection(set(npy_files.keys())):
            video_path = video_files[episode_number]
            npy_path = npy_files[episode_number]
            if self.check_alignment(video_path, npy_path):
                self.file_pairs.append((video_path, npy_path))
            else:
                print(f"Skipping misaligned files: {video_path} and {npy_path}")

    def __len__(self):
        return len(self.file_pairs)

    def __getitem__(self, idx):
        video_path, npy_path = self.file_pairs[idx]

        # Load state data
        state_data = np.load(npy_path, allow_pickle=True)
        observations = [entry['observation'] for entry in state_data]
        actions = [entry['action'] for entry in state_data]
        next_observations = [entry['next_observation'] for entry in state_data]

        # Convert to tensors
        observations = torch.FloatTensor(np.array(observations))
        actions = torch.FloatTensor(np.array(actions))
        next_observations = torch.FloatTensor(np.array(next_observations))

        # Load video frames
        reader = imageio.get_reader(video_path, 'ffmpeg')
        frames = [torch.FloatTensor(frame).permute(2, 0, 1) / 255.0 for frame in reader]
        reader.close()

        # Stack frames into a tensor
        frames = torch.stack(frames)

        return frames, observations, actions, next_observations

    @staticmethod
    def check_alignment(video_path, npy_path):
        """Check if the number of frames in the video matches the number of states in the npy file."""
        data = np.load(npy_path, allow_pickle=True)
        num_states = len(data)

        try:
            video = imageio.get_reader(video_path, 'ffmpeg')
            num_frames = sum(1 for _ in video)  # Count frames manually
        except Exception as e:
            print(f"Error reading {video_path}: {e}")
            return False

        if num_frames != num_states:
            print(f"Mismatch: {video_path} has {num_frames} frames, but {npy_path} has {num_states} states.")
            return False

        return True


def get_video_data_loader(states_dir, videos_dir, batch_size=1, shuffle=True):
    dataset = VideoWorldModelDataset(states_dir, videos_dir)
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    return data_loader
