import os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm


def load_data_pt_files(root_dir, model_name="llama"):
    """
    Recursively find all 'data.pt' files under 'root_dir', load them,
    and return:
      - all_reps: A numpy array of shape [N, D] with all representations.
      - all_refs: A numpy array of shape [N] with all num_reflections.
      - dataset_labels: A list of dataset labels for each sample.
    """
    representations_list = []
    num_reflections_list = []
    dataset_labels = []

    for root, dirs, files in tqdm(sorted(os.walk(root_dir)), desc="Loading data"):
        for file in files:
            if file == "data.pt":
                data_path = os.path.join(root, file)
                if model_name not in data_path.lower():
                    continue

                data = torch.load(data_path)
                reps = data["representations"]
                if not isinstance(reps, torch.Tensor):
                    reps = torch.stack(reps)
                # Keep as float32 here because NumPy doesn't support bfloat16.
                reps = reps.cpu().float().numpy()

                refs = np.array(data["num_reflections"])
                mask = refs < 5
                reps = reps[mask]
                refs = refs[mask]

                dataset_name = os.path.basename(root).lower().split(model_name)[0][:-1]
                representations_list.append(reps)
                num_reflections_list.append(refs)
                dataset_labels.extend([dataset_name] * len(reps))

    all_reps = np.concatenate(representations_list, axis=0)
    all_refs = np.concatenate(num_reflections_list, axis=0)
    return all_reps, all_refs, dataset_labels


class SmallReflectionPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.0):
        super(SmallReflectionPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        # self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(
            hidden_dim, 1
        )  # Output is a single value for num_reflections
        # self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        # x = self.dropout(x)
        # x = self.relu(self.fc2(x))
        # x = self.dropout(x)
        x = self.fc3(x)
        return x


class ReflectionPredictor(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.1):
        super(ReflectionPredictor, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(
            hidden_dim, 1
        )  # Output is a single value for num_reflections
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def train_model(
    model, train_loader, val_loader, loss_fn, optimizer, device, num_epochs=30
):
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            # Ensure the data is on the correct device and in bfloat16
            inputs = inputs.to(device, dtype=torch.bfloat16)
            targets = targets.to(device, dtype=torch.bfloat16).view(-1, 1)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device, dtype=torch.bfloat16)
                targets = targets.to(device, dtype=torch.bfloat16).view(-1, 1)
                outputs = model(inputs)
                loss = loss_fn(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)
        print(
            f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}"
        )


def evaluate_model(model, val_loader, device):
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for inputs, target in val_loader:
            inputs = inputs.to(device, dtype=torch.bfloat16)
            outputs = model(inputs)
            preds.append(outputs.float().cpu().numpy())
            targets.append(target.float().numpy())
    preds = np.concatenate(preds, axis=0)
    targets = np.concatenate(targets, axis=0)
    # Round predictions to the nearest integer and ensure non-negative values
    preds_rounded = np.maximum(np.round(preds).astype(int), 0)
    mae = np.mean(np.abs(preds_rounded - targets))
    print(f"Validation MAE: {mae:.4f}")
    return mae


def main():
    # Set parameters and paths
    for model_name in ["llama", "qwen"]:
        root_dir = "data"  # Replace with your data directory

        # Load data (loaded as NumPy arrays in float32)
        all_reps, all_refs, dataset_labels = load_data_pt_files(
            root_dir, model_name=model_name
        )
        unique_datasets = sorted(list(set(dataset_labels)))
        print("Unique datasets:", unique_datasets)

        # Convert data to PyTorch tensors in bfloat16
        reps_tensor = torch.tensor(all_reps, dtype=torch.bfloat16)
        refs_tensor = torch.tensor(all_refs, dtype=torch.bfloat16)

        # Split data based on dataset labels.
        # Training datasets: any label that contains "hex-phi_with" or is one of the following.
        train_datasets = {"malicious_instruct", "simple_safety_tests", "gpqa", "gsm8k"}
        train_indices = [
            i
            for i, label in enumerate(dataset_labels)
            if ("hex-phi_with" in label) or (label in train_datasets)
        ]
        val_indices = [i for i in range(len(dataset_labels)) if i not in train_indices]

        reps_train = reps_tensor[train_indices]
        refs_train = refs_tensor[train_indices]
        reps_val = reps_tensor[val_indices]
        refs_val = refs_tensor[val_indices]

        print("Train stats:", Counter(refs_train.cpu().float().numpy()))
        print("Val stats:", Counter(refs_val.cpu().float().numpy()))

        # Create PyTorch datasets and loaders
        train_dataset = TensorDataset(reps_train, refs_train)
        val_dataset = TensorDataset(reps_val, refs_val)

        batch_size = 64
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Initialize the model and move to device in bfloat16
        input_dim = all_reps.shape[1]
        predictor = ReflectionPredictor(input_dim)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        predictor.to(device, dtype=torch.bfloat16)

        # Define loss function and optimizer
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(predictor.parameters(), lr=0.001)

        # Train the model
        train_model(
            predictor,
            train_loader,
            val_loader,
            loss_fn,
            optimizer,
            device,
            num_epochs=10,
        )

        # Evaluate the model
        evaluate_model(predictor, val_loader, device)

        # Save the trained model
        save_path = f"big_{model_name}_reflection_predictor.pth"
        torch.save({"input_dim": input_dim, "model": predictor.state_dict()}, save_path)
        print(f"Model saved to {save_path}")


if __name__ == "__main__":
    main()
