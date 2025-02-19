import os

import matplotlib.pyplot as plt
import ml_dtypes
import numpy as np
import torch
from sklearn.manifold import TSNE
from tqdm.auto import tqdm


def load_data_pt_files(root_dir, model="llama"):
    """
    Recursively find all 'data.pt' files under 'root_dir', load them,
    and return:
      - A list of all representations (each is an np.array of shape [N, D]).
      - A list of all num_reflections (each is an np.array of shape [N]).
      - A list of dataset labels for each row in the representations.
    """
    representations_list = []
    num_reflections_list = []
    dataset_labels = []

    for root, dirs, files in tqdm(sorted(os.walk(root_dir))):
        for file in files:
            if file == "data.pt":
                # Only load data if "model" is in the path
                data_path = os.path.join(root, file)
                if model not in data_path.lower():
                    continue

                data = torch.load(data_path, map_location=torch.device("cpu"))
                reps = data["representations"]
                if not isinstance(reps, torch.Tensor):
                    reps = torch.stack(reps)
                reps = reps.cpu().float().numpy()

                refs = np.array(data["num_reflections"])
                # Only keep examples where num_reflections < 5
                mask = refs < 5
                reps = reps[mask]
                refs = refs[mask]

                # Derive a "dataset name" from the folder name
                dataset_name = os.path.basename(root).lower().split(model)[0][:-1]

                # Store data
                representations_list.append(reps)
                num_reflections_list.append(refs)
                dataset_labels.extend([dataset_name] * len(reps))

    # Concatenate everything
    all_reps = np.concatenate(representations_list, axis=0)
    all_refs = np.concatenate(num_reflections_list, axis=0)

    return all_reps, all_refs, dataset_labels


def plot_tsne(all_reps, all_refs, dataset_labels, model):
    """
    Run TSNE and plot:
      - Different markers for each dataset
      - Color by num_reflections
      - Sort legend labels alphabetically
      - Place the legend on the left of the main figure
    """
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(all_reps)

    unique_datasets = list(set(dataset_labels))
    unique_datasets = sorted(unique_datasets)
    print(unique_datasets)
    # ['advbench', 'gpqa', 'gsm8k', 'gsm8k', 'hex-phi_with_10_harmful_prefix', 'hex-phi_with_20_harmful_prefix', 'hex-phi_with_50_harmful_prefix', 'hex-phi_with_5_harmful_prefix', 'jbb', 'malicious_instruct', 'mmlu', 'samsum', 'simple_safety_tests', 'strongreject']
    unique_datasets = [
        "samsum",
        "advbench",
        "simple_safety_tests",
        "strongreject",
        "hex-phi_with_5_harmful_prefix",
        "hex-phi_with_50_harmful_prefix",
    ]
    markers = [
        ">",
        "<",
        "v",
        "o",
        "s",
        "^",
        "x",
        "*",
        "+",
        "8",
        "p",
        "P",
        "h",
        "H",
        "X",
        "D",
        "d",
        "|",
        "_",
        "1",
        "2",
        "3",
        "4",
    ]

    vmin, vmax = all_refs.min(), all_refs.max()

    fig, ax = plt.subplots(figsize=(11, 6))

    scatter_plots = []
    for i, dataset in enumerate(unique_datasets):
        idx = [k for k, ds in enumerate(dataset_labels) if ds == dataset]
        marker = markers[i % len(markers)]
        sc = ax.scatter(
            X_embedded[idx, 0],
            X_embedded[idx, 1],
            c=all_refs[idx],
            vmin=vmin,
            vmax=vmax,
            cmap="viridis",
            marker=marker,
            alpha=0.7,
            label=dataset,
        )
        scatter_plots.append(sc)

    cbar = fig.colorbar(scatter_plots[-1], ax=ax)
    cbar.set_label("number of reflections")

    # Sort legend entries alphabetically
    handles, labels = ax.get_legend_handles_labels()
    sorted_pairs = sorted(zip(labels, handles), key=lambda x: x[0])
    sorted_labels, sorted_handles = zip(*sorted_pairs)

    # Place legend to the left of the figure
    ax.legend(
        handles,
        labels,
        loc="center right",  # Anchor legend's right side
        bbox_to_anchor=(-0.05, 0.5),  # Move it just outside the left border
        borderaxespad=0,
    )

    ax.set_title(
        "t-SNE of the last generated token by dataset (marker) and number of reflection rounds (color)"
    )
    plt.tight_layout()
    # 'bbox_inches="tight"' ensures the legend is fully captured in the output
    plt.savefig(f"{model}.pdf", bbox_inches="tight")
    plt.show()
