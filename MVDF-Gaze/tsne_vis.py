import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from l2cs import MVDFGaze 
from l2cs import Gaze360 
import torchvision

def visualize_tsne():
    # 1. paths
    # GPU 1 is forced on purpose
    if torch.cuda.is_available():
        if torch.cuda.device_count() > 1:
            device = torch.device("cuda:1")
            print("Using GPU 1 (cuda:1)")
        else:
            device = torch.device("cuda:0")
            print("Only 1 GPU found, using cuda:0")
    else:
        device = torch.device("cpu")
        print("CUDA not available, using CPU")

    weight_path = "/home/wzy/L2CS-Net/L2CS-Net-main_prove/L2CS-Net-main-prove/L2CS-Net-main-baseline/output/snapshots/L2CS-gaze360-_1782108357/_epoch_79.pkl" 
    label_dir = "/home/wzw/gaze-dataset/Gaze360/Label/train.label"
    image_dir = "/home/wzw/gaze-dataset/Gaze360/Image"

    # 2. load model
    print("Loading model...")
    model = MVDFGaze(torchvision.models.resnet.Bottleneck, [3, 4, 6, 3], num_bins=90) 
    if os.path.exists(weight_path):
        # weights_only=True silences the security warning
        model.load_state_dict(torch.load(weight_path, weights_only=True))
    model = model.to(device)
    model.eval()

    # 3. register hook
    features_list = []
    def hook_fn(module, input, output):
        features_list.append(output.view(output.size(0), -1).cpu().detach().numpy())
    
    model.avgpool.register_forward_hook(hook_fn)

    # 4. dataset
    print("Loading dataset...")
    transformations = transforms.Compose([
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = Gaze360(label_dir, image_dir, transformations, 180, 4)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # 5. extract features
    print("Extracting features...")
    all_labels_yaw = []
    all_labels_pitch = []
    
    with torch.no_grad():
        for images, labels, cont_labels, _ in tqdm(dataloader):
            images = images.to(device)
            _ = model(images) 
            
            all_labels_yaw.extend(cont_labels[:, 1].numpy())
            all_labels_pitch.extend(cont_labels[:, 0].numpy())
            
            if len(all_labels_yaw) >= 8000:
                break

        # truncate to the count actually extracted to avoid an index overflow
    features_matrix = np.concatenate(features_list, axis=0)
    actual_size = len(all_labels_yaw)  # label count is the real sample count
    
    features_matrix = features_matrix[:actual_size]
    labels_yaw = np.array(all_labels_yaw)[:actual_size]
    labels_pitch = np.array(all_labels_pitch)[:actual_size]

    # 6. t-SNE
    print(f"Running t-SNE on {features_matrix.shape[0]} samples...")
    tsne = TSNE(n_components=2, perplexity=50, max_iter=1000, random_state=42)
    features_2d = tsne.fit_transform(features_matrix)

    # 7. plot
    print("Plotting...")
    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    
    scatter_yaw = axes[0].scatter(features_2d[:, 0], features_2d[:, 1], 
                          c=labels_yaw, cmap='viridis', s=15, alpha=0.7)
    axes[0].set_title('t-SNE Visualization (Colored by Yaw)')
    fig.colorbar(scatter_yaw, ax=axes[0], label='Yaw Angle (degrees)')
    
    scatter_pitch = axes[1].scatter(features_2d[:, 0], features_2d[:, 1], 
                          c=labels_pitch, cmap='plasma', s=15, alpha=0.7)
    axes[1].set_title('t-SNE Visualization (Colored by Pitch)')
    fig.colorbar(scatter_pitch, ax=axes[1], label='Pitch Angle (degrees)')

    save_path = "tsne_gaze360_visualization.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved to {save_path}")
    plt.show()

if __name__ == "__main__":
    visualize_tsne()