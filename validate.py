import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import math
from tqdm.auto import tqdm


CSV_PATH = 'test_split.csv'
DATA_ROOT = './Soybean'
MODEL_PATH = 'best_vit_model.pth'
BATCH_SIZE = 32
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SoybeanTestDataset(Dataset):
    def __init__(self, csv_file, root_dir, transform=None, class_to_idx=None):
        self.df = pd.read_csv(csv_file)
        self.root_dir = root_dir
        self.transform = transform
        self.class_to_idx = class_to_idx

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        original_path = row['filepath']
        label_str = row['label']

        if 'soybeans/' in original_path:
            rel_path = original_path.split('soybeans/')[-1]
        else:
            rel_path = os.path.join(label_str, os.path.basename(original_path))

        img_path = os.path.join(self.root_dir, rel_path)

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        label_idx = -1
        if self.class_to_idx:
            label_idx = self.class_to_idx.get(label_str, -1)

        return image, label_idx, img_path, label_str


def get_model_architecture(num_classes):
    model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
    num_ftrs = model.heads.head.in_features
    model.heads.head = nn.Linear(num_ftrs, num_classes)
    return model


def load_checkpoint(model_path):
    checkpoint = torch.load(model_path, map_location=device)

    class_to_idx = checkpoint.get('class_to_idx')

    if class_to_idx is None:
        raise ValueError("Could not find 'class_mapping' or 'class_to_idx' in the .pth file.")

    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(class_to_idx)

    model = get_model_architecture(num_classes)

    model.load_state_dict(checkpoint['state_dict'])

    return model, class_to_idx, idx_to_class


def plot_confusion_matrix(y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45)
    plt.show()


def visualize_predictions(dataset, model, idx_to_class, num_images=100):
    model.eval()

    indices = np.random.choice(len(dataset), size=min(num_images, len(dataset)), replace=False)

    cols = 10
    rows = math.ceil(num_images / cols)

    plt.figure(figsize=(20, 2 * rows))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, label_idx, _, label_str = dataset[idx]

            input_tensor = image.unsqueeze(0).to(device)
            outputs = model(input_tensor)
            _, pred_idx = torch.max(outputs, 1)
            pred_idx = pred_idx.item()
            pred_str = idx_to_class.get(pred_idx, "Unknown")

            inv_normalize = transforms.Normalize(
                mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                std=[1 / 0.229, 1 / 0.224, 1 / 0.225]
            )
            disp_img = inv_normalize(image).permute(1, 2, 0).cpu().numpy()
            disp_img = np.clip(disp_img, 0, 1)

            ax = plt.subplot(rows, cols, i + 1)
            plt.imshow(disp_img)
            plt.axis('off')

            color = 'green' if pred_idx == label_idx else 'red'
            title = f"True: {label_str}\nPred: {pred_str}"
            ax.set_title(title, color=color, fontsize=8)

    plt.tight_layout()
    plt.show()


def main():
    print(f"Loading model from {MODEL_PATH}...")
    try:
        model, class_to_idx, idx_to_class = load_checkpoint(MODEL_PATH)
        model = model.to(device)
        model.eval()
        print(f"Model loaded. Detected classes: {list(class_to_idx.keys())}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return


    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = SoybeanTestDataset(CSV_PATH, DATA_ROOT,
                                      transform=test_transforms,
                                      class_to_idx=class_to_idx)

    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Evaluating on {len(test_dataset)} images...")


    y_true = []
    y_pred = []

    with torch.no_grad():
        for inputs, labels, paths, _ in tqdm(test_loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())


    class_names = [idx_to_class[i] for i in range(len(class_to_idx))]
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    print("Plotting Confusion Matrix...")
    plot_confusion_matrix(y_true, y_pred, class_names)

    print("Visualizing 100 random examples...")
    visualize_predictions(test_dataset, model, idx_to_class, num_images=100)


if __name__ == "__main__":
    main()