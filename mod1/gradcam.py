import torch
import timm
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from pathlib import Path

# ── 1. LOAD YOUR TRAINED MODEL ────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=2)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded successfully!")

# ── 2. GRAD-CAM FOR VISION TRANSFORMER ────────────────────
# Think of this like asking the model:
# "Show me WHICH parts of the image made you say tumor"
# The model highlights those parts in red/yellow on the image

class ViTGradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        # Hook into the LAST attention block of the ViT
        target_layer = model.blocks[-1].norm1
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor, class_idx=None):
        img_tensor = img_tensor.unsqueeze(0).to(device)
        img_tensor.requires_grad_()
        output     = self.model(img_tensor)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        gradients   = self.gradients[0]
        activations = self.activations[0]
        weights     = gradients.mean(dim=0, keepdim=True)
        cam         = (weights * activations).sum(dim=-1).squeeze()
        cam         = torch.relu(cam)
        # Reshape from flat patches back to 2D grid
        n_patches   = int(cam.shape[0] ** 0.5)
        cam         = cam[:n_patches * n_patches].reshape(n_patches, n_patches)
        cam         = cam.cpu().numpy()
        cam         = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, output.softmax(dim=1)[0].detach().cpu().numpy()

# ── 3. TRANSFORMS ─────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── 4. ANALYZE ONE IMAGE ──────────────────────────────────
def analyze_slide(image_path, save_path="heatmap_result.png"):
    print(f"\nAnalyzing: {image_path}")
    img_pil    = Image.open(image_path).convert("RGB")
    img_tensor = transform(img_pil)
    gradcam    = ViTGradCAM(model)
    cam, predicted_class, probs = gradcam.generate(img_tensor)
    labels     = ["Normal", "Tumor"]
    prediction = labels[predicted_class]
    confidence = probs[predicted_class] * 100
    print(f"Prediction : {prediction}")
    print(f"Confidence : {confidence:.1f}%")
    print(f"Normal prob: {probs[0]*100:.1f}%")
    print(f"Tumor prob : {probs[1]*100:.1f}%")

    # ── 5. DRAW THE HEATMAP ───────────────────────────────
    import cv2
    img_resized = img_pil.resize((224, 224))
    img_np      = np.array(img_resized)
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap     = cv2.applyColorMap(
                    np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap     = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay     = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)

    # ── 6. SAVE AND SHOW THE RESULT ───────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"Prediction: {prediction} ({confidence:.1f}% confidence)",
                 fontsize=16, fontweight="bold",
                 color="red" if prediction == "Tumor" else "green")
    axes[0].imshow(img_resized)
    axes[0].set_title("Original slide")
    axes[0].axis("off")
    axes[1].imshow(cam_resized, cmap="jet")
    axes[1].set_title("Attention heatmap")
    axes[1].axis("off")
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay — suspicious regions")
    axes[2].axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nHeatmap saved to: {save_path}")
    return prediction, confidence, save_path

# ── 7. RUN ON A SAMPLE IMAGE ──────────────────────────────
# Grab any image from your processed data to test
sample_images = list(Path("data/processed/test/tumor").glob("*.png"))
if sample_images:
    analyze_slide(str(sample_images[0]), "heatmap_result.png")
else:
    print("No test images found — check your data/processed/test/tumor folder")
