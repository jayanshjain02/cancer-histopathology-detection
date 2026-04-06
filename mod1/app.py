import gradio as gr
import torch
import timm
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms

# ── 1. LOAD MODEL ─────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = timm.create_model("vit_small_patch16_224", pretrained=False, num_classes=2)
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model = model.to(device)
model.eval()
print("Model loaded!")

# ── 2. TRANSFORMS ─────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ── 3. GRAD-CAM ───────────────────────────────────────────
class ViTGradCAM:
    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        target_layer = model.blocks[-1].norm1
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, img_tensor):
        img_tensor = img_tensor.unsqueeze(0).to(device)
        img_tensor.requires_grad_()
        output     = self.model(img_tensor)
        class_idx  = output.argmax(dim=1).item()
        self.model.zero_grad()
        output[0, class_idx].backward()
        gradients   = self.gradients[0]
        activations = self.activations[0]
        weights     = gradients.mean(dim=0, keepdim=True)
        cam         = (weights * activations).sum(dim=-1).squeeze()
        cam         = torch.relu(cam)
        n_patches   = int(cam.shape[0] ** 0.5)
        cam         = cam[:n_patches*n_patches].reshape(n_patches, n_patches)
        cam         = cam.cpu().detach().numpy()
        cam         = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, output.softmax(dim=1)[0].detach().cpu().numpy()

gradcam = ViTGradCAM(model)

# ── 4. MAIN ANALYSIS FUNCTION ─────────────────────────────
def analyze_slide(image):
    if image is None:
        return None, "Please upload an image", None

    img_pil    = Image.fromarray(image).convert("RGB")
    img_tensor = transform(img_pil)
    cam, predicted_class, probs = gradcam.generate(img_tensor)

    labels     = ["Normal", "Tumor"]
    prediction = labels[predicted_class]
    confidence = probs[predicted_class] * 100

    # Build heatmap overlay
    img_resized = np.array(img_pil.resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))
    heatmap     = cv2.applyColorMap(
                    np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    heatmap     = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay     = (0.5 * img_resized + 0.5 * heatmap).astype(np.uint8)

    # Confidence label
    result_text = (
        f"Prediction : {prediction}\n"
        f"Confidence : {confidence:.1f}%\n"
        f"Normal prob: {probs[0]*100:.1f}%\n"
        f"Tumor prob : {probs[1]*100:.1f}%"
    )

    return overlay, result_text, {
        "Normal": float(probs[0]),
        "Tumor":  float(probs[1])
    }

# ── 5. GRADIO INTERFACE ───────────────────────────────────
with gr.Blocks(title="Pathology AI") as app:
    gr.Markdown(
        """
        # Pathology AI — Cancer Detection
        ### Upload a pathology slide image to analyze it
        The model will predict if the tissue is **Normal** or **Tumor**
        and highlight the suspicious regions with a heatmap.
        """
    )

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                label="Upload pathology slide",
                type="numpy"
            )
            analyze_btn = gr.Button(
                "Analyze Slide",
                variant="primary",
                size="lg"
            )

        with gr.Column():
            heatmap_output = gr.Image(
                label="Heatmap — suspicious regions highlighted"
            )
            result_text    = gr.Textbox(
                label="Prediction result",
                lines=4
            )
            confidence_bar = gr.Label(
                label="Confidence scores",
                num_top_classes=2
            )

    analyze_btn.click(
        fn=analyze_slide,
        inputs=input_image,
        outputs=[heatmap_output, result_text, confidence_bar]
    )

    gr.Markdown(
        """
        ---
        **How to use:** Upload any pathology slide image →
        Click Analyze → See prediction + heatmap
        """
    )

if __name__ == "__main__":
    app.launch(share=True)
