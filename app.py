# app.py

import gradio as gr
import torch
import numpy as np
import cv2
from PIL import Image
from model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

model = UNet()
model.load_state_dict(torch.load("watermark_remover.pth", map_location=device))
model.to(device)
model.eval()


def predict(data):
    image = data["background"]
    layers = data["layers"]

    # --- BUILD MASK FROM ALL LAYERS ---
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for layer in layers:
        if layer.ndim == 3:
            layer = layer[:, :, 0]
        mask = np.maximum(mask, layer)

    # binarize
    mask = (mask > 10).astype(np.uint8) * 255

    # --- DILATE MASK (removes blue halo) ---
    kernel = np.ones((15, 15), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    w_img = Image.fromarray(image.astype(np.uint8)).convert("RGB")
    mask_img = Image.fromarray(mask).convert("L")

    w_img = w_img.resize((256, 256))
    mask_img = mask_img.resize((256, 256))

    w_tensor = torch.tensor(np.array(w_img)).permute(2, 0, 1).unsqueeze(0) / 255.0

    # --- FEATHER MASK ---
    mask_np = np.array(mask_img).astype(np.float32) / 255.0
    mask_np = cv2.GaussianBlur(mask_np, (21, 21), 0)
    mask_np = np.clip(mask_np, 0, 1)

    m_tensor = torch.tensor(mask_np).unsqueeze(0).unsqueeze(0)

    input_tensor = torch.cat([w_tensor, m_tensor], dim=1).to(device)

    with torch.no_grad():
        out = model(input_tensor)

    # --- COMPOSITE ---
    final = out * m_tensor + w_tensor * (1 - m_tensor)
    final = final[0].permute(1, 2, 0).cpu().numpy()

    final_img = Image.fromarray((final * 255).astype(np.uint8))
    return final_img


gr.Interface(
    fn=predict,
    inputs=gr.ImageEditor(
        label="Upload image and draw over watermark",
        
    ),
    outputs=gr.Image(label="Restored Image"),
    title="AI Watermark Remover"
).launch()
