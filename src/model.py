import os
import types
import torch
import torch.nn as nn
from transformers import ASTForAudioClassification, ASTConfig

MODEL_NAME = "MIT/ast-finetuned-audioset-10-10-0.4593"


def build_ast_model(num_classes=4, use_rope=False, max_length=398, device=None):
    """
    Buduje i konfiguruje model bazowy AST (Model A) zoptymalizowany pod długość 398 klatek:
    - Przycięcie statycznych wag pozycji APE z 1214 do 470 tokenów (oszczędność 85% pamięci uwagi)
    - Wymiana warstwy klasyfikacyjnej na 4 klasy instrumentów (Bass, Brass, Guitar, Keyboard)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if use_rope:
        raise NotImplementedError(
            "Implementacja 2D RoPE (Model C) jest głównym celem badawczym kolejnego etapu (Checkpoint 2)."
        )

    model = ASTForAudioClassification.from_pretrained(MODEL_NAME)
    
    # 1. Przycięcie osi czasu APE z 1024 do max_length (398 klatek daje 39 kafelków)
    if max_length != 1024:
        # Wyliczamy nową liczbę kafelków w osi czasu: (398 - 16) // 10 + 1 = 39
        t_new = (max_length - 16) // 10 + 1
        f_dim = 12

        orig_pos = model.audio_spectrogram_transformer.embeddings.position_embeddings.data # (1, 1214, 768)
        cls_dist = orig_pos[:, :2, :] # (1, 2, 768) - tokeny specjalne [CLS] i [DIST]
        patches = orig_pos[:, 2:, :]   # (1, 1212, 768)

        # Siatka 2D: (1, F=12, T=101, 768)
        patches_grid = patches.view(1, f_dim, 101, -1)
        # Przycinamy czas do t_new (39 kafelków):
        patches_cut = patches_grid[:, :, :t_new, :] # (1, 12, 39, 768)
        new_patches = patches_cut.reshape(1, f_dim * t_new, -1) # (1, 468, 768)

        new_pos_embed = torch.cat([cls_dist, new_patches], dim=1) # (1, 470, 768)
        model.audio_spectrogram_transformer.embeddings.position_embeddings = nn.Parameter(new_pos_embed)
        model.config.max_length = max_length

    # 2. Wymiana głowicy klasyfikacyjnej na 4 klasy
    model.classifier.dense = nn.Linear(model.config.hidden_size, num_classes)
    model.num_labels = num_classes

    model.to(device)
    return model


# ==============================================================================
# PLANOWANE NA CHECKPOINT 2: 2D RoPE (Rotary Position Embeddings)
# Poniższy prototyp stanowi zalążek implementacji Modelu C, który będzie
# rozwijany, integrowany z uwagą Transformera i testowany w kolejnym etapie.
# ==============================================================================
#
# def get_2d_rope(d_head, H, W, base=10000.0):
#     d_half = d_head // 2
#     inv_freq_h = 1.0 / (base ** (torch.arange(0, d_half, 2).float() / d_half))
#     inv_freq_w = 1.0 / (base ** (torch.arange(0, d_half, 2).float() / d_half))
#     pos_h = torch.arange(H).float()
#     pos_w = torch.arange(W).float()
#     angles_h = torch.einsum('i, j -> ij', pos_h, inv_freq_h)
#     angles_w = torch.einsum('i, j -> ij', pos_w, inv_freq_w)
#     grid_angles_h = angles_h[:, None, :].expand(H, W, -1)
#     grid_angles_w = angles_w[None, :, :].expand(H, W, -1)
#     grid_angles = torch.cat([grid_angles_h, grid_angles_w], dim=-1)
#     seq_angles = grid_angles.reshape(H * W, d_head // 2)
#     cos = torch.repeat_interleave(torch.cos(seq_angles), 2, dim=-1)
#     sin = torch.repeat_interleave(torch.sin(seq_angles), 2, dim=-1)
#     return cos, sin
#
# def rotate_half(x):
#     x1 = x[..., 0::2]
#     x2 = x[..., 1::2]
#     return torch.stack((-x2, x1), dim=-1).flatten(-2)
#
# def apply_2d_rope(x, cos, sin):
#     return (x * cos) + (rotate_half(x) * sin)

