#!/usr/bin/env python3
"""
Script para convertir Devstral-2-123B-Instruct-2512 de FP8_E4M3 a BF16.
Autor: Erik Crespo Pera
Fecha: 2026-12-04
Requisitos:
  - torch >= 2.15.0
  - safetensors
  - transformers >= 5.0.0rc0
"""

import json
import os
import sys
import datetime
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# --- Configuración ---
SRC_DIR = "path/to/Devstral-2-123B-Instruct-2512-FP8"  # Reemplazar por la ruta local del modelo FP8
OUT_DIR = f"Devstral-2-123B-Instruct-2512-BF16_{datetime.datetime.now().strftime('%Y%m%d-%H%M')}"

# --- Validaciones ---
if os.path.exists(OUT_DIR):
    sys.exit(f"ERROR: El directorio de salida {OUT_DIR} ya existe.")

os.makedirs(OUT_DIR, exist_ok=True)

# Cargar índice del modelo FP8
index_path = os.path.join(SRC_DIR, "model.safetensors.index.json")
if not os.path.exists(index_path):
    sys.exit(f"ERROR: No se encontró el índice en {index_path}")

index = json.load(open(index_path))
weight_map = index["weight_map"]
shards = sorted(set(weight_map.values()))

if len(shards) != 27:
    sys.exit(f"ERROR: Se esperaban 27 shards, pero se encontraron {len(shards)}")

print(f"Procesando {len(shards)} shards...")

# --- Conversión shard a shard ---
new_weight_map = {}
n_fp8 = n_copied = n_scales = 0

for shard in shards:
    output_tensors = {}
    with safe_open(os.path.join(SRC_DIR, shard), framework="pt", device="cpu") as f:
        for key in f.keys():
            tensor = f.get_tensor(key)

            # Ignorar escalas (no se incluyen en la salida BF16)
            if key.endswith(("weight_scale_inv", "activation_scale")):
                n_scales += 1
                continue

            # Convertir pesos FP8 a BF16
            if tensor.dtype == torch.float8_e4m3fn:
                scale_key = key.replace(".weight", ".weight_scale_inv")
                scale = f.get_tensor(scale_key)
                if scale.numel() != 1:
                    sys.exit(f"ERROR: La escala para {key} no es escalar (forma: {scale.shape})")

                # Aplicar fórmula: W_bf16 = W_fp8 * weight_scale_inv
                converted = tensor.to(torch.bfloat16) * scale.to(torch.bfloat16)

                # Verificar NaN/Inf
                if torch.isnan(converted).any() or torch.isinf(converted).any():
                    sys.exit(f"ERROR: NaN o Inf detectado en {key}")

                output_tensors[key] = converted.contiguous()
                n_fp8 += 1
            else:
                # Copiar tensores no FP8 (ej: BF16, norm, embeddings)
                output_tensors[key] = tensor
                n_copied += 1

            new_weight_map[key] = shard

    # Guardar shard convertido
    save_file(
        output_tensors,
        os.path.join(OUT_DIR, shard),
        metadata={"format": "pt"}
    )
    print(f"Shard {shard} procesado: {len(output_tensors)} tensores")

# --- Copiar archivos de configuración ---
config_files = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tekken.json",
    "tokenizer_config.json",
    "chat_template.jinja"
]

for file in config_files:
    src = os.path.join(SRC_DIR, file)
    if os.path.exists(src):
        import shutil
        shutil.copy(src, OUT_DIR)
        print(f"Copiado: {file}")

# --- Guardar índice actualizado ---
json.dump(
    {"metadata": index.get("metadata", {}), "weight_map": new_weight_map},
    open(os.path.join(OUT_DIR, "model.safetensors.index.json"), "w"),
    indent=2
)

print(f"\n--- Resumen ---")
print(f"Pesos FP8 convertidos: {n_fp8}")
print(f"Tensores copiados sin cambio: {n_copied}")
print(f"Escalas descartadas: {n_scales}")
print(f"Directorio de salida: {OUT_DIR}")
print("DEBE SALIR: 27 shards escritos, FP8 convertidos > 0, sin NaN/Inf.")
