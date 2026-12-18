---
license: mit
tags:
- bf16
- dequantized
- devstral-2
- 123b
- instruct
- spanish
- multilingual
- text-generation
- pytorch
- transformers
- converted-from-fp8
- verified
- no-nan
- no-inf
---

# Devstral-2-123B-Instruct-2512-BF16

![Mistral AI](https://img.shields.io/badge/Mistral-AI-4A154B?style=flat-square&logo=mistralai&logoColor=white)
![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-yellow.svg)
![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15.0%2B-orange.svg)
![Transformers](https://img.shields.io/badge/Transformers-5.0.0rc0%2B-green.svg)

## 📌 Descripción

Este repositorio contiene la versión **decuantizada en BF16** del modelo **Devstral 2 123B Instruct 2512**, originalmente publicado en [FP8_E4M3](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512) por **Mistral AI**.

El proceso de conversión ha sido **rigurosamente verificado** para garantizar:

- ✅ **Integridad de los pesos**: todos los tensores han sido convertidos correctamente de FP8 a BF16.
- ✅ **Ausencia de valores no finitos**: 0 NaN y 0 Inf en los 616 tensores convertidos.
- ✅ **Consistencia numérica**: error relativo máximo de **0.358%** en la comparación con la referencia en fp32.
- ✅ **Generación coherente**: el modelo produce salidas válidas y coherentes en pruebas de generación.

## 🔧 Autor y Atribución

- **Autor de la conversión a BF16**: **Erik Crespo Pera**
- **Colaborador de**: **TOWINIA**
- **Modelo base**: [mistralai/Devstral-2-123B-Instruct-2512](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512) (revisión `9e1ea36ef022e0eeee598f0edbd27a54b8e09334`).
- **Licencia**: **Modified MIT** (heredada del modelo base de Mistral AI).

> ⚠️ **Aviso importante**: Este modelo **no ha sido desplegado en nuestra infraestructura**. Se proporciona como un recurso para la comunidad, pero su despliegue y uso en producción deben ser validados por el usuario final. Se recomienda probar el modelo en un entorno controlado antes de su uso en aplicaciones críticas.

## 🚀 Uso

### Requisitos

- **Python**: 3.8 o superior.
- **PyTorch**: 2.15.0 o superior.
- **Transformers**: 5.0.0rc0 o superior.
- **Safetensors**: recomendado para la carga eficiente de los pesos.
- **Hardware**: GPU compatible con **BF16** (ej: NVIDIA A100, H100, RTX 4090, etc.) y **al menos 250 GB de espacio en disco** para almacenar el modelo.

Instala las dependencias con:

```bash
pip install torch==2.15.0 transformers==5.0.0rc0 safetensors
```

### Carga del modelo

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Cargar el modelo y el tokenizador
model = AutoModelForCausalLM.from_pretrained(
    "tu-usuario/Devstral-2-123B-Instruct-2512-BF16",
    torch_dtype=torch.bfloat16,  # Usar BF16
    device_map="auto",           # Distribuir automáticamente en GPUs
    trust_remote_code=True       # Requerido para algunos modelos
)

tokenizer = AutoTokenizer.from_pretrained("tu-usuario/Devstral-2-123B-Instruct-2512-BF16")

# Ejemplo de generación
prompt = "Explica el concepto de inteligencia artificial en términos simples."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(
    **inputs,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.15,      # Temperatura recomendada para este modelo
    top_p=0.9,
    repetition_penalty=1.1
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

### Ejemplo con pipeline

```python
from transformers import pipeline
import torch

pipe = pipeline(
    "text-generation",
    model="tu-usuario/Devstral-2-123B-Instruct-2512-BF16",
    torch_dtype=torch.bfloat16,
    device_map="auto"
)

result = pipe(
    "¿Cuál es la capital de Francia?",
    max_new_tokens=50,
    temperature=0.15,
    do_sample=True
)

print(result[0]["generated_text"])
```

### Configuración recomendada

| Parámetro | Valor recomendado | Descripción |
|-----------|-------------------|-------------|
| `torch_dtype` | `torch.bfloat16` | Usar precisión BF16. |
| `device_map` | `"auto"` | Distribuir automáticamente en GPUs. |
| `temperature` | `0.15` | Temperatura para generación. |
| `max_new_tokens` | `256` | Longitud máxima de la salida. |
| `do_sample` | `True` | Habilitar muestreo. |
| `top_p` | `0.9` | Nucleus sampling. |
| `repetition_penalty` | `1.1` | Penalización de repeticiones. |

## 📊 Detalles Técnicos

### Proceso de conversión

- **Fuente**: modelo oficial en FP8_E4M3 de Mistral AI (revisión `9e1ea36`).
- **Fórmula de conversión**:

  ```
  W_bf16 = W_fp8 × weight_scale_inv
  ```

  donde `W_fp8` es el tensor en FP8 y `weight_scale_inv` es su escala asociada (escalar, por tensor).
- **Conversión shard a shard**: cada uno de los 27 shards se procesó de forma independiente para evitar problemas de memoria.

### Verificación

- **Estructural**: índice coherente con los shards generados.
- **Numérica**: comparación con referencia en fp32 (error relativo máximo: 0.358%).
- **NaN/Inf**: escaneo completo de los 616 tensores convertidos (0 NaN, 0 Inf).
- **Generación**: prueba con un prompt simple (ej: "La capital de Francia es" → " París").

### Estadísticas del modelo

| Métrica | Valor |
|---------|-------|
| Tamaño total | ∼250 GB |
| Número de shards | 27 |
| Pesos FP8 convertidos | 616 |
| Tensores copiados | 179 |
| Escalas descartadas | 1232 |
| Error relativo máximo | 0.358% |
| NaN/Inf detectados | 0 |
| Formato de los pesos | BF16 |

### Archivos incluidos

| Archivo | Descripción |
|---------|-------------|
| `model.safetensors.index.json` | Índice de los shards del modelo. |
| `config.json` | Configuración del modelo (revisión `9e1ea36`). |
| `generation_config.json` | Configuración de generación. |
| `tokenizer.json` | Tokenizador (revisión `9e1ea36`). |
| `tekken.json` | Tokenizador (revisión `9e1ea36`). |
| `tokenizer_config.json` | Configuración del tokenizador. |
| `chat_template.jinja` | Plantilla de chat. |
| `MANIFIESTO.txt` | Hashes SHA256 de los 27 shards. |
| `model-*-of-00027.safetensors` | Shards del modelo (27 en total). |

### Hashes SHA256

Los hashes SHA256 de los 27 shards están disponibles en el archivo `MANIFIESTO.txt`. Ejemplo:

```
11ded27dffc24b65a248e2509057b0482ea29bf197ebceaa1d5ba9d6b80044d2  model-00001-of-00027.safetensors
bdfecc12683f6a231b82a7e44ee7d691d17e25bbea9420bed1b91e28a71891f3  model-00002-of-00027.safetensors
ca5b1bc6eed3874985a8ec8741c8c3940a6832d91c3381e1fbf71ea6d86a2c08  model-00003-of-00027.safetensors
933ee61a922d17d219654978df754810866bac7b1e98f97248693ba3ea57cd48  model-00004-of-00027.safetensors
3f3f3b8b5f5b232ed2a7b00cea09a9fbb72a6dd11b3325bf4cdeea09cf7d3f7e  model-00005-of-00027.safetensors
08f0d2f4f0a1d7bdfa07c0d684ea6b308fdfe01ac5b8ce70d0147c562a480369  model-00006-of-00027.safetensors
8d79a4572d4d864b1d683ded3372f8698191573dc8766e8aad57c55e36460d60  model-00007-of-00027.safetensors
5821988313855cdc392dd8f75fe17b3baf71a6e504b667dfd298a0b969adf0f4  model-00008-of-00027.safetensors
a5dea15c8945a6910ec6459c7dda597d80851772711df7f2849b4c9050030daf  model-00009-of-00027.safetensors
53d25d6ee912fe875b67864fef53fbff815b2c85e53a1b9a08ddea258b079646  model-00010-of-00027.safetensors
e2944f4defc9dd74068095e62bb27fe31d2f68035025e4dc37e0fd51ebc55ceb  model-00011-of-00027.safetensors
6e8e7b09da6828e2960e28d877a5e281e15b7a850a66ce1118c6a9e5b8f2ccc6  model-00012-of-00027.safetensors
0fbfaa17e12528be5788b750d9b5ef77416c77abe49a3ee02a5d34e6451bc82a  model-00013-of-00027.safetensors
ad12741f6c72743e41bf00c29f5ae0f72b7473e652db9bafecc966b73746a592  model-00014-of-00027.safetensors
22dae9460e0615bf8371e61977598a37ee84e1307c8bdae968c007cd3d18a148  model-00015-of-00027.safetensors
87368bd3f11cf28e775ed8df0aa5402c7bad4f3984f3805f01c6d9a90e707fa0  model-00016-of-00027.safetensors
a343a1716503faa88048f4195adc140231bfb04b0b98b95ab985cb18635bf0ec  model-00017-of-00027.safetensors
663e7dc830efacadd5aec14e8e14bfdfad5a14c7db6002f702315980b7a8ea86  model-00018-of-00027.safetensors
27e7cc2be409b7d4a34a393fd13f75d86df510c116ce2a5deb27654154e9aca6  model-00019-of-00027.safetensors
389f6d283c4b152d645cd4405f70c3e2e8f09d623f3b4d74d51823a9ca539cdb  model-00020-of-00027.safetensors
4f74e3a3f5f9b841634f165bc3cd5bf37e30da31bbf5280d2a68a49d2b5a0147  model-00021-of-00027.safetensors
32575de11cf7b7c72baa9bf72d67f217169c127016ce9a4c788e18e68c95fab5  model-00022-of-00027.safetensors
a805ce6935349bc911fb6c51d4b1cb9731f7c3b3f62bfcea188e3d6b493fd9ff  model-00023-of-00027.safetensors
8d24b41477c7f6aca302e637925437f95044cda78cb26b8112763d5ba4bb1648  model-00024-of-00027.safetensors
366938c60f2a1383dc9d98115e83e833ea46aca28955e6e116e03f5b730ed783  model-00025-of-00027.safetensors
7d94e6d151299ce1af69f6cceacb261858bad12c959b7457e6a5d006ed46d95d  model-00026-of-00027.safetensors
1321bdcc2da0cb311eca11d8e489997b5f652449c997e611e3c8f6ca017c83e3  model-00027-of-00027.safetensors
...
```

## 🔍 Limitaciones

- **Requisitos de hardware**: el modelo requiere ∼250 GB de espacio en disco y una GPU compatible con BF16. No es compatible con hardware que no soporte BF16 (ej: GPUs antiguas como GTX 1080).
- **Memoria de la GPU**: para cargar el modelo completo en una sola GPU se recomienda al menos 240 GB de VRAM (ej: 2x NVIDIA RTX 6000 Blackwell con 96 GB cada una en modo tensor parallel). Si la GPU no tiene suficiente memoria, usa `device_map="auto"` para distribuir el modelo en varias GPUs o en CPU.
- **Rendimiento**: el modelo en BF16 puede ser más lento que el original en FP8 en hardware optimizado para FP8 (ej: NVIDIA H100). Se recomienda probar el rendimiento en el entorno de destino antes de usarlo en producción.
- **Precisión**: la conversión a BF16 introduce un pequeño error de redondeo (error relativo máximo: 0.358%). En la mayoría de los casos, esto no afecta significativamente la calidad de las salidas.

## 📜 Licencia

Este modelo se distribuye bajo la licencia **Modified MIT**, heredada del modelo base de Mistral AI. Consulta el archivo LICENSE del repositorio original para más detalles.

**Atribución**: si usas este modelo, por favor cita el trabajo original de Mistral AI y menciona la conversión a BF16 realizada por **Erik Crespo Pera** (TOWINIA).

## 🙌 Reconocimientos

- **Mistral AI**: por el desarrollo y publicación del modelo base Devstral 2 123B Instruct 2512.
- **Comunidad de Hugging Face**: por las herramientas y recursos que hacen posible la conversión y distribución de modelos.

## 📞 Soporte

Este modelo se proporciona sin soporte oficial. Para preguntas o problemas:

- Revisa la documentación de Transformers.
- Consulta los foros de Hugging Face.
- Abre un issue en este repositorio (si está habilitado).
