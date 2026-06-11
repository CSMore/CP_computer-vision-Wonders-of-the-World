# CP_computer-vision-Wonders-of-the-World

Proyecto desarrollado para la asignatura **Computación Paralela y Distribuida** de **LEAD University**.

## Descripción

Este proyecto implementa una Red Neuronal Convolucional (CNN) utilizando **JAX** y **Flax NNX** para clasificar imágenes del dataset **Wonders of the World Image Classification**.

El objetivo principal fue analizar el impacto de diferentes hiperparámetros, configuraciones de precisión numérica y técnicas de regularización sobre el rendimiento de un modelo de visión por computadora ejecutado sobre GPU utilizando compilación JIT.

---

## Tecnologías Utilizadas

* Python 3.11+
* JAX
* Flax NNX
* Optax
* NumPy
* Matplotlib
* Scikit-Learn
* Google Colab (GPU CUDA)

---

## Dataset

**Wonders of the World Image Classification**

Características principales:

* 3,846 imágenes
* 12 clases
* Imágenes RGB
* Resolución de entrada: 64x64 píxeles
* División:

  * Train: 70%
  * Validation: 15%
  * Test: 15%

Clases:

* burj_khalifa
* chichen_itza
* christ_the_reedemer
* eiffel_tower
* great_wall_of_china
* machu_pichu
* pyramids_of_giza
* roman_colosseum
* statue_of_liberty
* stonehenge
* taj_mahal
* venezuela_angel_falls

---

## Arquitectura del Modelo

La CNN implementada sigue la siguiente estructura:

```text
Conv(3x3)
│
├── BatchNorm
├── ReLU
├── MaxPool(2x2)
│
├── Conv(3x3)
├── BatchNorm
├── ReLU
├── MaxPool(2x2)
│
├── Dense(256)
├── ReLU
│
└── Dense(12)
```

Configuración principal:

* Conv1: 32 filtros
* Conv2: 64 filtros
* Dense: 256 neuronas
* Función de pérdida: Softmax Cross Entropy
* Optimizador: AdamW
* Compilación: JIT mediante XLA
* Early Stopping: paciencia de 5 épocas

---

## Experimentos Realizados

### 1. Impacto del Batch Size

Evaluación de:

* Batch Size = 32
* Batch Size = 64
* Batch Size = 128

Métricas analizadas:

* Validation Accuracy
* Test Accuracy
* Throughput
* Tiempo total de entrenamiento

---

### 2. Impacto del Learning Rate

Evaluación de:

* 1e-2
* 1e-3
* 1e-4

---

### 3. Impacto del Tamaño de la Red

Combinaciones evaluadas:

Filtros:

* 32
* 64
* 128

Capas densas:

* 128
* 256
* 512

---

### 4. Precisión Numérica

Comparación entre:

* float32
* float16
* bfloat16

---

### 5. Weight Decay

Valores evaluados:

* 0
* 1e-5
* 1e-4
* 1e-3

---

### 6. K-Fold Cross Validation

Configuración:

* k = 5

Resultados:

* Mean Accuracy = 0.7786
* Std Dev = 0.0161
* IC 95% = [0.7470, 0.8102]

---

## Mejores Resultados

Mejor configuración encontrada:

```text
Batch Size = 32
Learning Rate = 1e-3
Filters = 32
Dense Units = 256
Weight Decay = 1e-4
Precision = float32
Epochs = 15
```

Resultados:

* Test Accuracy = 77.64%
* K-Fold Mean Accuracy = 77.86%
* Throughput ≈ 2,284 imágenes/segundo

---

## Estructura del Proyecto

```text
CP_computer-vision-Wonders-of-the-World/
│
├── tarea2_jax_cnn.ipynb
├── README.md
├── images/
│   ├── batch_size.png
│   ├── learning_rate.png
│   ├── network_size.png
│   ├── precision.png
│   ├── weight_decay.png
│   ├── confusion_matrix.png
│   └── kfold.png
│
└── report/
    └── Tarea2_ComputerVision.pdf
```

---

## Instalación

```bash
pip install jax flax optax numpy matplotlib scikit-learn pandas
```

---

## Ejecución

Abrir el notebook:

```bash
tarea2_jax_cnn.ipynb
```

o ejecutarlo directamente en Google Colab con aceleración GPU habilitada.

Verificar el acelerador:

```python
import jax

print(jax.devices())
print(jax.device_count())
```

---

## Resultados Destacados

* Accuracy máxima observada: 77.64%
* Clase mejor clasificada: pyramids_of_giza
* Clase más difícil: taj_mahal
* Aceleración aproximada de 8× gracias a JIT
* Batch sizes pequeños mostraron mejor capacidad de generalización
* Weight Decay moderado mejoró el rendimiento del modelo

---

## Autor

Carolina Salas Moreno

LEAD University
Bachillerato en Ingeniería en Ciencia de Datos

Computación Paralela y Distribuida — 2026
