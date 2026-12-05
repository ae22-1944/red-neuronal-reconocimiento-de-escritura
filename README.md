# Reconocimiento de Dígitos con Redes Neuronales

Red neuronal desarrollada con **TensorFlow/Keras**, entrenada utilizando el conjunto de datos **MNIST** y probada con imágenes de dígitos escritos a mano.

## Funcionamiento

El proyecto realiza los siguientes pasos:

1. **Entrenamiento:** Carga el conjunto de datos MNIST y entrena una red neuronal con una capa de entrada, dos capas ocultas y una capa de salida de 10 neuronas (una por cada dígito).
2. **Evaluación:** Evalúa el rendimiento de la red utilizando el conjunto de prueba oficial de MNIST.
3. **Preprocesamiento:** Procesa imágenes propias ubicadas en las carpetas `0-9` dentro del directorio `mis_digitos_1944`, situado junto a este archivo.
4. **Predicción:** Analiza cada imagen y muestra:
   - Imagen procesada.
   - Etiqueta real.
   - Etiqueta predicha.
   - Probabilidad de la predicción.

## Instalación y uso

### 1. Crear y activar un entorno virtual

```bash
python3 -m venv .venv
```

**Windows:**
```bash
.venv\Scripts\activate
```

**Linux / macOS:**
```bash
source .venv/bin/activate
```

### 2. Instalar las dependencias

```bash
pip install -r requirements.txt
```

### 3. Ejecutar el proyecto

```bash
python3 main.py
```
