import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image

CARPETA_FOTOS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "mis_digitos_1944"
)

np.random.seed(42)
tf.random.set_seed(42)


# 1 Entrenamiento con MNIST
def construir_modelo():
    """Red densa: entrada 784 -> oculta 128 -> oculta 64 -> salida 10."""
    modelo = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(28, 28)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    modelo.compile(
        optimizer="adam",  # hehe
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def entrenar_y_evaluar():
    """Carga MNIST, entrena la red y la evalúa con el conjunto de prueba."""
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    modelo = construir_modelo()
    modelo.summary()

    print("\nEntrenando con MNIST (60 000 imágenes de entrenamiento)...")
    modelo.fit(x_train, y_train, epochs=5, batch_size=32, verbose=2)

    # Evaluación con el conjunto de prueba oficial (10,000 imagenes)
    perdida, precision = modelo.evaluate(x_test, y_test, verbose=0)
    print("\nEvaluación en el conjunto de prueba de MNIST:")
    print(f"  Pérdida:  {perdida:.4f}")
    print(f"  Precisión: {precision * 100:.2f} %")
    return modelo


# 2 Preprocesamiento de las fotos propias
def umbral_otsu(arr):
    """
    Umbral de Otsu: elige el valor de gris que mejor separa el trazo (oscuro
    tras invertir, brillante) del papel. Se calcula sobre el histograma.
    """
    histo, _ = np.histogram(arr, bins=256, range=(0, 256))
    total = arr.size
    suma_total = np.dot(np.arange(256), histo)
    suma_b, peso_b, mejor_var, mejor_t = 0.0, 0, 0.0, 0
    for t in range(256):
        peso_b += histo[t]
        if peso_b == 0:
            continue
        peso_f = total - peso_b
        if peso_f == 0:
            break
        suma_b += t * histo[t]
        media_b = suma_b / peso_b
        media_f = (suma_total - suma_b) / peso_f
        var = peso_b * peso_f * (media_b - media_f) ** 2
        if var > mejor_var:
            mejor_var, mejor_t = var, t
    return mejor_t


def preprocesar_imagen(ruta):
    """
    Convierte una foto a la forma de MNIST:
      - escala de grises
      - inversión si el fondo es claro (MNIST es blanco sobre negro)
      - recorte alrededor del trazo, para que el dígito ocupe la imagen
      - redimensión a 28x28
      - normalización a valores entre 0 y 1
    Devuelve (imagen_28x28_normalizada, imagen_para_mostrar_uint8).
    """
    # escala de grises
    img = Image.open(ruta).convert("L")
    arr = np.array(img, dtype=np.float32)

    # inversion
    bordes = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    if bordes.mean() > 127:
        arr = 255.0 - arr

    umbral = umbral_otsu(arr)
    arr = np.where(arr > umbral, arr, 0.0)

    # recorte
    filas, columnas = np.where(arr > 0)
    if filas.size > 0:
        recorte = arr[
            filas.min() : filas.max() + 1, columnas.min() : columnas.max() + 1
        ]
        lado = int(round(max(recorte.shape) * 28 / 20))
        cuadro = np.zeros((lado, lado), dtype=np.float32)
        y0 = (lado - recorte.shape[0]) // 2
        x0 = (lado - recorte.shape[1]) // 2
        cuadro[y0 : y0 + recorte.shape[0], x0 : x0 + recorte.shape[1]] = recorte
        arr = cuadro

    # redimension a 28x28
    arr = np.array(
        Image.fromarray(arr.astype(np.uint8)).resize((28, 28), Image.BILINEAR),
        dtype=np.float32,
    )

    # normalizacion
    normalizada = arr / 255.0
    return normalizada, arr.astype(np.uint8)


def cargar_fotos(carpeta):
    """Lee las fotos de cada subcarpeta (la carpeta es la etiqueta real)."""
    muestras = []
    for etiqueta in range(10):
        dir_clase = os.path.join(carpeta, str(etiqueta))
        for nombre in sorted(os.listdir(dir_clase)):
            if nombre.lower().endswith((".jpg", ".jpeg", ".png")):
                ruta = os.path.join(dir_clase, nombre)
                normalizada, visible = preprocesar_imagen(ruta)
                muestras.append((ruta, etiqueta, normalizada, visible))
    return muestras


# 3 Predicción sobre las fotos propias
def predecir_y_mostrar(modelo, muestras):
    """Predice cada foto, imprime el resultado y muestra la cuadrícula."""
    entradas = np.stack([m[2] for m in muestras])
    probabilidades = modelo.predict(entradas, verbose=0)

    aciertos = 0
    print(f"\n{'Archivo':<22}{'Real':>6}{'Predicha':>10}{'Probabilidad':>15}")
    print("-" * 53)
    for (ruta, real, _, _), probs in zip(muestras, probabilidades):
        predicha = int(np.argmax(probs))
        prob = float(probs[predicha])
        aciertos += int(predicha == real)
        nombre = os.path.relpath(ruta, CARPETA_FOTOS)
        print(f"{nombre:<22}{real:>6}{predicha:>10}{prob * 100:>14.2f}%")

    total = len(muestras)
    print(f"\nAciertos: {aciertos} de {total} ({aciertos / total * 100:.2f} %)")

    # cuadricula
    columnas = 10
    filas = int(np.ceil(total / columnas))
    fig, ejes = plt.subplots(filas, columnas, figsize=(columnas * 1.6, filas * 1.9))
    ejes = np.array(ejes).reshape(-1)
    for i, ax in enumerate(ejes):
        ax.axis("off")
        if i >= total:
            continue
        _, real, _, visible = muestras[i]
        predicha = int(np.argmax(probabilidades[i]))
        prob = float(probabilidades[i][predicha])
        ax.imshow(visible, cmap="gray")
        color = "green" if predicha == real else "red"
        ax.set_title(
            f"Real: {real}\nPred: {predicha} ({prob * 100:.0f}%)",
            fontsize=8,
            color=color,
        )
    plt.tight_layout()
    plt.show()


def main():
    modelo = entrenar_y_evaluar()
    muestras = cargar_fotos(CARPETA_FOTOS)
    print(f"\nFotos propias cargadas: {len(muestras)}")
    predecir_y_mostrar(modelo, muestras)


if __name__ == "__main__":
    main()
