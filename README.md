# Clasificación multimodal mediante Deep Learning

Proyecto experimental de aprendizaje profundo orientado a la integración de información visual y textual mediante redes neuronales convolucionales, recurrentes y estrategias de fusión multimodal.

## Descripción

El proyecto estudia la combinación de representaciones visuales obtenidas mediante una CNN y representaciones textuales obtenidas mediante una LSTM.

Se comparan diferentes estrategias de fusión para resolver una tarea de clasificación conjunta de cuatro clases, utilizando los datasets Fashion-MNIST e IMDB Reviews.

## Objetivos

- Implementar modelos independientes de clasificación visual y textual.
- Optimizar hiperparámetros mediante experimentación controlada.
- Extraer representaciones profundas de ambas modalidades.
- Implementar estrategias de concatenación, MLP y atención.
- Comparar modelos unimodales y multimodales.
- Evaluar resultados mediante métricas de clasificación.
- Analizar errores, limitaciones y oportunidades de mejora.

## Datasets

### Fashion-MNIST

- 70.000 imágenes.
- 10 categorías de prendas, calzado y accesorios.
- Resolución de 28 x 28 píxeles.
- Imágenes en escala de grises.

![Fashion MNIST](images/fashion_mnist.png)

### IMDB Reviews

- 50.000 reseñas cinematográficas originales.
- 49.578 reseñas después del procesamiento.
- Clasificación de sentimientos positivos y negativos.
- Vocabulario máximo de 10.000 tokens.
- Secuencias de 200 tokens.

## Metodología

1. Análisis exploratorio de datos.
2. Limpieza y preprocesamiento.
3. Separación de entrenamiento, validación y prueba.
4. Entrenamiento independiente de CNN y LSTM.
5. Optimización de hiperparámetros.
6. Extracción de características.
7. Generación de pares multimodales sintéticos.
8. Entrenamiento de estrategias de fusión.
9. Evaluación comparativa.
10. Análisis de errores y conclusiones.

## Arquitecturas neuronales

### CNN

Red neuronal convolucional utilizada para la clasificación de imágenes.

- Bloques convolucionales de 32 y 64 filtros.
- Batch Normalization.
- Max Pooling.
- Dropout.
- Representación visual de 128 dimensiones.
- Clasificación original de 10 categorías.

![Experimentos CNN](images/cnn_experiments.png)

### LSTM

Red neuronal recurrente utilizada para el procesamiento de texto.

- Embedding de 64 dimensiones.
- LSTM de 32 unidades.
- Capa densa de 64 unidades.
- Dropout.
- Representación textual de 64 dimensiones.
- Clasificación binaria de sentimientos.

![Experimentos LSTM](images/lstm_experiments.png)

## Arquitectura multimodal

```mermaid
flowchart TD
    A[Imagen Fashion-MNIST] --> B[CNN]
    C[Reseña IMDB] --> D[LSTM]
    B --> E[128 características visuales]
    D --> F[64 características textuales]
    E --> G[Fusión multimodal]
    F --> G
    G --> H[Clasificación conjunta]
    H --> I[Cuatro clases]
```

## Estrategias de fusión

| Estrategia | Descripción |
|---|---|
| Solo imagen | Control unimodal visual |
| Solo texto | Control unimodal textual |
| Concatenación | Unión directa de características |
| MLP | Fusión mediante capas densas |
| Atención | Ponderación aprendida de ambas modalidades |

La tarea conjunta considera cuatro categorías:

- Ropa y sentimiento negativo.
- Calzado o accesorio y sentimiento negativo.
- Ropa y sentimiento positivo.
- Calzado o accesorio y sentimiento positivo.

## Experimentación

Se evaluaron cinco configuraciones de hiperparámetros para cada extractor neuronal, considerando tasa de aprendizaje, tamaño de lote y número máximo de épocas.

Se utilizaron Adam, Early Stopping y F1 macro de validación como criterio de selección de configuraciones.

![Curvas de validación](images/fusion_validation_curves.png)

## Resultados de los modelos independientes

| Modelo | Accuracy de prueba | F1 macro de prueba |
|---|---:|---:|
| CNN | 91,84% | 91,90% |
| LSTM | 86,86% | 86,85% |

Estos resultados corresponden a tareas independientes y no son directamente comparables con la clasificación conjunta de cuatro clases.

## Resultados multimodales

### Evaluación de prueba

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| Solo imagen | 50,34% | 48,88% | 49,85% | 45,29% |
| Solo texto | 52,17% | 26,09% | 43,66% | 32,66% |
| Concatenación | 86,86% | 86,94% | 86,87% | 86,87% |
| MLP | 86,77% | 86,77% | 86,71% | 86,72% |
| Atención | 86,89% | 86,87% | 86,84% | 86,84% |

![Resultados multimodales](images/fusion_test_results.png)

El modelo de atención fue seleccionado mediante F1 macro de validación y alcanzó un Accuracy de 86,89% sobre 7.437 pares de prueba.

La mejora observada frente al mejor control unimodal fue de 34,72 puntos porcentuales de Accuracy.

Las diferencias entre las estrategias multimodales fueron pequeñas. La concatenación obtuvo un F1 macro de prueba ligeramente superior al modelo de atención.

## Matrices de confusión

### CNN

![Matriz CNN](images/cnn_confusion_matrix.png)

### LSTM

![Matriz LSTM](images/lstm_confusion_matrix.png)

### Fusión mediante atención

![Matriz de atención](images/attention_confusion.png)

## Resultados experimentales

Los resultados detallados se encuentran disponibles en formato CSV:

- [Experimentos CNN](results/cnn_experiments.csv)
- [Experimentos LSTM](results/lstm_experiments.csv)
- [Distribución de pares](results/pair_distribution.csv)
- [Validación multimodal](results/fusion_validation.csv)
- [Prueba multimodal](results/fusion_test.csv)

## Tecnologías utilizadas

- Python
- TensorFlow
- Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab
- Jupyter Notebook
- Git y GitHub

## Estructura del repositorio

```text
multimodal-deep-learning/
├── notebooks/
│   └── multimodal_classification.ipynb
├── images/
├── results/
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproducción del proyecto

1. Clonar el repositorio.
2. Abrir el Notebook en Google Colab.
3. Seleccionar un entorno de ejecución con GPU.
4. Ejecutar las celdas en orden.
5. Cargar el dataset IMDB Reviews en formato CSV o ZIP cuando sea solicitado.
6. Entrenar los modelos y revisar los resultados.

Fashion-MNIST se descarga automáticamente mediante Keras.

El dataset IMDB utilizado no se distribuye dentro de este repositorio.

## Limitaciones

- Los pares de imágenes y textos fueron generados artificialmente.
- Las reseñas cinematográficas no describen las prendas.
- La tarea evalúa la integración de señales independientes y no su correspondencia semántica.
- Los controles unimodales disponen de información incompleta para resolver la clasificación conjunta.
- Las diferencias entre estrategias de fusión no establecen superioridad estadística.
- Los pesos de atención no constituyen explicaciones causales.
- Los resultados pueden variar al repetir el entrenamiento.

## Mejoras futuras

- Utilizar datasets con correspondencia semántica real entre imágenes y textos.
- Explorar arquitecturas multimodales preentrenadas.
- Implementar mecanismos de atención cruzada.
- Realizar experimentos con múltiples semillas.
- Incorporar técnicas de interpretabilidad.
- Evaluar la generalización en otros dominios.

## Conclusiones

La integración de características visuales y textuales permitió mejorar el rendimiento frente a los controles unimodales en la tarea conjunta experimental.

Las estrategias de concatenación, MLP y atención presentaron resultados competitivos, destacando la importancia de la selección de modelos, el diseño experimental y la evaluación independiente.

## Referencias

- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow](https://www.tensorflow.org/)
- [Keras](https://keras.io/)
- [Scikit-learn](https://scikit-learn.org/)
- IMDB Reviews, dataset proporcionado para la asignatura.

## Autora

**Lucía Salazar**

Ingeniería en Informática — Desarrollo de Software

Duoc UC | Chile | 2026

Proyecto académico desarrollado individualmente en la asignatura Deep Learning.
