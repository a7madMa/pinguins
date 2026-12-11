# Clasificador de pingüinos 🐧

Proyecto de la **Tasca avaluable CE_5073 3.1** del módulo *Programació d'intel·ligència artificial* (IEDIB).

He hecho un clasificador que predice la especie de un pingüino (**Adelie**, **Chinstrap** o **Gentoo**) a partir de sus medidas, con el dataset del archipiélago Palmer. Entreno cuatro modelos, los guardo con pickle y los despliego con Flask para poder hacer predicciones desde un cliente.

## Modelos

| Ruta | Modelo | Precisión (datos de prueba) |
|---|---|---|
| `/predict/lr` | Regresión logística | 100% |
| `/predict/svm` | SVM (Support Vector Machine) | 100% |
| `/predict/dt` | Árbol de decisión | 97% |
| `/predict/knn` | KNN (k-Nearest Neighbours) | 100% |

## Estructura del proyecto

```
pinguins/
├── models/                    # Modelos entrenados (pickle)
│   ├── lr.pck
│   ├── svm.pck
│   ├── dt.pck
│   └── knn.pck
├── notebooks/
│   ├── entrenamiento.ipynb    # Preparación de datos y entrenamiento
│   └── cliente.ipynb          # Peticiones al servidor
├── app_pinguinos.py           # Servidor Flask
├── servicio_prediccion.py     # Función que hace la predicción
└── environment.yml            # Entorno de Conda
```

## Preparación de los datos

- Cargo el dataset con `sns.load_dataset("penguins")` y borro las filas con valores NA (quedan 333 pingüinos).
- La variable objetivo es `species`, que paso a número (Adelie = 0, Chinstrap = 1, Gentoo = 2).
- Divido los datos en un 80% para entrenar y un 20% para la prueba.
- Las variables categóricas (`island`, `sex`) las codifico con one-hot usando un `DictVectorizer`.
- Las variables numéricas (`bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`) las normalizo con un `StandardScaler` ajustado solo con los datos de entrenamiento.
- Cada modelo se guarda junto con el `DictVectorizer` y el `StandardScaler`, porque hacen falta para transformar un pingüino nuevo.

## Cómo ejecutarlo

**1. Crear el entorno de Conda**

```
conda env create -f environment.yml
conda activate pinguins
```

**2. Entrenar los modelos** (opcional, ya están en `models/`)

Ejecutar el cuaderno `notebooks/entrenamiento.ipynb` con el kernel `pinguins`.

**3. Arrancar el servidor**

Desde la raíz del proyecto:

```
python app_pinguinos.py
```

El servidor se queda escuchando en `http://127.0.0.1:8000`.

**4. Hacer peticiones**

Ejecutar el cuaderno `notebooks/cliente.ipynb`, o enviar una petición POST con los datos de un pingüino en JSON. Por ejemplo, con curl desde cmd:

```
curl --request POST "http://127.0.0.1:8000/predict/lr" --header "Content-Type: application/json" --data-raw "{\"island\": \"Torgersen\", \"bill_length_mm\": 39.1, \"bill_depth_mm\": 18.7, \"flipper_length_mm\": 181.0, \"body_mass_g\": 3750.0, \"sex\": \"Male\"}"
```

Respuesta:

```json
{
  "especie": "Adelie",
  "modelo": "lr",
  "probabilidad": 0.9993854093513976
}
```

## Tecnologías

Python 3.13 · Conda · pandas · scikit-learn · seaborn · Flask · Jupyter · Visual Studio Code

## Autor

Ahmad Mawasli Habbal
