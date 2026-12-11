import pandas as pd

nombres_especies = ['Adelie', 'Chinstrap', 'Gentoo']
numericas = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']


def predecir_pinguino(pinguino, dv, escalador, modelo):
    # Paso los datos del pingüino a un DataFrame
    df = pd.DataFrame([pinguino])
    # Escalo las numéricas con el mismo escalador del entrenamiento
    df[numericas] = escalador.transform(df[numericas])
    # One-hot con el mismo DictVectorizer
    x = dv.transform(df.to_dict(orient='records'))
    # Predicción y probabilidad de la especie predicha
    clase = int(modelo.predict(x)[0])
    probabilidad = float(modelo.predict_proba(x)[0][clase])
    return nombres_especies[clase], probabilidad