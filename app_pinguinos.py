import pickle
from flask import Flask, jsonify, request
from servicio_prediccion import predecir_pinguino

app = Flask('pinguinos')

# Cargo los cuatro modelos (cada uno con su dv y su escalador)
modelos = {}
for nombre in ['lr', 'svm', 'dt', 'knn']:
    with open(f'models/{nombre}.pck', 'rb') as f:
        modelos[nombre] = pickle.load(f)


# Una ruta para cada modelo: /predict/lr, /predict/svm, /predict/dt, /predict/knn
@app.route('/predict/<nombre_modelo>', methods=['POST'])
def predecir(nombre_modelo):
    if nombre_modelo not in modelos:
        return jsonify({'error': 'Modelo no encontrado'}), 404
    pinguino = request.get_json()
    dv, escalador, modelo = modelos[nombre_modelo]
    especie, probabilidad = predecir_pinguino(pinguino, dv, escalador, modelo)
    return jsonify({
        'modelo': nombre_modelo,
        'especie': especie,
        'probabilidad': probabilidad
    })


if __name__ == '__main__':
    app.run(debug=True, port=8000)