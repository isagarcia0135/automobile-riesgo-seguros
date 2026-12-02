# 🚗 Caso Automobile: clasificación de riesgo de seguros

Proyecto de aprendizaje automático que clasifica el riesgo de un automóvil como **alto** o **bajo/normal** antes de emitir una póliza, aplicando la metodología **CRISP-DM**.

## 🎯 Objetivo

Las aseguradoras necesitan estimar qué tan riesgoso es un vehículo para definir tarifas de prima y condiciones de cobertura. Este proyecto construye un modelo que predice ese riesgo a partir de las características del auto, usando el dataset *Automobile* de UCI (205 autos, 26 columnas).

La variable objetivo es `symboling_binario`: 1 si `symboling > 0` (riesgo alto) y 0 en caso contrario.

## 🔄 Metodología (CRISP-DM, etapas 1 a 4)

1. **Comprensión del negocio.**
2. **Comprensión de los datos:** diccionario de datos, más de 40 gráficos univariados y bivariados, hipótesis y tablas de contingencia.
3. **Limpieza y feature engineering:** imputación (incluye `IterativeImputer`), winsorización, agrupación de marcas poco frecuentes (`RareMakeGrouper`), `ColumnTransformer` y filtro de correlación, todo dentro de un pipeline para evitar fuga de datos.
4. **Modelado y evaluación:**
   - Análisis de clusters (codo y silueta).
   - Seis modelos: DecisionTree, RandomForest, KNN, SVM, MLP y Naive Bayes.
   - Prueba de SMOTE y optimización de hiperparámetros con **Optuna**.
   - Stacking, ajuste de threshold y evaluación de sobreajuste.
   - Explicabilidad con **SHAP** y **LIME**.

## 📊 Resultados

Partición estratificada: 164 autos de entrenamiento y 41 de prueba.

| Modelo | Balanced accuracy en CV (5 folds) |
|--------|-----------------------------------|
| **RandomForest** | **0.930 ± 0.038** |
| DecisionTree | 0.888 ± 0.064 |
| SVM | 0.860 ± 0.084 |
| MLP | 0.820 |
| KNN | 0.806 |
| Naive Bayes | 0.706 |

- Tras Optuna, el **RandomForest** sigue primero (0.912 ± 0.050). KNN sube de 0.806 a 0.907.
- **Modelo final:** RandomForest con `max_depth=9` y threshold 0.5. En prueba logra accuracy 0.88 (36 de 41 autos) y recall 1.00 para la clase de riesgo alto.
- Variables más influyentes: `num_of_doors`, `wheel_base`, `height`, `normalized_losses` y `bore`.
- SMOTE y el stacking no mejoraron el resultado.

📄 La elección del modelo está justificada en [`docs/justificacion_random_forest.docx`](docs/justificacion_random_forest.docx), incluyendo por qué se prefirió sobre DecisionTree y KNN, y las limitaciones del análisis.

## ⚠️ Limitaciones

- El conjunto de prueba es pequeño (41 autos): cada auto equivale a 2.4 puntos porcentuales, así que las diferencias entre los mejores modelos no son concluyentes.
- Los scores posteriores a Optuna son algo optimistas, porque la misma validación cruzada sirvió para elegir hiperparámetros.
- `symboling` es una calificación actuarial histórica: el modelo aprende asociaciones, no causas del riesgo.


## 🛠️ Tecnologías

Python · pandas · NumPy · scikit-learn · imbalanced-learn · Optuna · SHAP · LIME · Matplotlib · Seaborn · Google Colab

## ▶️ Cómo ejecutar

1. Abre `notebooks/caso_automobile.ipynb` en [Google Colab](https://colab.research.google.com/).
2. Ejecuta las celdas en orden. El dataset se descarga automáticamente con `ucimlrepo`.
3. El notebook guarda el modelo en Google Drive, por lo que te pedirá montar tu Drive.

## 👥 Autores

- Ana María Vélez Ramírez
- Juan José Galvis Copete
- Isabella García Gómez

**Universidad del Quindío** · Ingeniería de Sistemas
