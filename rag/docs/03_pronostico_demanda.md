# Pronóstico de demanda con series históricas

El pronóstico de demanda estima las ventas futuras a partir del historial. Para
capturar patrones se usan variables de rezago (lag): las ventas de períodos
anteriores (t-1, t-2, t-3) y sus cambios (diferencia y variación porcentual).

Un enfoque frecuente es predecir la DIRECCIÓN del cambio (sube / no sube)
respecto al período anterior, útil para priorizar reabastecimiento aunque no se
estime la magnitud exacta.

Para evitar fuga de datos, las variables deben ser estrictamente históricas: el
valor del período que se quiere predecir nunca puede usarse como entrada. La
evaluación debe respetar el orden temporal: entrenar con períodos antiguos y
probar con los más recientes.

La estacionalidad (semanal, mensual, anual) y las promociones afectan la demanda;
cuando no se modelan explícitamente, aumentan el error del pronóstico.
