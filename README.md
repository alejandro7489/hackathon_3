# Jebi Mining Analytics

**¿Cómo reconocer un ciclo de carga cuando la pala se mueve y el camión entra y sale de cámara?** En la Jebi Hackathon 2026, el Grupo 03 combinó las señales de movimiento de una pala Hitachi EX-5600 con video de dos cámaras para estudiar sus ciclos de carga.

![Cronología de los ciclos de la pala generada por el prototipo](outputs/chart_timeline_gantt.png)

## Cómo leer el prototipo

1. **Alinear las señales.** El programa estima el desfase entre el movimiento de la imagen y el registro inercial. [Sincronización](solution/align.py)
2. **Contrastar los ciclos.** En cada segmento compara la señal de la pala con la presencia de camiones detectados en video. Registra qué cámara aportó la observación y durante qué parte del segmento apareció un camión. [Procesamiento en Python](solution/main.py) · [Detección visual](solution/vision.py)
3. **Revisar el resultado.** El informe y el panel permiten explorar duraciones y examinar los ciclos individualmente. Para evaluar el acierto en otra operación haría falta contrastar las detecciones con ciclos anotados por una persona. [Panel Streamlit](app_streamlit.py) · [Gráficos del proyecto](outputs/)

## Ejecución con los datos del reto

Con los archivos de entrada autorizados en `inputs/`, ejecuta `bash run.sh`. El proceso genera los resultados en `outputs/`. Después, desde el entorno Python del proyecto, ejecuta `streamlit run app_streamlit.py` para abrir el panel.

[Consigna original, formato de entrada y requisitos de entrega](RETO.md)
