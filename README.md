# Clúster RPC de inferencia LLM — Perfil B

Prototipo reproducible para emular una partición de un modelo causal pequeño en dos etapas y medir el tráfico de activaciones entre ellas por HTTP RPC. La demostración está pensada para ejecutarse con CPU en Google Colab, con un modelo diminuto y solicitudes sintéticas.

## Límite de privacidad

Google Colab ejecuta el código en infraestructura remota. Por tanto, esta demostración **no garantiza que datos financieros permanezcan en infraestructura local** y no debe recibir datos confidenciales. Solo usa un texto sintético fijo, no registra cuerpos de solicitudes y limita el RPC a `127.0.0.1` con una clave aleatoria. Para Andina AI, los nodos de inferencia y el cliente deben ejecutarse dentro de la infraestructura privada aprobada; la emulación de Colab sirve únicamente para revisar el flujo y estimar métricas de una prueba pequeña.

La emulación fuerza el paso por dos shards de capas con una llamada HTTP entre ellos, pero ambos shards residen en un solo runtime Colab. No demuestra disponibilidad multi-nodo, seguridad de red entre hosts, escalabilidad ni cumplimiento de privacidad de una instalación real. No hay TLS en loopback; un despliegue en red debe añadir TLS mutuo, autenticación gestionada, aislamiento de red y controles operativos antes de aceptar datos reales.

## Archivos

- `notebooks/perfil_b_colab.ipynb`: instalación, emulación RPC, medición, verificación SLO parametrizada y cálculo TCO en COP.
- `cluster_llm/demo.py`: implementación de las dos etapas RPC y medición.
- `cluster_llm/evaluation.py`: evaluación SLO y TCO (COP), comprobable sin cargar el modelo.
- `requirements.txt`: dependencias del demo.

## Ejecución en Colab

Abre `notebooks/perfil_b_colab.ipynb` en Colab y ejecuta las celdas en orden:

1. Clonar el repositorio e instalar dependencias.
2. Ejecutar la emulación sintética RPC (5 solicitudes, hasta 8 tokens por solicitud).
3. Introducir los SLO acordados por el proyecto en milisegundos y evaluar p95/p99.
4. Sustituir los campos de TCO por cotizaciones y supuestos aprobados en COP; revisar costo mensual local, costo equivalente de nube, ahorro neto y volumen de equilibrio.

La primera celda descarga dependencias y un modelo público muy pequeño; no descarga ni envía datos de Andina AI. El primer arranque tarda más por la instalación y descarga del modelo. El texto generado es solo una salida de humo, no una respuesta financiera válida.

## Interpretación y pendientes

El notebook calcula métricas observadas en el runtime disponible, pero no declara cumplimiento SLO si los límites no se rellenan. Las referencias `[2]`, `[3]`, `[4]` y `[6]` mencionadas en el enunciado y sus umbrales no venían en el repositorio; hacen falta para convertir esta emulación en una evaluación trazable. El TCO depende de cotizaciones reales (hardware, energía, operación, costos de nube, vida útil y volumen). Los resultados de Colab no son una cotización ni una medición de producción.
