# Prelab — Perfil B: Qwen2.5-3B-Instruct Q8_0

**Estado:** cálculo preliminar; los datos sin evidencia están marcados como pendientes. Perfil mononodo de Colab: cuatro procesos locales (maestro y hasta tres `rpc-server`). No representa cuatro máquinas físicas. No enviar datos financieros confidenciales a Colab.

## 1. Modelo y descarga

El modelo asignado es Qwen2.5-3B-Instruct en GGUF Q8_0. La configuración oficial informa 36 capas, 16 cabezas de atención, 2 cabezas KV, `hidden_size=2048` y contexto nativo de 32 768 tokens ([configuración oficial](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/config.json)). La tarjeta oficial identifica la licencia Apache-2.0 ([tarjeta del modelo](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)). **La licencia y procedencia del GGUF concreto deben comprobarse en el repositorio que lo distribuya.**

| Dato | Valor / estado |
|---|---|
| Tamaño aproximado indicado por las instrucciones del proyecto | 3.3 GB (decimal; estimación inicial) |
| Tamaño exacto del GGUF auditado en Colab | 3 616 088 480 bytes (3.616 GB decimal; 3.368 GiB) |
| SHA-256 del GGUF auditado en Colab | `6dcc22694c8654b045ec40bbe350212b88893fd9010e8474bae5b19a43578ba1` |
| Repositorio y archivo | [Qwen/Qwen2.5-3B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF), `qwen2.5-3b-instruct-q8_0.gguf`; descarga desde `main`, revisión exacta no registrada |
| Descarga teórica al tamaño exacto a 100 Mbps | 3.61608848 × 8 / 100 = 289.3 s ≈ 4 min 49 s |
| Descarga teórica al tamaño exacto a 1 000 Mbps | 3.61608848 × 8 / 1 000 = 28.9 s |

Los tiempos son mínimos teóricos basados en el tamaño exacto del archivo (sin sobrecarga, congestión ni variación del enlace); no son mediciones de descarga. El tamaño y SHA-256 se verificaron en Colab para el archivo indicado.

## 2. KV cache y capacidad de memoria

Con K y V en FP16, cada elemento ocupa 2 bytes. Para esta arquitectura:

`KV/token = 2 × capas × cabezas_KV × head_dim × bytes = 2 × 36 × 2 × 128 × 2 = 36 864 bytes = 36 KiB/token`.

| Contexto por sesión | KV total, batch 1 | KV total, batch 8 |
|---:|---:|---:|
| 2 048 | 72 MiB | 576 MiB |
| 4 096 | 144 MiB | 1 152 MiB = 1.125 GiB |
| 8 192 | 288 MiB | 2 304 MiB = 2.25 GiB |

Estimación preliminar por worker con partición de capas uniforme (sin runtime ni activaciones):

| Workers | Capas por worker (aprox.) | Pesos por worker usando 3.3 GB total | KV por token/worker | KV a 2K / 4K / 8K por worker |
|---:|---:|---:|---:|---:|
| 2 | 18 | 1.65 GB | 18 KiB | 36 / 72 / 144 MiB |
| 3 | 12 | 1.10 GB | 12 KiB | 24 / 48 / 96 MiB |

La distribución real depende de los tensores que asigne llama.cpp y de la opción `--tensor-split`; el tamaño del archivo no equivale al RSS o VSZ de cada proceso. La suma de pesos estimados excede el límite individual de 2 GiB, por lo que se requiere partición. Para una sesión de 4K, la estimación de pesos más KV por worker sería ~1.72 GB (2 workers) o ~1.15 GB (3 workers), antes de runtime, buffers y activaciones. No demuestra por sí sola que la ejecución quepa.

El cálculo ideal de contexto, sin overhead, es `max_ctx = (2 GiB − shard − runtime − activaciones) / KV_por_token`. Con 3.3 GB repartidos por igual y tratando el límite nominal como 2 GiB, los techos matemáticos antes de restar runtime/activaciones son aproximadamente 27K tokens (2 workers) y 85K (3 workers); se limitan al contexto nativo de 32 768. **No son capacidades medidas ni garantizadas.** Al restar runtime, activaciones, buffers y reservar margen, el máximo real será menor. Debe medirse por worker y comprobarse con la versión compilada.

`ulimit -v 2097152` limita el espacio de direcciones virtuales (VSZ) a 2 GiB; no garantiza un límite de RAM física (RSS). Registrar ambos, junto con errores de asignación y estado de salida. No llamar OOM a un código 137 sin evidencia adicional.

**Precisión C1–C3:** FP16 se interpreta aquí solo como tipo de K y V del KV cache, no como cuantización de pesos. **Pendiente de confirmar** compatibilidad de la compilación y banderas disponibles. C4 menciona FP8/desbalance, pero no se confirmó si FP8 aplica a K/V o a otro componente; no configurarlo hasta verificar tipos K/V, soporte de backend y versión de llama.cpp. Q8_0 de pesos se conserva.

## 3. Recursos, privacidad y SLO

El enunciado de Perfil B admite workers con límite nominal de 2 GB y una T4 opcional. En la sesión de Colab compartida se observó una Tesla T4 con 15 360 MiB; es una observación de esa sesión, no una especificación garantizada de ejecuciones futuras. El registro compartido también muestra una prueba posterior con `qwen2.5-0.5b-instruct-q4_k_m.gguf`; **no corresponde al modelo asignado** y no cuenta como resultado de este prelab. No se ha medido el consumo del Qwen 3B Q8_0.

SLO del proyecto: TTFT ≤ 6 s; TPOT ≤ 150 ms (equivale a ≥ 6.67 tokens/s durante decodificación). Configuración de generación: temperatura 0, seed 42, `n_predict=300`, contexto 4096 y streaming activado. **Cumplimiento pendiente de medir.** Colab es infraestructura remota: solo usar datos sintéticos/anonimizados; la privacidad local obligatoria solo puede garantizarse ejecutando las solicitudes confidenciales dentro de la infraestructura local autorizada.

## 4. Costos: alcance y pendientes

La demanda anual indicada por las instrucciones del proyecto es 37.5 millones de tokens. Registrar cotizaciones verificables en COP para CAPEX, energía, mantenimiento y alternativas comparables antes de calcular TCO, COP/1M y break-even. El costo por millón se calculará como `TCO_3a / (tokens procesados en 3 años / 1 000 000)`. Para comparar utilización, reportar 25 %, 50 % y 100 % con el throughput medido y horas de operación declaradas; no convertir el objetivo SLO en throughput medido.

El examen incluye un BOM ilustrativo de COP 10 820 000 y OPEX anual de COP 3 181 000 para el Perfil A; son valores de referencia, no cotizaciones verificadas ni costos de Colab/Perfil B. No se usan como resultado financiero. **Pendientes:** cotizaciones locales fechadas y con fuente; precio y condiciones de GPU/API de referencia; demanda efectiva; energía y horas del Perfil B; supuestos de vida útil/valor residual. Aclarar además el tratamiento contable para no sumar depreciación como gasto anual y volver a incluir CAPEX completo en TCO de caja.

### Pendientes antes de cerrar el prelab

1. Registrar el commit/revisión exacta de Hugging Face usada al descargar; el tamaño y SHA-256 del archivo ya se auditaron.
2. Registrar versión/commit de llama.cpp y comprobar los argumentos RPC, `--tensor-split`, `--no-mmap` y tipos de KV soportados por esa compilación.
3. Medir RSS/VSZ, uso por worker, asignación de shards, RTT/caudal y max_ctx real; no sustituirlos por estas estimaciones.
4. Confirmar el significado de FP8 para C4 y su compatibilidad antes de ejecutarla.
5. Añadir cotizaciones y supuestos económicos trazables en el archivo financiero local; no publicar datos confidenciales.
