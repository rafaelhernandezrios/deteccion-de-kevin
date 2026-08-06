# Detección de personas y reconocimiento facial en tiempo real

Un proyecto en Python que abre tu cámara, **detecta a todas las personas** que aparecen y,
si están registradas, **dice cómo se llaman** — todo en vivo, sobre el video.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![YOLO11](https://img.shields.io/badge/Detección-YOLO11-orange)
![OpenCV](https://img.shields.io/badge/Rostros-YuNet%20%2B%20SFace-green)
![Licencia](https://img.shields.io/badge/Licencia-MIT-lightgrey)

Está pensado para aprender: cada parte está separada en su propio archivo, con comentarios
en español, y se puede ejecutar por etapas (primero solo detección, después reconocimiento).
**No necesitas entrenar nada**: los tres modelos que usa ya vienen entrenados y se descargan
solos la primera vez que ejecutas el programa.

---

## Índice

1. [¿Qué hace exactamente?](#1-qué-hace-exactamente)
2. [Cómo funciona por dentro](#2-cómo-funciona-por-dentro)
3. [Requisitos](#3-requisitos)
4. [Instalación paso a paso](#4-instalación-paso-a-paso)
5. [Uso: los tres pasos](#5-uso-los-tres-pasos)
6. [Estructura del proyecto](#6-estructura-del-proyecto)
7. [Ajustes en `config.py`](#7-ajustes-en-configpy)
8. [Solución de problemas](#8-solución-de-problemas)
9. [Preguntas frecuentes](#9-preguntas-frecuentes)
10. [Ejercicios para practicar](#10-ejercicios-para-practicar)
11. [Privacidad y uso responsable](#11-privacidad-y-uso-responsable)

---

## 1. ¿Qué hace exactamente?

El proyecto se usa en **tres pasos**, cada uno con su propio script:

| Paso | Comando | Qué obtienes |
|---|---|---|
| 1️⃣ Detectar | `python detectar_personas.py` | Cajas alrededor de cada persona, con un número de seguimiento (`ID 3`) y los FPS. Todavía no sabe quién es nadie. |
| 2️⃣ Registrar | `python enrolar.py --nombre "Rafael"` | Toma ~8 fotos tuyas con la webcam y aprende tu cara. |
| 3️⃣ Identificar | `python tiempo_real.py` | Igual que el paso 1, pero ahora la caja dice `#3 Rafael 0.62` en lugar de `Persona`. |

Lo que ves en pantalla en el paso 3:

```
┌──────────────────────────────────────────────┐
│ Personas: 2  |  FPS: 18.4                    │  ← panel de información
│ Identificados: Rafael                        │
│ Registrados: 3                               │
│                                              │
│    ┌───────────┐        ┌───────────┐        │
│    │#1 Rafael  │        │#2 Descono.│        │  ← etiqueta con nombre y similitud
│    │ 0.62      │        │           │        │
│    │  ┌──┐     │        │  ┌──┐     │        │  ← caja fina = la cara detectada
│    │  └──┘     │        │  └──┘     │        │
│    │           │        │           │        │  ← caja gruesa = la persona (YOLO)
│    └───────────┘        └───────────┘        │
└──────────────────────────────────────────────┘
```

---

## 2. Cómo funciona por dentro

Se encadenan **tres modelos ya entrenados**. Ninguno lo entrenas tú:

```mermaid
flowchart LR
    A["Frame de la cámara"] --> B["YOLO11n<br>¿dónde hay personas?"]
    B --> C["Recorte de<br>cada persona"]
    C --> D["YuNet<br>¿dónde está la cara?"]
    D --> E["SFace<br>cara → 128 números"]
    E --> F["Comparar con<br>la base registrada"]
    F --> G["Nombre + caja<br>en pantalla"]
```

### Paso a paso, en lenguaje llano

**a) YOLO11n encuentra a las personas.**
YOLO ("You Only Look Once") es una red neuronal entrenada con el dataset COCO, que conoce
80 tipos de objetos. Nosotros le pedimos solo la clase `0` = *person*. Además usamos un
**tracker** (ByteTrack) que le pone un número estable a cada persona: si Rafael es el `#3`
en el frame 100, seguirá siendo el `#3` en el frame 300 aunque se mueva.

**b) YuNet encuentra la cara.**
En vez de buscar caras en toda la imagen, solo miramos *dentro* del recorte de cada persona.
Es más rápido y evita confusiones (una cara en un póster de la pared no está dentro de una
persona detectada). YuNet devuelve la caja de la cara **y 5 puntos clave**: los dos ojos,
la nariz y las dos comisuras de la boca.

**c) SFace convierte la cara en números.**
Con esos 5 puntos, la cara se "endereza" (se rota y escala a 112×112 px, siempre con los
ojos en la misma posición). Luego SFace la convierte en un ***embedding***: una lista de
**128 números** que resume esa cara. La idea clave:

> Dos fotos **de la misma persona** producen embeddings **parecidos**.
> Fotos de **personas distintas** producen embeddings **diferentes**.

**d) Comparar: similitud coseno.**
Para medir "parecido" se usa la *similitud coseno*, un número entre −1 y 1. Como todos los
vectores están normalizados, basta multiplicarlos punto a punto y sumar. Resultados reales
medidos con este código:

| Comparación | Similitud | Interpretación |
|---|---|---|
| Una foto contra sí misma | `1.00` | Idéntica |
| La misma foto en espejo | `0.91` | La reconoce sin problema |
| La foto desplazada y desenfocada | `0.31` | No la reconoce → `Desconocido` |

El corte está en `UMBRAL_SIMILITUD = 0.38` (en `config.py`): por encima decimos que es esa
persona, por debajo decimos `Desconocido`.

**e) Votación para que el nombre no parpadee.**
Un solo frame puede fallar (parpadeo, movimiento, sombra). Por eso guardamos el resultado de
los **últimos 12 frames de cada `track_id`** y mostramos el nombre que más veces ganó. Efecto
secundario útil: si la persona voltea la cara un momento, el nombre se mantiene porque el
tracker sigue siendo el mismo.

### Los tres modelos

| Modelo | Para qué | Tamaño | De dónde sale |
|---|---|---|---|
| `yolo11n.pt` | Detectar y seguir personas | ~5 MB | Ultralytics (se descarga solo) |
| `face_detection_yunet_2023mar.onnx` | Detectar caras + 5 puntos | ~0.2 MB | OpenCV Zoo (se descarga solo) |
| `face_recognition_sface_2021dec.onnx` | Cara → 128 números | ~38 MB | OpenCV Zoo (se descarga solo) |

Todos se guardan en la carpeta `modelos/` la primera vez y no se vuelven a descargar.

---

## 3. Requisitos

- **Python 3.10 o superior** (probado en 3.13). Comprueba tu versión:
  ```bash
  python3 --version
  ```
- Una **webcam** (o un archivo de video, o una cámara IP por RTSP).
- **~2.5 GB de espacio libre**: PyTorch, que viene con Ultralytics, es grande.
- **Conexión a internet** la primera vez (para instalar y descargar los modelos).
- No hace falta GPU. Con CPU funciona; simplemente irá a menos FPS.

---

## 4. Instalación paso a paso

### 4.1 Descargar el proyecto

```bash
git clone https://github.com/USUARIO/deteccion.git
cd deteccion
```

*(cambia `USUARIO` por el nombre real del repositorio)*

### 4.2 Crear un entorno virtual

Un *entorno virtual* es una carpeta con una copia aislada de Python: lo que instales ahí
dentro no ensucia el resto de tu sistema.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Sabrás que funcionó porque tu terminal ahora empieza con `(.venv)`.

> Cada vez que abras una terminal nueva para trabajar en el proyecto, tienes que volver a
> ejecutar el comando `activate`. Para salir del entorno: `deactivate`.

### 4.3 Instalar las librerías

```bash
pip install -r requirements.txt
```

Tarda unos minutos (PyTorch pesa bastante). Qué se instala y por qué:

| Librería | Para qué sirve |
|---|---|
| `ultralytics` | El modelo YOLO y su tracker. Instala PyTorch de paso. |
| `lap` | Algoritmo de asignación que necesita el tracker ByteTrack. |
| `opencv-python` | Leer la cámara, dibujar, y los modelos de rostro (YuNet y SFace). |
| `numpy` | Operaciones con vectores (la comparación de embeddings). |
| `certifi` | Certificados raíz, para que la descarga de modelos no falle en macOS. |

### 4.4 Comprobar que todo está bien

```bash
python -c "import cv2, ultralytics; print('OpenCV', cv2.__version__, '| Ultralytics', ultralytics.__version__)"
```

Debe imprimir las dos versiones sin errores.

### 4.5 Permiso de cámara (solo macOS)

La primera vez que ejecutes un script que abre la webcam, macOS pedirá permiso. Si no
aparece el diálogo, actívalo a mano en
**Ajustes del Sistema → Privacidad y seguridad → Cámara** y marca tu terminal (Terminal,
iTerm o VS Code, según cuál uses). Después **cierra y vuelve a abrir la terminal**.

---

## 5. Uso: los tres pasos

### Paso 1 — Detectar personas (sin reconocer)

```bash
python detectar_personas.py
```

Se abre una ventana con tu cámara. Cada persona sale con una caja naranja etiquetada
`ID 1 | 0.87` (el número de seguimiento y la confianza de YOLO). Arriba a la izquierda
verás cuántas personas hay y los FPS.

- Salir: tecla **`q`** o **`ESC`** (con la ventana de video seleccionada, no en la terminal).

Otras opciones:

```bash
python detectar_personas.py --fuente video.mp4              # usar un archivo de video
python detectar_personas.py --fuente rtsp://user:pass@ip/s  # cámara IP
python detectar_personas.py --guardar salida.mp4            # grabar el resultado
python detectar_personas.py --sin-seguimiento               # sin tracker (sin IDs)
```

> La **primera** ejecución descarga `yolo11n.pt` (~5 MB). Verás una barra de progreso.

---

### Paso 2 — Registrar a una persona

```bash
python enrolar.py --nombre "Rafael"
```

Se abre la cámara con un recuadro verde sobre tu cara. Entonces:

- **ESPACIO** → guarda una foto (por defecto pide 8).
- **ENTER** → termina antes de llegar a 8.
- **`q`** → cancela sin guardar nada nuevo.

Muévete entre foto y foto: de frente, un poco de perfil, sonriendo, serio, con y sin lentes,
cerca y lejos. **Esto es lo que más influye en que después te reconozca bien.**

Salida esperada en la terminal:

```
[modelos] descargando face_detection_yunet_2023mar.onnx ...
[modelos] listo -> .../modelos/face_detection_yunet_2023mar.onnx (227 KB)
ESPACIO = capturar | ENTER = terminar | q = cancelar
  [1/8] Rafael_20260806_101500_0.jpg
  [2/8] Rafael_20260806_101502_1.jpg
  ...
Recalculando embeddings...

  Rafael               8 foto(s)

Base guardada en .../datos/embeddings.npz
Personas: 1 | embeddings: 8

Listo. Ahora corre:  python tiempo_real.py
```

Variantes:

```bash
python enrolar.py --nombre "Rafael" --n 12      # pedir 12 fotos en vez de 8
python enrolar.py --nombre "Rafael" --auto      # captura sola cada 0.8 s (tú solo múevete)
python enrolar.py --nombre "Ana" --carpeta ~/fotos_de_ana   # importar fotos que ya tienes
```

Repite el comando cambiando `--nombre` por cada persona que quieras registrar.

**¿Dónde quedan las fotos?** En `datos/rostros/<Nombre>/`. Puedes borrar una foto mala o
añadir otras a mano; después recalcula la base con:

```bash
python construir_bd.py
```

---

### Paso 3 — Identificar en tiempo real

```bash
python tiempo_real.py
```

Ahora cada persona sale con su nombre y la similitud (`#1 Rafael 0.62`). Quien no esté
registrado aparece en gris como `Desconocido`. Cada nombre tiene su propio color.

**Teclas dentro de la ventana:**

| Tecla | Acción |
|---|---|
| `q` o `ESC` | Salir |
| `g` | Guardar una foto de los desconocidos que se ven ahora mismo (en `datos/desconocidos/`) |
| `r` | Recargar la base de identidades — útil si registraste a alguien en otra terminal, sin cerrar el video |

**Opciones:**

```bash
python tiempo_real.py --guardar-desconocidos     # guarda solo, sin apretar 'g'
python tiempo_real.py --fuente video.mp4         # analizar un video en vez de la cámara
python tiempo_real.py --guardar salida.mp4       # grabar el resultado con las etiquetas
```

Flujo típico para añadir a alguien que apareció como desconocido: aprieta `g`, sal, mira la
foto en `datos/desconocidos/`, y regístralo con
`python enrolar.py --nombre "Quien sea" --carpeta datos/desconocidos`.

---

## 6. Estructura del proyecto

```
deteccion/
├── config.py                  ⚙️  TODOS los ajustes: umbrales, rutas, cámara
├── requirements.txt               librerías necesarias
│
├── detectar_personas.py       1️⃣  script del paso 1
├── enrolar.py                 2️⃣  script del paso 2
├── tiempo_real.py             3️⃣  script del paso 3 (todo junto)
├── construir_bd.py                recalcula los embeddings desde las fotos
│
├── nucleo/                        el "motor" reutilizable
│   ├── personas.py                YOLO: clase DetectorPersonas
│   ├── rostros.py                 YuNet + SFace: MotorRostros y BaseIdentidades
│   ├── dibujo.py                  cajas, etiquetas, contador de FPS
│   └── descargas.py               baja los modelos ONNX la primera vez
│
├── modelos/                   📦  se crea sola (los 3 modelos, ~44 MB)
└── datos/                     🔒  se crea sola — NO se sube a GitHub
    ├── rostros/<Nombre>/*.jpg     tus fotos de referencia
    ├── desconocidos/*.jpg         capturas de gente sin registrar
    └── embeddings.npz             la "base de datos" de caras
```

Las carpetas `modelos/` y `datos/` están en `.gitignore` a propósito: la primera se
regenera sola, y la segunda contiene **fotos de personas reales** que no deben subirse.

### Por dónde empezar a leer el código

1. `config.py` — corto, te da el mapa completo de qué es configurable.
2. `detectar_personas.py` — el bucle de video más simple posible: leer frame → detectar →
   dibujar → mostrar.
3. `nucleo/rostros.py` — la parte interesante: `embedding()` e `identificar()`.
4. `tiempo_real.py` — cómo se combina todo, incluida la votación por `track_id`.

---

## 7. Ajustes en `config.py`

Todo lo que vale la pena cambiar está en un solo archivo:

| Parámetro | Valor por defecto | Qué hace y cuándo tocarlo |
|---|---|---|
| `UMBRAL_SIMILITUD` | `0.38` | El corte para decir "sí es esa persona". **Súbelo** (0.45) si confunde a gente parecida. **Bájalo** (0.32) si no reconoce a alguien ya registrado. |
| `YOLO_PESOS` | `modelos/yolo11n.pt` | Tamaño del modelo YOLO: `n` (nano, rápido) → `s` → `m` → `l` (lento pero más preciso). Cambia la letra del nombre y el nuevo se descarga solo. |
| `YOLO_CONF` | `0.4` | Confianza mínima para aceptar una persona. Súbelo si detecta "personas" donde no hay. |
| `YUNET_CONF` | `0.7` | Igual, pero para el detector de caras. |
| `VOTOS_HISTORIAL` | `12` | Cuántos frames se votan por persona. Más = nombre más estable pero más lento en reaccionar. |
| `CAMARA` | `0` | `0` es la webcam principal; `1` una segunda cámara. También acepta `"rtsp://..."`. |
| `ANCHO`, `ALTO` | `1280, 720` | Resolución de captura. **Bájala a `640, 480` si va lento.** |
| `TRACKER` | `bytetrack.yaml` | Alternativa: `botsort.yaml` (más preciso, más lento). |

---

## 8. Solución de problemas

<details>
<summary><b>«No pude abrir la webcam» / la ventana sale en negro</b></summary>

En macOS es casi siempre el permiso de cámara: **Ajustes del Sistema → Privacidad y
seguridad → Cámara**, activa tu terminal, y **reinicia la terminal**.
Si tienes varias cámaras, prueba `CAMARA = 1` en `config.py`. Y asegúrate de que no haya
otro programa (Zoom, Teams, Photo Booth) usando la cámara al mismo tiempo.
</details>

<details>
<summary><b>«CERTIFICATE_VERIFY_FAILED» al descargar los modelos</b></summary>

Le pasa al Python descargado de python.org en macOS: viene sin certificados raíz.
El código ya lo maneja solo (reintenta con `curl`), pero si quieres arreglarlo de raíz:

```bash
/Applications/Python\ 3.13/Install\ Certificates.command
```

o simplemente `pip install certifi` (ya está en `requirements.txt`).
</details>

<details>
<summary><b>«Ultralytics requirement ['lap>=0.5.12'] not found»</b></summary>

Solo pasa si instalaste sin `requirements.txt`. Ultralytics lo instala solo; si no,
ejecuta `pip install lap`.
</details>

<details>
<summary><b>Va muy lento (pocos FPS)</b></summary>

En orden de impacto:
1. Baja la resolución: `ANCHO, ALTO = 640, 480` en `config.py`.
2. Asegúrate de usar `yolo11n.pt` (el más pequeño).
3. Cierra otros programas pesados.
4. Procesa un frame de cada dos (buen ejercicio: ver la sección 10).
</details>

<details>
<summary><b>No me reconoce, siempre dice «Desconocido»</b></summary>

1. ¿Registraste a alguien? Comprueba que existe `datos/embeddings.npz` y corre
   `python construir_bd.py` para ver cuántas fotos tiene cada persona.
2. ¿Se ve tu cara con claridad y de tamaño suficiente? Caras de menos de 40 px se ignoran
   (`MIN_LADO` en `nucleo/rostros.py`). Acércate a la cámara.
3. Registra más fotos, con la luz parecida a la que tienes ahora.
4. Baja `UMBRAL_SIMILITUD` a `0.32` y vuelve a probar.
</details>

<details>
<summary><b>Me confunde con otra persona</b></summary>

Sube `UMBRAL_SIMILITUD` (prueba `0.45`) y añade más fotos de ambas personas, sobre todo en
las condiciones donde se confunden. Revisa también que no se haya colado en
`datos/rostros/Rafael/` una foto donde salga otra persona: `construir_bd.py` toma **la cara
más grande** de cada imagen.
</details>

<details>
<summary><b>La ventana no responde o no cierra con «q»</b></summary>

Haz clic **sobre la ventana de video** antes de pulsar la tecla — el foco del teclado tiene
que estar ahí, no en la terminal. Si se queda colgada: `Ctrl+C` en la terminal.
</details>

---

## 9. Preguntas frecuentes

**¿Tengo que entrenar el modelo?**
No. YOLO, YuNet y SFace ya vienen entrenados. Cuando "registras" a alguien no estás
entrenando nada: solo estás calculando y guardando los 128 números de su cara para
compararlos después. Por eso registrar a alguien tarda segundos y no horas.

**¿Cuántas fotos necesito por persona?**
Con 1 funciona, pero se equivoca. Con 6–10 variadas funciona bien. Más de 20 no suele
aportar mucho.

**¿Funciona con mascarilla o de espaldas?**
De espaldas no hay cara que reconocer — pero YOLO sigue marcando a la persona, y gracias al
`track_id` el nombre se mantiene mientras el tracker no la pierda. Con mascarilla la
similitud baja mucho; tendrías que registrar fotos con mascarilla.

**¿Puedo usarlo con un video grabado o una cámara de seguridad?**
Sí: `--fuente ruta/al/video.mp4` o `--fuente rtsp://usuario:clave@ip:554/stream`.

**¿Funciona sin internet?**
Sí, una vez descargados los modelos (la primera ejecución). Todo el procesamiento es local:
ninguna imagen sale de tu computadora.

**¿Por qué detectar personas y luego caras, en vez de buscar caras directamente?**
Por tres razones: es más rápido (buscas en regiones pequeñas), evita falsos positivos
(caras en pósters o pantallas), y te da el `track_id` de la persona, que es lo que permite
estabilizar el nombre y seguir a alguien aunque deje de mirar a la cámara.

---

## 10. Ejercicios para practicar

De más fácil a más difícil:

1. **Contador de aforo.** Muestra en pantalla el número máximo de personas visto durante la
   sesión. *(Pista: una variable en el bucle de `tiempo_real.py`.)*
2. **Registro de asistencia.** Escribe un `asistencia.csv` con nombre y hora la primera vez
   que se identifica a cada persona en el día.
3. **Saltar frames.** Ejecuta YOLO solo en 1 de cada 2 frames y reutiliza el resultado
   anterior. Mide los FPS antes y después.
4. **Alerta de desconocido.** Que suene un beep o se guarde una foto cuando aparezca un
   desconocido durante más de 3 segundos seguidos.
5. **Zona restringida.** Dibuja un rectángulo en el frame y avisa cuando los pies de una
   persona (el borde inferior de su caja) entren en él.
6. **Comparar umbrales.** Registra a 3 personas y mide cuántos aciertos y errores tienes con
   `UMBRAL_SIMILITUD` en 0.30, 0.38 y 0.50. Es un ejercicio clásico de precisión vs.
   exhaustividad.

---

## 11. Privacidad y uso responsable

Este proyecto procesa **datos biométricos**, que en muchos países (México, la UE y otros)
tienen protección legal reforzada. Antes de usarlo con gente real:

- **Pide permiso explícito** a cada persona que registres.
- **No subas la carpeta `datos/`** a GitHub ni a ningún sitio público. Ya está en
  `.gitignore`, pero verifica con `git status` antes de tu primer `git push`.
- Un reconocedor facial **se equivoca**: nunca lo uses como única prueba para tomar una
  decisión que afecte a alguien (accesos, acusaciones, calificaciones).
- El rendimiento no es igual para todas las personas. Los modelos de reconocimiento facial
  tienen sesgos documentados según tono de piel, edad y género. Tenlo presente si evalúas el
  sistema.
- Para uso en clase, lo más limpio es registrar solo caras de los propios integrantes del
  equipo, con su consentimiento, y borrar los datos al terminar.

---

## Créditos

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) — detección y seguimiento (licencia AGPL-3.0).
- [OpenCV Zoo](https://github.com/opencv/opencv_zoo) — modelos YuNet (detección facial) y SFace (reconocimiento).

Código de este repositorio bajo licencia MIT. Ojo: Ultralytics es **AGPL-3.0**, así que si
distribuyes un producto basado en este código, revisa esa licencia.
# deteccion-de-kevin
