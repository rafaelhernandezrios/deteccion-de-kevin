# Expresiones faciales en tiempo real

Prueba cómo cambia la clasificación de una expresión al sonreír, levantar las cejas o girar la cabeza. La demo muestra siete puntuaciones en vivo para un solo rostro. Funciona en el navegador con una cámara web, sin registrar identidades, instalar paquetes de Python ni configurar claves de API.

**[Descargar el proyecto](https://github.com/rafaelhernandezrios/deteccion-de-kevin/archive/refs/heads/main.zip)** · [Código de la demo](index.html) · [Tutorial original de reconocimiento facial](https://github.com/rafaelhernandezrios/deteccion-de-kevin/blob/f3490fef3df4ced41b0d09aab483666efa1f8375/README.md)

## Inicio rápido

1. Descarga y descomprime el ZIP. Abre una terminal en la carpeta que contiene `index.html`.
2. Con Python 3, inicia un servidor local. Elige el comando de tu sistema.

   **macOS / Linux**
   ```sh
   python3 -m http.server 8000 --bind 127.0.0.1
   ```

   **Windows**
   ```powershell
   py -3 -m http.server 8000 --bind 127.0.0.1
   ```
3. Abre [http://127.0.0.1:8000](http://127.0.0.1:8000) en Chrome, Edge o Firefox y pulsa **Iniciar cámara**. Espera la descarga de los modelos y permite el acceso.
4. Colócate frente a la cámara con luz uniforme. Pulsa **Detener** para liberar la cámara y usa **Ctrl+C** en la terminal para cerrar el servidor.

También puedes servir el archivo desde un sitio HTTPS. La vista de código de GitHub solo muestra el HTML.

## Prueba de un minuto

| Prueba | Qué observar |
| --- | --- |
| Mira al frente, sonríe y vuelve al gesto inicial | Sigue la barra de alegría y observa cómo responden las demás. |
| Mantén el gesto y cambia el ángulo o la luz | Compara cuánto varían las puntuaciones sin cambiar tu intención. |
| Sal del encuadre | Las barras deben quedar vacías cuando el detector pierde el rostro. |
| Cambia de pestaña y vuelve | La cámara debe estar apagada. Pulsa Iniciar cámara para reanudar. |

## Interpretación y privacidad

El modelo asigna puntuaciones a neutralidad, alegría, sorpresa, tristeza, enojo, miedo y desagrado. Un 80 % en alegría describe la salida del clasificador para esa imagen. La expresión visible por sí sola no permite saber cómo se siente una persona. Evita usar estas puntuaciones para evaluar personas, seleccionar candidatos o tomar decisiones clínicas.

Usa tu propia cámara con consentimiento de quienes aparezcan. La demo solo solicita video y oculta las puntuaciones si detecta cero o varios rostros. No graba, identifica ni envía fotogramas. El navegador contacta a jsDelivr para descargar la biblioteca y los modelos, por lo que se requiere conexión al inicio.

## Cómo funciona

[face-api](https://github.com/vladmandic/face-api) versión 1.7.15 ejecuta Tiny Face Detector y Face Expression Net. La entrada del detector es de 320 píxeles con umbral 0.5. Cada análisis termina antes de programar el siguiente, con una pausa de 125 ms. El rendimiento depende del equipo. Todo el código de la aplicación está en [index.html](index.html).

| Problema | Solución |
| --- | --- |
| No se cargan los modelos | Comprueba que la red permita acceder a cdn.jsdelivr.net y recarga la página. |
| El navegador no pide permiso | Verifica la dirección local, revisa los permisos del sitio y cierra otras aplicaciones que usen la cámara. |
| No aparece ningún rostro | Acércate, evita el contraluz y mantén la cara centrada. |
| El puerto está ocupado | Sustituye 8000 por 8080 tanto en el comando como en la dirección. |

El tutorial anterior explica otro proyecto en Python para detectar e identificar personas. Se conserva en el historial. Sus scripts no se necesitan para esta demo.
