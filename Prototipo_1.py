import time

import cv2
import mujoco
import mujoco.viewer
import numpy as np


# =================================
# --- Configuración ---
# =================================

RUTA_XML = "scara_2gdl.xml"

ANCHO = 640
ALTO = 480

RADIO_CILINDRO = 20
MITAD_META = 25
DISTANCIA_MAXIMA = 70

# Rangos HSV
RANGO_AMARILLO = (
    np.array([18, 90, 80]),
    np.array([40, 255, 255])
)

RANGO_VERDE = (
    np.array([38, 55, 40]),
    np.array([90, 255, 255])
)


# =================================
# --- Modelo y renderizador ---
# =================================

modelo = mujoco.MjModel.from_xml_path(RUTA_XML)
datos = mujoco.MjData(modelo)

mujoco.mj_forward(modelo, datos)

renderer = mujoco.Renderer(
    modelo,
    width=ANCHO,
    height=ALTO
)


# =================================
# --- Procesamiento de imagen ---
# =================================

def crear_mascara(imagen_hsv, rango_bajo, rango_alto):
    """Crea una máscara y elimina ruido pequeño."""

    mascara = cv2.inRange(
        imagen_hsv,
        rango_bajo,
        rango_alto
    )

    kernel = np.ones((3, 3), np.uint8)

    return cv2.morphologyEx(
        mascara,
        cv2.MORPH_OPEN,
        kernel
    )


def crear_mascara_roja(imagen_hsv):
    """El rojo ocupa dos regiones en HSV."""

    rojo_1 = cv2.inRange(
        imagen_hsv,
        np.array([0, 100, 80]),
        np.array([12, 255, 255])
    )

    rojo_2 = cv2.inRange(
        imagen_hsv,
        np.array([168, 100, 80]),
        np.array([179, 255, 255])
    )

    return cv2.bitwise_or(rojo_1, rojo_2)


def obtener_limites(mascara):
    """
    Obtiene los límites de todos los píxeles visibles:
    x mínimo, x máximo, y mínimo y y máximo.
    """

    puntos = cv2.findNonZero(mascara)

    if puntos is None:
        return None

    x, y, ancho, alto = cv2.boundingRect(puntos)

    return (
        x,
        x + ancho - 1,
        y,
        y + alto - 1
    )


def suavizar(centro_anterior, centro_nuevo, factor_nuevo=0.4):
    """Reduce el temblor del marcador."""

    if centro_anterior is None:
        return centro_nuevo

    factor_anterior = 1 - factor_nuevo

    return (
        int(
            factor_anterior * centro_anterior[0]
            + factor_nuevo * centro_nuevo[0]
        ),
        int(
            factor_anterior * centro_anterior[1]
            + factor_nuevo * centro_nuevo[1]
        )
    )


# =================================
# --- Detecciones ---
# =================================

def detectar_efector(mascara, centro_anterior):
    """Calcula el centro de los píxeles rojos."""

    momentos = cv2.moments(mascara)

    if momentos["m00"] == 0:
        return centro_anterior

    centro_nuevo = (
        int(momentos["m10"] / momentos["m00"]),
        int(momentos["m01"] / momentos["m00"])
    )

    return suavizar(
        centro_anterior,
        centro_nuevo,
        factor_nuevo=0.6
    )


def detectar_cilindro(mascara, centro_anterior):
    """
    Estima el centro usando todos los fragmentos amarillos.
    Si el robot divide el cilindro, utiliza los extremos visibles.
    """

    limites = obtener_limites(mascara)

    if limites is None:
        return centro_anterior

    x_min, x_max, y_min, y_max = limites

    ancho_visible = x_max - x_min
    alto_visible = y_max - y_min
    diametro = RADIO_CILINDRO * 2

    centro_x = (x_min + x_max) / 2
    centro_y = (y_min + y_max) / 2

    if centro_anterior is not None:

        # Si solamente se ve una pequeña parte del objeto,
        # conservar esa coordenada anterior.
        if ancho_visible < diametro * 0.5:
            centro_x = centro_anterior[0]

        if alto_visible < diametro * 0.5:
            centro_y = centro_anterior[1]

    centro_nuevo = (
        int(centro_x),
        int(centro_y)
    )

    if centro_anterior is not None:

        distancia = np.linalg.norm(
            np.array(centro_nuevo)
            - np.array(centro_anterior)
        )

        # Ignorar detecciones que saltan demasiado
        if distancia > DISTANCIA_MAXIMA:
            return centro_anterior

    return suavizar(
        centro_anterior,
        centro_nuevo,
        factor_nuevo=0.4
    )


def detectar_meta(mascara, centro_guardado):
    """
    Detecta la meta verde.
    Como no se mueve, mantiene estable su posición.
    """

    limites = obtener_limites(mascara)

    if limites is None:
        return centro_guardado

    x_min, x_max, y_min, y_max = limites

    ancho_visible = x_max - x_min
    alto_visible = y_max - y_min
    tamano_esperado = MITAD_META * 2

    centro_x = (x_min + x_max) / 2
    centro_y = (y_min + y_max) / 2

    if centro_guardado is not None:

        if ancho_visible < tamano_esperado * 0.6:
            centro_x = centro_guardado[0]

        if alto_visible < tamano_esperado * 0.6:
            centro_y = centro_guardado[1]

    centro_nuevo = (
        int(centro_x),
        int(centro_y)
    )

    return suavizar(
        centro_guardado,
        centro_nuevo,
        factor_nuevo=0.05
    )


# =================================
# --- Dibujar detecciones ---
# =================================

def dibujar_marcador(
    imagen,
    centro,
    color,
    texto,
    tamano,
    forma="circulo"
):
    """Dibuja un círculo o cuadrado con su centro."""

    if centro is None:
        return

    x, y = centro

    if forma == "circulo":
        cv2.circle(
            imagen,
            centro,
            tamano,
            color,
            2
        )

    elif forma == "cuadrado":
        cv2.rectangle(
            imagen,
            (x - tamano, y - tamano),
            (x + tamano, y + tamano),
            color,
            2
        )

    cv2.drawMarker(
        imagen,
        centro,
        color,
        cv2.MARKER_CROSS,
        14,
        2
    )

    cv2.putText(
        imagen,
        texto,
        (x + tamano + 5, y - 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        color,
        2
    )


# =================================
# --- Variables de seguimiento ---
# =================================

centro_efector = None
centro_cilindro = None
centro_meta = None


# =================================
# --- Simulación ---
# =================================

with mujoco.viewer.launch_passive(modelo, datos) as viewer:

    print("Simulación iniciada")
    print("Presiona Q para cerrar...")

    while viewer.is_running():

        tiempo_inicio = time.time()

        mujoco.mj_step(modelo, datos)
        viewer.sync()

        # Capturar imagen de la cámara
        renderer.update_scene(
            datos,
            camera="camara_superior"
        )

        imagen_rgb = renderer.render()

        imagen_bgr = cv2.cvtColor(
            imagen_rgb,
            cv2.COLOR_RGB2BGR
        )

        imagen_hsv = cv2.cvtColor(
            imagen_bgr,
            cv2.COLOR_BGR2HSV
        )

        # Crear máscaras
        mascara_roja = crear_mascara_roja(imagen_hsv)

        mascara_amarilla = crear_mascara(
            imagen_hsv,
            *RANGO_AMARILLO
        )

        mascara_verde = crear_mascara(
            imagen_hsv,
            *RANGO_VERDE
        )

        # Detectar posiciones
        centro_efector = detectar_efector(
            mascara_roja,
            centro_efector
        )

        centro_cilindro = detectar_cilindro(
            mascara_amarilla,
            centro_cilindro
        )

        centro_meta = detectar_meta(
            mascara_verde,
            centro_meta
        )

        # Dibujar resultados
        resultado = imagen_bgr.copy()

        dibujar_marcador(
            resultado,
            centro_efector,
            (0, 0, 255),
            "Efector",
            10
        )

        dibujar_marcador(
            resultado,
            centro_cilindro,
            (0, 255, 255),
            "Objeto",
            RADIO_CILINDRO
        )

        dibujar_marcador(
            resultado,
            centro_meta,
            (0, 255, 0),
            "Meta",
            MITAD_META,
            forma="cuadrado"
        )

        # Solo se muestra la ventana final
        cv2.imshow(
            "Vista 2D - Segmentacion",
            resultado
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        # Mantener velocidad cercana al tiempo real
        tiempo_transcurrido = time.time() - tiempo_inicio
        tiempo_restante = modelo.opt.timestep - tiempo_transcurrido

        if tiempo_restante > 0:
            time.sleep(tiempo_restante)


# =================================
# --- Cerrar ---
# =================================

renderer.close()
cv2.destroyAllWindows()

print("Simulación finalizada")