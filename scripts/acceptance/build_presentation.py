"""Build the Spanish acceptance presentation as narrated MP4 and PNG slides."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
SLIDES_DIR = ROOT / "docs" / "acceptance" / "slides"
VIDEO_PATH = ROOT / "docs" / "acceptance" / "project_presentation.mp4"
NARRATION_SCRIPT = ROOT / "scripts" / "acceptance" / "synthesize_narration.ps1"
WIDTH, HEIGHT = 1280, 720
BG = "#0b1220"
CARD = "#142033"
CARD_LIGHT = "#1a2940"
WHITE = "#f4f7fb"
MUTED = "#9babc0"
MINT = "#48d7b0"
BLUE = "#7ca7ff"
ORANGE = "#ffbd69"
RED = "#ff8585"

NARRATION = [
    "Este proyecto aplicado desarrolla un flujo de machine learning para estudiar el abandono de clientes de telecomunicaciones. La pregunta es si la información disponible sobre un cliente permite estimar la etiqueta histórica de abandono. El resultado es un prototipo educativo: no demuestra que una campaña de retención vaya a funcionar ni que el modelo pueda usarse directamente en una empresa.",
    "Se trabajó con el conjunto público Telco Customer Churn, con siete mil cuarenta y tres clientes y veintiuna columnas. La etiqueta positiva representa veintiséis coma cincuenta y cuatro por ciento de los registros. Esa diferencia entre clases hace que la exactitud pueda ser engañosa: un modelo que siempre responde que el cliente no abandonó alcanza setenta y tres coma cuarenta y seis por ciento de exactitud, pero no detecta ningún caso positivo. Por eso la evaluación considera también Average Precision, recall, precisión y la matriz de confusión.",
    "La partición se hizo de forma estratificada: ochenta por ciento para entrenamiento y veinte por ciento para prueba. Las transformaciones se integraron al pipeline: imputación, escalado de variables numéricas y codificación de categorías. El identificador del cliente no se usó como predictor. Se compararon modelos con validación cruzada de cinco pliegues en entrenamiento y se seleccionó un Random Forest balanceado. El umbral de decisión se fijó con predicciones out of fold del entrenamiento, dejando el conjunto de prueba fuera de esas decisiones.",
    "En las mil cuatrocientas nueve filas de prueba, el modelo obtuvo Average Precision de sesenta y siete coma noventa por ciento y ROC-AUC de ochenta y cuatro coma cincuenta por ciento. La referencia mayoritaria obtuvo veintiséis coma cincuenta y cuatro por ciento y cincuenta por ciento, respectivamente. Al umbral elegido de cero coma cuatro ocho tres ocho, el recall fue setenta y cinco coma cuarenta por ciento, la precisión cincuenta y dos coma sesenta y uno por ciento y F uno sesenta y uno coma noventa y ocho por ciento. El modelo mejora claramente el ordenamiento de casos respecto de la referencia en esta muestra.",
    "De los trescientos setenta y cuatro casos de abandono en el test, el modelo encontró doscientos ochenta y dos y dejó pasar noventa y dos. También señaló quinientos treinta y seis clientes; doscientos cincuenta y cuatro de esas alertas fueron falsas. Así, si cada alerta implicara una llamada, aproximadamente la mitad de las llamadas se dirigiría a clientes que no abandonaron según la etiqueta observada. Al umbral cero coma cinco el F uno de test fue apenas mayor, aunque el umbral seleccionado encontró seis casos positivos adicionales y generó veinte falsas alarmas más. La elección operativa debe depender del costo y la capacidad disponibles, que este ejercicio no define.",
    "El proyecto incluye una aplicación demostrativa en Streamlit Community Cloud y documentación del flujo y de la infraestructura. La interfaz permite explorar predicciones con valores de ejemplo; no debe recibir ni guiar decisiones sobre clientes reales. Antes de un uso externo hacen falta datos actuales y representativos, pruebas de calibración, estabilidad y sesgo, y un piloto controlado para medir el efecto de una intervención. En conclusión, el objetivo académico de construir y evaluar un pipeline reproducible se cumple en este conjunto público; el impacto de negocio sigue siendo una hipótesis por validar.",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [r"C:\Windows\Fonts\seguisb.ttf", r"C:\Windows\Fonts\segoeuib.ttf"]
        if bold
        else [r"C:\Windows\Fonts\segoeui.ttf"]
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def base(number: int, section: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, 9), fill=MINT)
    draw.text((64, 42), section.upper(), fill=MINT, font=font(18, True))
    draw.text((64, 675), "PROYECTO APLICADO · ACEPTACIÓN", fill=MUTED, font=font(15, True))
    draw.text((1170, 672), f"{number:02d} / 06", fill=MUTED, font=font(15))
    return image, draw


def title(draw: ImageDraw.ImageDraw, text: str, y: int = 93, size: int = 40) -> None:
    draw.text((64, y), text, fill=WHITE, font=font(size, True))


def card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = CARD) -> None:
    draw.rounded_rectangle(box, radius=18, fill=fill)


def label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, color: str = MUTED, size: int = 18) -> None:
    draw.text(xy, text, fill=color, font=font(size))


def save_slide(image: Image.Image, number: int) -> Path:
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    destination = SLIDES_DIR / f"slide_{number:02d}.png"
    image.save(destination, optimize=True)
    return destination


def render_slides() -> list[Path]:
    paths: list[Path] = []

    # 1. Opening slide
    image, draw = base(1, "Fase 5 · Aceptación")
    draw.text((64, 158), "Predicción de abandono", fill=WHITE, font=font(50, True))
    draw.text((64, 220), "en clientes de telecomunicaciones", fill=WHITE, font=font(43, True))
    draw.multiline_text(
        (68, 315),
        "Evaluación del modelo, lectura de resultados\ny próximos pasos del proyecto aplicado",
        fill=MUTED,
        font=font(25),
        spacing=12,
    )
    card(draw, (780, 330, 1135, 565), CARD_LIGHT)
    draw.text((820, 365), "CHURN", fill=MINT, font=font(22, True))
    draw.text((820, 412), "No  →  Yes", fill=WHITE, font=font(36, True))
    draw.line((822, 490, 1080, 490), fill="#30415b", width=2)
    draw.line((822, 490, 1045, 452), fill=MINT, width=5)
    draw.ellipse((1035, 442, 1055, 462), fill=ORANGE)
    draw.text((68, 526), "Datos públicos · Pipeline reproducible · Demo Streamlit", fill=BLUE, font=font(20, True))
    paths.append(save_slide(image, 1))

    # 2. Dataset and imbalance
    image, draw = base(2, "01 · Datos")
    title(draw, "La clase positiva es minoritaria")
    card(draw, (64, 174, 510, 530))
    draw.text((94, 205), "7.043", fill=WHITE, font=font(54, True))
    label(draw, (96, 275), "clientes · 21 columnas", size=22)
    draw.text((96, 355), "26,54%", fill=MINT, font=font(48, True))
    label(draw, (97, 417), "etiquetas de abandono (Yes)", size=20)
    draw.text((96, 477), "Fuente: Telco Customer Churn · Kaggle / IBM", fill=MUTED, font=font(15))
    card(draw, (545, 174, 1216, 530))
    label(draw, (582, 205), "Distribución de la etiqueta", size=21)
    x0, x1, y0, y1 = 582, 1178, 280, 340
    draw.rounded_rectangle((x0, y0, x1, y1), radius=14, fill="#26364d")
    split = x0 + int((x1 - x0) * 5174 / 7043)
    draw.rounded_rectangle((x0, y0, split + 20, y1), radius=14, fill=BLUE)
    draw.rectangle((split, y0, x1, y1), fill=MINT)
    draw.text((585, 365), "No  ·  5.174  ·  73,46%", fill=WHITE, font=font(22, True))
    draw.text((585, 410), "Yes ·  1.869  ·  26,54%", fill=MINT, font=font(22, True))
    draw.text((585, 469), "La referencia mayoritaria tiene 73,46% de accuracy y 0% de recall.", fill=ORANGE, font=font(17, True))
    paths.append(save_slide(image, 2))

    # 3. Method
    image, draw = base(3, "02 · Método")
    title(draw, "Prueba reservada para una evaluación honesta")
    blocks = [
        (64, "01", "Preparar", "Imputación, escalado\ny categorías codificadas"),
        (352, "02", "Separar", "80% train · 20% test\nEstratificado · semilla 42"),
        (640, "03", "Seleccionar", "Validación cruzada\n5 pliegues en train"),
        (928, "04", "Evaluar", "Test reservado una vez\nUmbral fijado en train"),
    ]
    for x, number, heading, body in blocks:
        card(draw, (x, 225, x + 250, 455))
        draw.text((x + 26, 251), number, fill=MINT, font=font(26, True))
        draw.text((x + 26, 302), heading, fill=WHITE, font=font(26, True))
        draw.multiline_text((x + 26, 360), body, fill=MUTED, font=font(19), spacing=8)
    draw.line((314, 340, 342, 340), fill=BLUE, width=3)
    draw.line((602, 340, 630, 340), fill=BLUE, width=3)
    draw.line((890, 340, 918, 340), fill=BLUE, width=3)
    card(draw, (64, 500, 1216, 590), CARD_LIGHT)
    draw.text((94, 527), "Modelo elegido", fill=MUTED, font=font(18))
    draw.text((274, 522), "Random Forest balanceado", fill=WHITE, font=font(24, True))
    draw.text((780, 527), "customerID fuera de los predictores", fill=MINT, font=font(18, True))
    paths.append(save_slide(image, 3))

    # 4. Headline metrics and confusion matrix
    image, draw = base(4, "03 · Resultados")
    title(draw, "El ranking supera la referencia")
    metrics = [(64, "67,90%", "Average Precision", MINT), (340, "84,50%", "ROC-AUC", BLUE), (616, "75,40%", "Recall · umbral 0,4838", ORANGE)]
    for x, value, caption, color in metrics:
        card(draw, (x, 176, x + 248, 322))
        draw.text((x + 22, 202), value, fill=color, font=font(36, True))
        draw.text((x + 22, 270), caption, fill=MUTED, font=font(17))
    card(draw, (900, 176, 1216, 514))
    label(draw, (927, 202), "Matriz de confusión", size=19)
    label(draw, (927, 247), "Pred. No", color=WHITE, size=15)
    label(draw, (1071, 247), "Pred. Yes", color=WHITE, size=15)
    cells = [
        ((925, 280, 1055, 358), "781", "TN", CARD_LIGHT),
        ((1070, 280, 1200, 358), "254", "FP", "#573638"),
        ((925, 370, 1055, 448), "92", "FN", "#573638"),
        ((1070, 370, 1200, 448), "282", "TP", "#20473f"),
    ]
    for box, value, kind, fill in cells:
        draw.rounded_rectangle(box, radius=12, fill=fill)
        x, y, _, _ = box
        draw.text((x + 17, y + 8), value, fill=WHITE, font=font(28, True))
        draw.text((x + 89, y + 27), kind, fill=MUTED, font=font(15, True))
    draw.text((927, 472), "Test: 1.409 filas · 374 positivos", fill=MUTED, font=font(15))
    card(draw, (64, 355, 862, 514))
    label(draw, (94, 380), "Average Precision en test", size=20)
    draw.text((94, 435), "Referencia", fill=MUTED, font=font(17))
    draw.rounded_rectangle((220, 440, 415, 465), radius=10, fill="#30415b")
    draw.rounded_rectangle((220, 440, 272, 465), radius=10, fill=BLUE)
    draw.text((430, 435), "26,54%", fill=MUTED, font=font(18, True))
    draw.text((94, 477), "Random Forest", fill=WHITE, font=font(17, True))
    draw.rounded_rectangle((220, 482, 800, 507), radius=10, fill="#30415b")
    draw.rounded_rectangle((220, 482, 615, 507), radius=10, fill=MINT)
    draw.text((650, 477), "67,90%", fill=MINT, font=font(18, True))
    paths.append(save_slide(image, 4))

    # 5. Operating interpretation
    image, draw = base(5, "04 · Interpretación")
    title(draw, "Más detección implica más alertas")
    card(draw, (64, 175, 1216, 325))
    draw.text((96, 207), "374", fill=WHITE, font=font(48, True))
    label(draw, (98, 268), "abandonos reales en test", size=18)
    draw.text((405, 207), "282", fill=MINT, font=font(48, True))
    label(draw, (407, 268), "detectados · recall 75,40%", size=18)
    draw.text((770, 207), "92", fill=RED, font=font(48, True))
    label(draw, (772, 268), "no detectados", size=18)
    draw.text((1010, 207), "536", fill=ORANGE, font=font(48, True))
    label(draw, (1012, 268), "alertas emitidas", size=18)
    card(draw, (64, 357, 1216, 535), CARD_LIGHT)
    draw.text((98, 391), "De las 536 alertas", fill=WHITE, font=font(25, True))
    draw.rounded_rectangle((98, 455, 1159, 495), radius=12, fill="#26364d")
    cut = 98 + int(1061 * 282 / 536)
    draw.rounded_rectangle((98, 455, cut + 12, 495), radius=12, fill=MINT)
    draw.rectangle((cut, 455, 1159, 495), fill="#a9555c")
    draw.text((98, 505), "282 verdaderos positivos (52,61% de precisión)", fill=MINT, font=font(17, True))
    draw.text((700, 505), "254 falsos positivos", fill=RED, font=font(17, True))
    draw.text((66, 580), "El umbral es una decisión operativa: hacen falta costos y capacidad de contacto.", fill=ORANGE, font=font(21, True))
    paths.append(save_slide(image, 5))

    # 6. Deployment and next steps
    image, draw = base(6, "05 · Despliegue y cierre")
    title(draw, "Prototipo desplegado; impacto por validar")
    card(draw, (64, 175, 610, 530))
    draw.text((98, 212), "Demo Streamlit", fill=MINT, font=font(26, True))
    draw.multiline_text(
        (98, 274),
        "Explora la inferencia con\nvalores de ejemplo.",
        fill=WHITE,
        font=font(23),
        spacing=12,
    )
    draw.multiline_text(
        (98, 364),
        "tdsptemplatejtorresleproject-\nxmwh9e9w4mhzebcxg6ufmi.streamlit.app",
        fill=BLUE,
        font=font(18, True),
        spacing=7,
    )
    draw.text((98, 475), "No usar para decidir sobre clientes reales.", fill=ORANGE, font=font(17, True))
    card(draw, (650, 175, 1216, 530))
    draw.text((687, 212), "Antes de un piloto", fill=WHITE, font=font(26, True))
    steps = [
        "01  Datos actuales y representativos",
        "02  Calibración, sesgo y estabilidad",
        "03  Costos, capacidad y umbral",
        "04  Piloto controlado de retención",
    ]
    for index, item in enumerate(steps):
        y = 285 + index * 53
        draw.ellipse((690, y + 2, 710, y + 22), fill=[MINT, BLUE, ORANGE, RED][index])
        draw.text((730, y - 2), item, fill=WHITE, font=font(19))
    draw.text((66, 582), "Resultado académico: un proceso trazable y una evaluación reproducible.", fill=MINT, font=font(21, True))
    paths.append(save_slide(image, 6))

    return paths


def synthesize(text: str, destination: Path) -> None:
    command = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(NARRATION_SCRIPT),
        "-Text",
        text,
        "-OutFile",
        str(destination),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    if not destination.is_file() or destination.stat().st_size < 1000:
        raise RuntimeError(f"No se generó audio válido para {destination.name}.")


def build_video(slides: list[Path], output: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    with tempfile.TemporaryDirectory(prefix="tdsp_acceptance_video_") as work:
        temp = Path(work)
        segments: list[Path] = []
        for index, (slide, words) in enumerate(zip(slides, NARRATION, strict=True), start=1):
            audio_path = temp / f"narration_{index:02d}.wav"
            segment_path = temp / f"segment_{index:02d}.mp4"
            synthesize(words, audio_path)
            command = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-loop",
                "1",
                "-framerate",
                "30",
                "-i",
                str(slide),
                "-i",
                str(audio_path),
                "-vf",
                "scale=1280:720:flags=lanczos,format=yuv420p",
                "-af",
                "apad=pad_dur=0.65",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "25",
                "-tune",
                "stillimage",
                "-c:a",
                "aac",
                "-b:a",
                "112k",
                "-movflags",
                "+faststart",
                "-shortest",
                str(segment_path),
            ]
            subprocess.run(command, check=True)
            segments.append(segment_path)

        concat_list = temp / "segments.txt"
        concat_list.write_text(
            "".join(f"file '{path.as_posix()}'\n" for path in segments), encoding="utf-8"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "25",
            "-tune",
            "stillimage",
            "-c:a",
            "aac",
            "-b:a",
            "112k",
            "-movflags",
            "+faststart",
            str(output),
        ]
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=VIDEO_PATH, help="Ruta del MP4 generado.")
    args = parser.parse_args()
    if os.name != "nt":
        raise SystemExit("La narración automatizada requiere Windows y una voz SAPI en español.")
    slides = render_slides()
    build_video(slides, args.output.resolve())
    print(f"Diapositivas: {SLIDES_DIR}")
    print(f"Video: {args.output.resolve()} ({args.output.resolve().stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
