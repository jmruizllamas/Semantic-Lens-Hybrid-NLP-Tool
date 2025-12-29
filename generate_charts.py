import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Configuración de estilo para que luzca profesional (tipo publicación académica)
sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

# Crear carpeta de imágenes si quieres organizarlo, si no, se guardan en la raíz
# os.makedirs("images", exist_ok=True)

# ==========================================
# DATOS (Basados en el estudio experimental)
# ==========================================
models = ['Jaccard (Baseline)', 'TF-IDF', 'GloVe', 'Sentence-BERT']
accuracy_scores = [0.884, 0.912, 0.876, 0.965]
latency_times = [0.12, 0.35, 1.40, 45.20]  # ms por consulta

# Colores corporativos/académicos
# Gris para modelos base, Azul destacado para el ganador en precisión, Rojo para el costo computacional
colors_acc = ['#b0b0b0', '#b0b0b0', '#b0b0b0', '#2E86C1']  # Azul para SBERT
colors_lat = ['#b0b0b0', '#b0b0b0', '#b0b0b0', '#C0392B']  # Rojo para SBERT (Alto costo)


# ==========================================
# GRÁFICO 1: COMPARACIÓN DE PRECISIÓN (ACCURACY)
# ==========================================
def plot_accuracy():
    plt.figure(figsize=(10, 6))

    # Crear gráfico de barras
    bars = plt.bar(models, accuracy_scores, color=colors_acc, edgecolor='black', alpha=0.8)

    # Ajustar límites del eje Y para resaltar las diferencias (zoom en la parte superior)
    plt.ylim(0.8, 1.0)

    # Títulos y etiquetas en INGLÉS para el reporte
    plt.title('Accuracy Comparison: Intent Detection Models', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Accuracy Score (0.0 - 1.0)', fontsize=12)
    plt.xlabel('Inference Engine', fontsize=12)

    # Añadir el valor exacto encima de cada barra
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                 f'{height:.3f}',
                 ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Guardar imagen
    plt.tight_layout()
    plt.savefig('accuracy_comparison_chart.png', dpi=300)
    print("[INFO] Gráfico generado: accuracy_comparison_chart.png")
    plt.close()


# ==========================================
# GRÁFICO 2: COMPARACIÓN DE LATENCIA (RENDIMIENTO)
# ==========================================
def plot_latency():
    plt.figure(figsize=(10, 6))

    # Crear gráfico de barras
    bars = plt.bar(models, latency_times, color=colors_lat, edgecolor='black', alpha=0.8)

    # ¡IMPORTANTE! Usar escala logarítmica porque la diferencia es masiva (0.12 vs 45)
    # Sin escala logarítmica, las barras pequeñas no se verían.
    plt.yscale('log')

    # Títulos y etiquetas en INGLÉS
    plt.title('Inference Latency per Query (Log Scale)', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Time in Milliseconds (ms) - Log Scale', fontsize=12)
    plt.xlabel('Inference Engine', fontsize=12)

    # Añadir cuadrícula menor para facilitar lectura logarítmica
    plt.grid(True, which="minor", ls="--", alpha=0.3)

    # Añadir el valor exacto encima de cada barra
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height * 1.1,  # Multiplicar para ajustar en log
                 f'{height:.2f} ms',
                 ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')

    # Guardar imagen
    plt.tight_layout()
    plt.savefig('latency_chart.png', dpi=300)
    print("[INFO] Gráfico generado: latency_chart.png")
    plt.close()


if __name__ == "__main__":
    plot_accuracy()
    plot_latency()