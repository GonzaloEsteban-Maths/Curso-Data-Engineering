import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt

# Crear datos de ejemplo (simulan personas que compran y no compran)
np.random.seed(42)
comprar = pd.DataFrame({
    'edad': np.random.normal(35, 5, 200),
    'ingresos': np.random.normal(50000, 8000, 200)
})

no_comprar = pd.DataFrame({
    'edad': np.random.normal(40, 5, 200),
    'ingresos': np.random.normal(45000, 10000, 200)
})

# Función para calcular el % de solapamiento entre dos listas de valores
def solapamiento(data1, data2):
    kde1 = stats.gaussian_kde(data1)  # Curva suavizada del primer grupo
    kde2 = stats.gaussian_kde(data2)  # Curva suavizada del segundo grupo
    
    # Rango común de valores para comparar las dos curvas
    x = np.linspace(min(data1.min(), data2.min()), max(data1.max(), data2.max()), 1000)
    
    # Evaluar ambas curvas en ese rango
    y1 = kde1(x)
    y2 = kde2(x)
    
    # Calcular la zona que se solapan (área común bajo las curvas)
    area = np.trapz(np.minimum(y1, y2), x)
    
    return area * 100, x, y1, y2  # Devolver porcentaje y datos para graficar

# Analizar cada variable
for col in comprar.columns:
    solap, x, y1, y2 = solapamiento(comprar[col], no_comprar[col])
    
    # Mostrar resultado
    print(f"{col}: {solap:.2f}% de solapamiento")
    
    # Dibujar las curvas de densidad y la zona común
    plt.figure()
    plt.plot(x, y1, label='Comprar')
    plt.plot(x, y2, label='No comprar')
    plt.fill_between(x, np.minimum(y1, y2), color='gray', alpha=0.3)
    plt.title(f"{col} - Solapamiento: {solap:.2f}%")
    plt.xlabel(col)
    plt.ylabel("Densidad")
    plt.legend()
    plt.tight_layout()
    plt.show()
