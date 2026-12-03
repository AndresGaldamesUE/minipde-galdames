# MiniPDE

Proyecto transversal de la asignatura **Métodos Numéricos en Ecuaciones
en Derivadas Parciales**.

## Objetivo

Desarrollar progresivamente un pequeño solver modular para ecuaciones
en derivadas parciales, aplicando:

- discretización espacial;
- condiciones de contorno;
- resolución de sistemas lineales y no lineales;
- integración temporal;
- análisis de estabilidad;
- verificación numérica;
- pruebas automatizadas;
- control de versiones con Git.

## Evolución prevista

| Versión | Contenido |
|---|---|
| v0.1 | Entorno, estructura, punto flotante y pruebas |
| v0.2 | Operadores de diferencias finitas |
| v0.3 | Ecuación de Poisson y condiciones de contorno |
| v0.4 | Solvers lineales y no lineales |
| v0.5 | Integradores temporales |
| v0.6 | Ecuación del calor |
| v0.7 | Ecuación de advección |
| v1.0 | Verificación, documentación y proyecto final |

## Instalación

### Crear el entorno virtual

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
```

## Ejemplos
```powershell
python examples/cancellation_demo.py
python examples/derivative_convergence.py
```

### v0.2
Operadores de diferencias finitas de segundo orden. Ejecute `python examples/derivative_convergence.py`.

### v0.3
Poisson 1D con Dirichlet y solución manufacturada. Ejecute `python examples/poisson_1d_dirichlet.py`.

### v0.4
Interfaz común `solve_linear_system`


### v0.4.1 - Ecuaciones y sistemas no lineales

Se añaden:
- `newton_scalar`: Newton escalar con amortiguación;
- `newton_system`: Newton vectorial con Jacobiano analítico o numérico y búsqueda de Armijo;
- un sistema no lineal 2x2;
- el problema `-u'' + lambda u^3 = f` con solución manufacturada;
- pruebas automáticas y monitorización de residuo, incremento y amortiguación.

Ejecute:
```powershell
python examples/nonlinear_scalar_demo.py
python examples/nonlinear_system_demo.py
python examples/nonlinear_poisson_1d.py
python -m pytest -q
```
---

## Actividad 1 — Difusión estacionaria con conductividad variable

**Autor:** Andres Galdames  
**Curso:** 2026–2027

### Objetivo

Implementar y verificar un modelo unidimensional de difusión
estacionaria con conductividad variable, generación interna y
condiciones de contorno de Dirichlet y Robin.

Se utiliza una discretización conservativa mediante diferencias
finitas, con conductividad evaluada en las interfaces mediante
media aritmética.

### Estudios numéricos

1. **Solución manufacturada:** verificación frente a una solución
   analítica conocida.
2. **Aplicación física:** estudio térmico de un componente electrónico
   con conductividad funcionalmente graduada y disipación interna
   distribuida.

En la aplicación física se comparan tres distribuciones de
conductividad con idéntica media aritmética:

| Configuración | Conductividad inicial | Conductividad final |
|---|---:|---:|
| A — Homogénea | 30 | 30 |
| B — Creciente | 20 | 40 |
| C — Decreciente | 40 | 20 |

Conductividades expresadas en W/(m·K).

Cada estudio utiliza cuatro mallas: 21, 41, 81 y 161 nodos.

Se comparan el solver directo de NumPy y el algoritmo de Thomas
integrado en MiniPDE.

### Instalación

Desde el directorio raíz del repositorio, en Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Entorno utilizado durante el desarrollo:

- Sistema operativo: Windows 10 (64 bits).
- Python 3.12.16.
- NumPy 2.5.5.
- SciPy 1.18.1.
- Matplotlib 3.11.2.

Las dependencias y sus versiones mínimas se encuentran
declaradas en `pyproject.toml`.

### Ejecución reproducible

Ejecutar los estudios numéricos completos:

```powershell
python examples/activity1_diffusion.py
```

Ejecutar las pruebas automatizadas:

```powershell
python -m pytest -q
```

Comprobar la calidad del código desarrollado:

```powershell
python -m ruff check src/minipde/models examples/activity1_diffusion.py tests/test_diffusion_stationary.py
```

### Organización del código

- `src/minipde/models/diffusion_stationary.py`:
  ensamblaje conservativo y balance energético.
- `src/minipde/linear_solvers.py`:
  métodos de resolución proporcionados por MiniPDE.
- `examples/activity1_diffusion.py`:
  definición y ejecución de los estudios numéricos.
- `tests/test_diffusion_stationary.py`:
  pruebas específicas del modelo desarrollado.

### Resultados generados

La ejecución del ejemplo genera automáticamente:

- `reports/activity1_convergence.csv`
- `reports/activity1_physical.csv`
- `reports/activity1_physical_summary.csv`
- Ocho figuras PNG en `reports/figures/`.

Las figuras se regeneran mediante el script y no se incluyen
en el control de versiones.

### Verificación

- 32 pruebas automatizadas superadas: 20 originales y 12 adicionales.
- Comparación con soluciones analíticas independientes.
- Normas de error L infinito y L2 discreta.
- Media y desviación típica del error nodal.
- Estimación del orden observado de convergencia.
- Comparación entre solvers y cálculo del residuo algebraico.
- Balance energético discreto y verificación física independiente.
- Verificación de la evacuación de calor por ambos extremos.

Se observa convergencia espacial de segundo orden en los casos
estudiados con conductividad variable.

### Limitaciones

El modelo supone conducción unidimensional, régimen estacionario,
conductividad independiente de la temperatura y pérdidas laterales
despreciables.

Los parámetros físicos son representativos de un caso idealizado,
no proceden de una caracterización experimental.

Los tiempos de resolución incluyen las operaciones auxiliares
de la interfaz de MiniPDE. Dependen del equipo y de las bibliotecas
numéricas utilizadas.

Aunque el algoritmo de Thomas tiene complejidad aritmética lineal,
la implementación actual conserva una representación matricial densa.

El uso de inteligencia artificial y las comprobaciones realizadas
se documentan en el informe técnico de la actividad.
