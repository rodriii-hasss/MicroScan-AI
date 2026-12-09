# Manual de instalación — MicroScan AI v3.0

## Requisitos

Windows 10/11, Git, Docker Desktop con contenedores Linux y WSL 2 correctamente configurado, navegador actualizado, conexión a Internet para construir la imagen. El entorno probado usa Python 3.11 dentro de Docker, CPU PyTorch, límite de 2 GiB de RAM para el contenedor y 2 CPU. Docker Desktop necesita recursos adicionales del equipo. No se requiere GPU, cuenta de nube ni dominio.

## 1. Descargar el código

En PowerShell, desde una carpeta elegida por el evaluador:

```powershell
git clone https://github.com/rodriii-hasss/MicroScan-AI.git
cd MicroScan-AI
```

Si el repositorio es privado, solicitar acceso al responsable. No introducir tokens en los comandos ni compartir credenciales.

## 2. Preparar recursos científicos

Solicitar al responsable `MicroScan-AI-Recursos-v3.zip` solo si está autorizado compartirlo. El ZIP se preparó localmente y no está publicado en GitHub. Contiene `models/`, `datasets/bbbc038/`, `datasets/bbbc038_final/` y `reports/`. No contiene el dataset NIH/NLM ni BBBC041 completo; estos se obtienen de sus fuentes si se requiere repetir experimentos.

Desde la raíz de la copia nueva (ajustar la ubicación del ZIP si es distinta):

```powershell
$zip = "$HOME\Downloads\MicroScan-AI-Recursos-v3.zip"
if (-not (Test-Path $zip)) { throw "No se encontro el paquete" }
Expand-Archive -Path $zip -DestinationPath (Get-Location).Path -Force
```

Usar una copia nueva para no sobrescribir modelos propios. Verificar los seis archivos con el manifiesto de hashes capturado del paquete original:

```powershell
Get-Content .\docs\modelos.sha256 | ForEach-Object {
    $hash, $ruta = $_ -split '  ', 2
    if (-not (Test-Path -LiteralPath $ruta)) { throw "Falta $ruta" }
    $actual = (Get-FileHash -LiteralPath $ruta -Algorithm SHA256).Hash
    if ($actual -ne $hash) { throw "Hash diferente: $ruta" }
    Write-Host "OK $ruta"
}
```

Esto comprueba coincidencia con las huellas registradas, no acredita procedencia clínica ni valida todos los datos del ZIP. No cargar checkpoints desconocidos.

## 3. Iniciar y probar

Cerrar cualquier servidor que ya ocupe el puerto 8000 (sin borrar volúmenes). Abrir Docker Desktop y ejecutar:

```powershell
docker compose -f compose.yaml -f compose.local.yaml up --build -d
docker compose -f compose.yaml -f compose.local.yaml ps
docker compose -f compose.yaml -f compose.local.yaml exec app python -m unittest discover -s tests -v
```

Visitar http://127.0.0.1:8000/. Para verificar los recursos y rutas:

```powershell
$base = 'http://127.0.0.1:8000'
foreach ($r in @('/','/virtual','/advanced','/autonomous','/research','/biomedical','/biomedical-field','/project','/api/health','/api/biomedical/status')) {
    $code = curl.exe -s -o NUL -w '%{http_code}' "$base$r"
    Write-Host "$code $r"
}
Invoke-RestMethod "$base/api/health"
Invoke-RestMethod "$base/api/biomedical/status" | Select-Object available,model
Invoke-RestMethod "$base/api/project/status" | ConvertTo-Json -Depth 8
```

Esperar HTTP 200 en las rutas y disponibilidad de los modelos. Un código 200 por sí solo no acredita inferencia correcta. El registro SQLite se inicializa al usar el módulo de investigación; si falta el registro, abrir `/research` y sincronizar. El volumen de la instalación es independiente cuando se utiliza un nombre de proyecto Compose distinto.

Pruebas manuales: ejecutar ejemplo sintético y segmentación U-Net; elegir muestra de validación en microscopio y escaneo autónomo; revisar informes; analizar un recorte autorizado NIH/NLM; usar una imagen original sin anotaciones para el detector BBBC041 y revisar propuestas. No confundir un informe de comparación con una imagen de entrada. La cadena detector–clasificador no tiene validación clínica ni de P. vivax.

## 4. Detener y diagnosticar

```powershell
docker compose -f compose.yaml -f compose.local.yaml logs --tail=50 app
docker compose -f compose.yaml -f compose.local.yaml down
```

No usar `down -v` salvo que se quiera eliminar el registro. No mezclar overrides local y cloud. Si falta un modelo, verificar carpeta `models` y hashes. Si el puerto está ocupado, detener únicamente el proceso o contenedor conocido. Si el navegador rechaza una solicitud, usar la dirección exacta `127.0.0.1:8000`, no cambiar el control de origen para evitar errores. Si falla Docker, revisar WSL 2 y contenedores Linux. La compilación inicial puede ser lenta por las dependencias.

## Alternativa sin Docker

Con Python 3.11 y los recursos en la raíz:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe backend/server.py
```

Abrir http://127.0.0.1:8000/. Detener con Ctrl+C. Las versiones de dependencias no están fijadas exactamente; registrar las versiones instaladas si se repiten experimentos. No exponer directamente el servidor Python a Internet. El despliegue remoto no forma parte de esta instalación.
