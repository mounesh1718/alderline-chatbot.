@echo off
cd /d "%~dp0"
curl.exe -fsS http://127.0.0.1:9201 >nul 2>nul
if not errorlevel 1 (
    echo Elasticsearch is already running at http://127.0.0.1:9201
    exit /b 0
)
if not exist "data\tools\elasticsearch-8.19.3\bin\elasticsearch.bat" (
    echo Install Elasticsearch 8.19.3 under backend\data\tools or configure ELASTICSEARCH_URL.
    exit /b 1
)
set "ES_JAVA_OPTS=-Xms256m -Xmx256m"
call "data\tools\elasticsearch-8.19.3\bin\elasticsearch.bat" -Ediscovery.type=single-node -Expack.security.enabled=false -Expack.ml.enabled=false -Enetwork.host=127.0.0.1 -Ehttp.port=9201 -Etransport.port=9301
