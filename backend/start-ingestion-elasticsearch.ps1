# Local development service only. Production should use secured Elasticsearch.
$ErrorActionPreference = 'Stop'
$taskBackend = $PSScriptRoot
$taskElastic = Join-Path $taskBackend 'data/tools/elasticsearch-8.19.3/bin/elasticsearch.bat'
if (-not (Test-Path -LiteralPath $taskElastic)) {
    throw 'Elasticsearch is not installed in data/tools. See INGESTION.md for installation options.'
}
try {
    $taskHealth = Invoke-RestMethod -Uri 'http://127.0.0.1:9201' -TimeoutSec 2
    Write-Output "Elasticsearch is already running: $($taskHealth.version.number) at http://127.0.0.1:9201"
    return
} catch { }
$env:ES_JAVA_OPTS = '-Xms256m -Xmx256m'
$taskProcess = Start-Process -FilePath $taskElastic -ArgumentList '-Ediscovery.type=single-node','-Expack.security.enabled=false','-Expack.ml.enabled=false','-Enetwork.host=127.0.0.1','-Ehttp.port=9201','-Etransport.port=9301' -WindowStyle Hidden -RedirectStandardOutput (Join-Path $taskBackend 'data/tools/elasticsearch.stdout.log') -RedirectStandardError (Join-Path $taskBackend 'data/tools/elasticsearch.stderr.log') -PassThru
$taskProcess.Id | Set-Content (Join-Path $taskBackend 'data/tools/elasticsearch.pid')
Write-Output 'Starting Elasticsearch at http://127.0.0.1:9201. See data/tools/elasticsearch.stdout.log for readiness.'
