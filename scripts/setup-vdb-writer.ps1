param([string]$InstallRoot = (Join-Path $env:LOCALAPPDATA 'Sublayer/runtimes/vdb-writer'))
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $InstallRoot | Out-Null
$archive = Join-Path $InstallRoot 'micromamba.tar.bz2'
$manager = Join-Path $InstallRoot 'Library/bin/micromamba.exe'
if (!(Test-Path $manager)) {
    curl.exe -L --fail 'https://micro.mamba.pm/api/micromamba/win-64/latest' -o $archive
    if ($LASTEXITCODE) { throw 'Unable to download micromamba' }
    tar -xf $archive -C $InstallRoot Library/bin/micromamba.exe
    if ($LASTEXITCODE) { throw 'Unable to extract micromamba' }
}
& $manager create -y -r (Join-Path $InstallRoot 'mamba') -p (Join-Path $InstallRoot 'env') -c conda-forge 'python=3.12' 'openvdb=12' numpy
if ($LASTEXITCODE) { throw 'Unable to install OpenVDB writer runtime' }
