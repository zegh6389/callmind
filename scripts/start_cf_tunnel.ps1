$ErrorActionPreference = 'Continue'
$cfPath = 'D:\voice agent\callmind\cloudflared.exe'
if (-not (Test-Path $cfPath)) {
  Write-Output 'downloading cloudflared...'
  Invoke-WebRequest -Uri 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile $cfPath -UseBasicParsing
}
Write-Output "using: $cfPath"
Remove-Item 'D:\voice agent\callmind\cf2.out' -ErrorAction SilentlyContinue
Start-Process -FilePath $cfPath -ArgumentList 'tunnel','--url','http://localhost:8080' -RedirectStandardOutput 'D:\voice agent\callmind\cf2.out' -RedirectStandardError 'D:\voice agent\callmind\cf2.err' -WindowStyle Hidden
$url = $null
for ($i = 0; $i -lt 25; $i++) {
  Start-Sleep -Seconds 3
  foreach ($f in @('D:\voice agent\callmind\cf2.out','D:\voice agent\callmind\cf2.err')) {
    if (Test-Path $f) {
      $m = Select-String -Path $f -Pattern 'https://[a-z0-9-]+.trycloudflare.com' | Select-Object -First 1
      if ($m) { $url = $m.Matches[0].Value; break }
    }
  }
  if ($url) { break }
}
if ($url) { Write-Output "CF TUNNEL: $url" } else { Write-Output 'TUNNEL FAILED'; Get-Content 'D:\voice agent\callmind\cf2.err' -ErrorAction SilentlyContinue | Select-Object -First 12; Get-Content 'D:\voice agent\callmind\cf2.out' -ErrorAction SilentlyContinue | Select-Object -First 12 }
