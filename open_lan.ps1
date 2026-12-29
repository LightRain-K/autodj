# Разрешить /rate в локальной сети (запускать от имени администратора).
$rule = "autodj rate 8765"
if (-not (Get-NetFirewallRule -DisplayName $rule -ErrorAction SilentlyContinue)) {
    New-NetFirewallRule -DisplayName $rule -Direction Inbound `
        -Protocol TCP -LocalPort 8765 -Action Allow -Profile Private,Domain | Out-Null
    Write-Host "Правило добавлено: $rule"
} else {
    Write-Host "Правило уже есть: $rule"
}
$ip = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
    Select-Object -First 1).IPAddress
Write-Host "Ссылка для телефона/друзей: http://$ip:8765/rate"
