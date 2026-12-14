param(
    [Parameter(Mandatory = $true)][string]$Text,
    [Parameter(Mandatory = $true)][string]$OutFile
)

$ErrorActionPreference = "Stop"
$speaker = New-Object -ComObject SAPI.SpVoice
$voiceToken = $null
foreach ($candidate in $speaker.GetVoices()) {
    $name = $candidate.GetAttribute("Name")
    if ($name -match "Sabina|Spanish|Espa[nñ]ol|Helena") {
        $voiceToken = $candidate
        if ($name -match "Sabina") { break }
    }
}
if ($null -eq $voiceToken) {
    throw "No se encontró una voz española de SAPI instalada."
}

$speaker.Voice = $voiceToken
$speaker.Rate = -1
$speaker.Volume = 100
$stream = New-Object -ComObject SAPI.SpFileStream
$stream.Open($OutFile, 3, $false)
$speaker.AudioOutputStream = $stream
[void]$speaker.Speak($Text)
$stream.Close()
