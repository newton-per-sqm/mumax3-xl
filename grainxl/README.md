# MuMax³ XL – GrainXL

Quellcode-Erweiterung für Linux und separater Streufeldrechner. Zielstand ist
[MuMax³ 3.12, Commit 6d9d4a0](https://github.com/mumax/3/tree/6d9d4a07bee7ca8501697b28af8a8e9e6014478f).
Die Erweiterung ergänzt neue Skriptbefehle. Der Standard unterstützt weiterhin 256 Materialregionen. Optional sind 1.024 und 4.096 Regionen verfügbar.

[GitHub Actions](https://github.com/newton-per-sqm/mumax3-xl/actions/workflows/grainxl.yml) prüft den CPU-Kern und die Go/cgo-Anbindung. Der Workflow baut alle drei Profile mit CUDA 12.6 für Compute Capability 8.6, prüft die Regionsindizes und übersetzt vier MX3-Skripte. Der Standardlauf verwendet zum Linken eine CUDA-Treiberattrappe. Die numerischen Simulationstests auf einer NVIDIA-GPU sind separat auszuführen.

## 1. Streufeld mit einer vorhandenen MuMax³-Installation

Im vorhandenen Skript nach der Relaxation oder am gewünschten Zeitpunkt die physikalische Magnetisierung exportieren.

```go
OutputFormat = OVF2_BINARY
SaveAs(m_full,"Mfull")
```

Im Unterverzeichnis `grainxl/` mit Linux, einem C++17-Compiler, Make, Python ab 3.10 und NumPy ausführen.

```bash
make test
python3 grainxl.py probe.out/Mfull.ovf unten.csv --gap-nm -50
python3 grainxl.py probe.out/Mfull.ovf punkt.csv --point-nm 0 0 -62
```

Die Ausgabe enthält x, y, z in Metern relativ zur Netzmitte sowie Bx, By und Bz in Tesla. Bereits vorhandene CSV-Dateien werden nicht überschrieben. Das Programm akzeptiert rechteckige MuMax³-OVF2-Dateien mit einem Segment in Text oder Binary 4. Die Größe muss in A/m vorliegen. Die normierte Magnetisierung m allein enthält weder Msat noch den Füllgrad. Eine OVF-Datei enthält keine zuverlässige Information über Periodizität. Nur für isolierte Proben verwenden.

## 2. MuMax³ mit den neuen Befehlen bauen

Vorausgesetzt wird ein Linux-System mit funktionierender MuMax³-Bauumgebung, NVIDIA-GPU, passendem CUDA Toolkit samt nvcc, GCC/G++, Go ab 1.22.4 mit cgo, Git, Make, Python und NumPy. Siehe [Upstream-Bauanleitung](https://github.com/mumax/3/blob/6d9d4a07bee7ca8501697b28af8a8e9e6014478f/README.md). Die Skripte unten werden aus dem Verzeichnis `grainxl/` gestartet.

```bash
bash build-linux.sh
bash check-linux.sh
./mumax3-xl -http="" examples/micromagnet.mx3
```

Das Bauskript ermittelt CUDA_HOME über nvcc und CUDA_CC über die erste GPU. Bei Bedarf beide Umgebungsvariablen vorgeben, etwa CUDA_HOME=/opt/cuda und CUDA_CC=86 für Compute Capability 8.6. Die Erweiterung ist bereits in `engine/` und `internal/grainxl/` enthalten. Das Skript legt die ausführbare Datei lokal neben dem Bauskript ab. Es werden keine neuen CUDA-Kernel benötigt.

### Materialregionen

Die Breite wird beim Bauen festgelegt. Die Programme können nebeneinander liegen. Die folgenden Befehle gelten im Verzeichnis `grainxl/`.

| Profil | Bauen | GPU-Test | Programm | IDs | Karte je Zelle | Eine Paar-Tabelle |
|---|---|---|---|---|---:|---:|
| 8 Bit | `bash build-linux.sh` | `bash check-linux.sh` | `mumax3-xl` | 0–255 | 1 Byte | 128,5 KiB |
| 10 Bit | `bash build-linux.sh 10` | `bash check-linux.sh 10` | `mumax3-xl-r10` | 0–1.023 | 2 Byte | 2,002 MiB |
| 12 Bit | `bash build-linux.sh 12` | `bash check-linux.sh 12` | `mumax3-xl-r12` | 0–4.095 | 2 Byte | 32,008 MiB |

Bei mehr als 256 Materialregionen zuerst 10 Bit wählen. Beide größeren Profile speichern IDs als uint16 und begrenzen den zulässigen Bereich vor der Indizierung. Der Build erzeugt die CUDA-Kernel und Go-Wrapper in einer eigenen temporären Kopie. Die normale Quellkopie bleibt beim 8-Bit-Profil. Der Parameter `NREGION` liefert die Anzahl im aktuell gestarteten Programm.

```go
// Beispiel im 10- oder 12-Bit-Programm
SetGridSize(128,128,1)
SetCellSize(2e-9,2e-9,2e-9)
DefRegion(700, Circle(100e-9))
Msat = 800e3
Msat.SetRegion(700, 1.4e6)
Print(NREGION)
```

**Speicherbedarf.** Für N Materialregionen belegt jede symmetrische Float32-Kopplungstabelle 4 × N × (N + 1) / 2 Byte. Normalerweise ist eine Tabelle für Aex aktiv. Mit DMI kommt eine zweite hinzu. Weitere Tabellen können nach Bedarf auf der GPU verbleiben. Der Host hält pro Kopplung drei Arrays, zusammen über alle drei Kopplungen rund 18 MiB bei 10 Bit und 288 MiB bei 12 Bit. Auch die Neuberechnung der Tabellen wächst quadratisch. Eine skalare Parameterkomponente benötigt pro hochgeladener Tabelle 4 × N Byte.

Bei 1.024 × 1.024 × 16 Zellen belegt die Regionskarte 16 MiB im Standard und 32 MiB bei 10 oder 12 Bit. Mit einer Austauschtabelle ergeben sich gegenüber dem Standard etwa 17,88 MiB bzw. 47,88 MiB Mehrbedarf. Das sind Teilbeträge. Magnetisierung, FFT, Solver, GrainXL-Karten, temporäre Kopien und weitere Felder kommen hinzu. Für viele Körner mit unterschiedlichen Kristallachsen allein reicht das Standardprofil. Eine GrainXL-ID wird durch die Profilwahl nicht automatisch zur Materialregion.

## 3. Körner und Materialparameter

```go
SetGridSize(256,128,6)
SetCellSize(2e-9,2e-9,4e-9)
Msat = 1.4e6
Aex = 20e-12
ext_MakeGrainsXL(4096,12345)
for i:=1; i<=4096; i++ {
    ext_SetGrainU(i,5e4,vector(randNorm(),randNorm(),randNorm()))
}
ext_GrainExchange(0.85)
SaveAs(ext_GrainID(),"grainID")
```

| Befehl | Wirkung |
| --- | --- |
| `ext_MakeGrainsXL(n,seed)` | Exakt n Voronoi-Zentren in aktiven xy-Spalten. Die IDs setzen sich in z fort. |
| `ext_Make3DGrainsXL(n,seed)` | Exakt n Zentren in aktiven Volumenzellen. |
| `ext_SetGrainU(id,Ku1,u)` | Uniaxiale Anisotropie in J/m³. Die Achse wird normiert. |
| `ext_SetGrainC(id,Kc1,u,v)` | Kubische Anisotropie erster Ordnung in J/m³. Die zweite Achse wird orthogonalisiert. |
| `ext_GrainExchange(s)` | Multipliziert die bestehende Kopplung über Korngrenzen mit s. Ohne Aufruf bleibt sie unverändert. |
| `ext_GrainID()`, `ext_GrainKu()`, `ext_GrainKc()` | Ausgabefelder für Save oder SaveAs. |
| `ext_GrainAxis()`, `ext_GrainAxis2()` | Erste Achse bzw. zweite kubische Achse. Nur bei zugehöriger Anisotropie physikalisch relevant. |

Korn-IDs laufen von 1 bis n. ID 0 ist Vakuum. Die separate uint32-Karte vermeidet die Wiederverwendung einer Materialregion als Korn-ID. Die Obergrenze von 2²⁴ sorgt für exakte Darstellung beim Float32-Export. Die Zahl aktiver Spalten bzw. Zellen und der verfügbare Speicher begrenzen n zusätzlich. Bei 512 × 256 nm² und 4096 Körnern beträgt die mittlere Kornfläche 32 nm², entsprechend ca. 6,38 nm flächengleichem Kreisdurchmesser. Für einen gewünschten Durchmesser d ist n ≈ 4 A / (π d²) ein Ausgangspunkt. Die Größenverteilung entsteht durch die zufälligen Zentren.

Der Generator zieht Zellmittelpunkte ohne Zurücklegen und sucht den nächsten mit einem k-d-Baum in physikalischen Koordinaten. Die Zuordnung ist euklidisch, auch über Lücken der Probe hinweg. Die Körner sind deshalb bei unterbrochenen Geometrien unter Umständen nicht zusammenhängend. Der Seed bestimmt nur die Tessellierung. Zufallsachsen folgen dem separaten MuMax³-Zufallszahlengenerator. Das Verfahren hat andere Randstatistiken als der bestehende unendliche Voronoi-Generator.

Die letzte U- oder C-Zuweisung ersetzt die vorherige desselben Korns. Ohne Zuweisung ist die zusätzliche Anisotropie null. Die normalen Materialparameter wie Msat, Aex und alpha bleiben regionsbasiert. Die Körner ergänzen B_custom und Edens_custom, die in B_eff und der Gesamtenergie enthalten sind. Bestehende Ku1- und Kc1-Terme addieren sich dazu. Für reine Kornanisotropie diese Standardterme auf null belassen. RemoveCustomFields und RemoveCustomEnergies entfernen auch die GrainXL-Beiträge.

Die GPU erhält die statischen Parameterkarten vor der ersten Feldauswertung bzw. nach einer Änderung. Für die Anisotropie werden die vorhandenen CUDA-Kernel und Energiefaktoren −1/2 (uniaxial) und −1/4 (kubisch) verwendet. Die optionale Austauschkorrektur speichert bis zu sechs gerichtete Nachbarkarten und verwendet pro Bindung die zusätzliche Feldkomponente

```text
ΔB_i = 2 (s − 1) A_ij (m_j − m_i) / (Ms_i h_ij²).
```

Hier ist A_ij die bereits in MuMax³ berechnete Bindungsstärke. Die Energie folgt aus −M·ΔB/2. Der Speicherbedarf wächst linear mit Zellen und Körnern. Mehrere zusätzliche GPU-Operationen pro Zeitschritt können die Simulation verlangsamen.

**Gültigkeitsbereich** – Offene Randbedingungen. Geometrie, Materialregionen und Netz vor den Körnern festlegen und unverändert lassen. Ein Aufruf des Generators pro Simulation. Keine bewegten Fenster. Für die optionale Austauschskalierung sind binäre Geometrie, positive Msat, keine DMI und zeitlich konstante Parameter nötig. Den Aufruf einmal nach allen Material- und Kopplungsdefinitionen ausführen. Die Kopplungskarten werden danach nicht aktualisiert. Nicht alle nachträglichen Änderungen werden automatisch erkannt.

## 4. Streufeld im Skript

```go
SaveAs(ext_StrayPlane(-50e-9),"B_below_50nm")
SaveAs(ext_StrayPlane(50e-9),"B_above_50nm")
Print(ext_StrayPoint(0,0,-62e-9))
```

Die Ebene liegt bei z = sign(gap) · (Nz dz / 2 + |gap|). Der Abstand bezieht sich auf die Außenfläche des **Rechennetzes**. Vakuum innerhalb des Netzes mitzählen. Die Beobachtungspunkte stimmen in x und y mit den Zellmitten überein. Das OVF speichert eine einzelne Schicht und übernimmt die Zellweiten des Quellnetzes. Die reale z-Position steht nicht im Standard-OVF-Header. Den Abstand im Dateinamen festhalten oder den CSV-Export mit absoluten, auf die Netzmitte bezogenen Koordinaten nutzen. Für unterschiedliche Höhen unterschiedliche Dateinamen verwenden.

ext_StrayPoint nimmt alle drei Koordinaten in Metern relativ zur Netzmitte entgegen. Der Punkt muss strikt außerhalb des umschließenden Netzquaders liegen. Zur Auswertung unter einem 24 nm dicken, netzfüllenden Mikromagneten mit 50 nm Abstand also z = −62 nm einsetzen.

Die Berechnung verwendet den aktuellen Zustand m_full einschließlich geometrischer Füllgrade. Sie liefert nur das von dieser Magnetisierung erzeugte B in Tesla, ohne B_ext, ohne Rückwirkung und unabhängig von EnableDemag und NoDemagSpins. Pro Zelle wird homogene Magnetisierung angenommen. Teilgefüllte Zellen werden als volumenreduzierte Quellen über den ganzen Quader behandelt. Die Auswertung ist punktförmig. B_demag mittelt dagegen über Zielzellen.

Der CPU-Kern summiert für einzelne Punkte den Quaderfeldtensor direkt. Für ganze Ebenen faltet er pro Quellschicht mittels zweidimensionaler FFT mit Nullauffüllung auf mindestens (2 Nx − 1) × (2 Ny − 1). Die sechs unabhängigen Tensorkomponenten stammen aus der analytischen Integration des Dipolfelds. Bei sehr großem Abstand über 256 maximalen Zellkanten in einer Koordinatenrichtung wird gegen Auslöschung eine 2 × 2 × 2 Gaußquadratur verwendet. Die FFT rechnet mit doppelter Genauigkeit, die Ebene wird als Float32 ausgegeben. Speicher für die FFT etwa 112 Byte pro aufgefülltem Pixel zuzüglich 48 Byte pro ursprünglichem xy-Pixel und Speicher für die Quelldaten. Für wenige Messpunkte empfiehlt sich ext_StrayPoint.

## 5. Prüfungen

- `make test` prüft 70.000 IDs, 3D-Körner, anisotrope Zellmaße gegen eine vollständige Suche, direkte Summation gegen FFT über und unter der Probe, unabhängige Gauß-Legendre-Volumenintegration, Fernfeld, Zerlegung eines Quaders und OVF2-Eingabe.
- `bash build-linux.sh` enthält einen Go/cgo-Test ohne GPU vor dem CUDA-Build.
- `bash check-linux.sh` startet zusätzlich drei MX3-Integrationstests und prüft die gespeicherte Ebene. Der homogene Testquader von 64 × 32 × 2 nm³ mit Mz = 800 kA/m muss 10 nm senkrecht über der Mitte seiner Oberseite Bz ≈ 30,873009 mT liefern. Ein weiterer Test prüft kubische Anisotropie sowie das Aufheben der Austauschenergie und des Austauschfelds für s = 0, wenn jede Zelle ein eigenes Korn bildet. Der Regionstest nutzt NREGION−1 und prüft das Auslesen, die Regionsselektion, Msat, Paarwechselwirkungen und das Verschieben der Karte.

## 6. GPU-Tests

Für eine lokale Prüfung genügt eine vertrauenswürdige Kopie des Codes auf einem Linux-Rechner mit NVIDIA-GPU und den oben genannten Werkzeugen. Im Hauptverzeichnis ausführen.

```bash
bash grainxl/build-linux.sh
bash grainxl/check-linux.sh
```

Der zweite Befehl prüft die CUDA-Initialisierung, führt `check_regions.mx3`, `check_grains.mx3` und `check_exchange.mx3` aus und vergleicht die exportierte Streufeldebene an vier Punkten mit der direkten CPU-Summation. Das Beispiel mit 4096 Körnern ist kein Teil dieses kurzen GPU-Tests.

Für Actions ist [MuMax3 XL NVIDIA](../.github/workflows/grainxl-nvidia.yml) ein eigener manueller Workflow. Er läuft ausschließlich für den Kontoinhaber auf `master`. Er erwartet einen separaten Linux-x64-Runner mit den Labels `self-hosted`, `linux`, `x64`, `grainxl-nvidia` und der vollständigen lokalen Bauumgebung. Erst mit verfügbarem Runner über **Actions → MuMax3 XL NVIDIA → Run workflow** das Profil auswählen und starten. Ein wartender Job stellt keine GPU bereit.

**Sicherheit** – GitHub [warnt vor eigenen Runnern an öffentlichen Repositories](https://docs.github.com/en/actions/reference/security/secure-use#hardening-for-self-hosted-runners). Den persönlichen Desktop nicht als Runner am öffentlichen Fork registrieren. Die Einschränkungen dieses Workflows schützen nicht vor anderen Workflows. Für eigene Hardware lokal testen oder eine separate private Kopie unter einem persönlichen Konto mit einem isolierten, kurzlebigen Runner ohne Zugang zu persönlichen Daten, internen Netzen oder dauerhaften Schlüsseln nutzen.
