# GrainXL im Vergleich mit OOMMF

Am 21.12.2026 bestanden alle 144 numerischen Prüfungen in zwölf Läufen.
Die vier Kombinationen aus Kornmodell und Feld wurden jeweils mit drei
Genauigkeiten des MuMax-Entmagnetisierungskerns gerechnet. Der Vergleich
bestätigt die Kornanisotropie, die Austauschskalierung und die minimierten
Zustände für diese Beispiele.

## Versuchsaufbau

Beide Programme rechnen auf 24 × 16 × 2 Zellen von 3 × 3 × 2,5 nm³
mit offenen Rändern. Die Probe ist vollständig magnetisch mit
Ms = 1,44 MA/m und A = 30 pJ/m. Über Korngrenzen beträgt A nur 65 %
davon, also 19,5 pJ/m. Für jedes äußere Feld in x-Richtung startet
die Minimierung separat mit derselben räumlich variierenden Magnetisierung.

| Modell | Körner | Anisotropie pro Korn | Bindungen über Korngrenzen |
|---|---:|---|---:|
| Säulenförmig, uniaxial | 16 | Ku₁ = 650 kJ/m³ ± 10 % | 294 |
| Dreidimensional, kubisch | 300 | Kc₁ = 48 kJ/m³ ± 10 % | 1.321, davon 168 in z |

Die fünf K-Werte sind gleichmäßig um den jeweiligen Nennwert gestaffelt.
Der Seed für die Voronoi-Zentren ist 73, für die Zufallsachsen 10073.
OOMMF erhält aus GrainXL nur die Korn-IDs und die Startmagnetisierung.
Ein Oxs_ScriptAtlas ordnet jeder Zelle ihr Korn zu. Das Testskript erstellt
die Achsen und Konstanten aus den Eingabeparametern erneut und bildet die
zweite kubische Achse über ein doppeltes Kreuzprodukt. Oxs_Exchange6Ngbr
erhält getrennte Kopplungen innerhalb und zwischen den Körnern.

Für den Feldvergleich gilt B = μ₀H. Beim positiven Ku₁ verwendet OOMMF
K[1 − (u·m)²] und MuMax −K(u·m)². Daher wird die Summe von K mal
Zellvolumen zur uniaxialen MuMax-Energie und zur Gesamtenergie addiert.
Das Testskript erfasst den Anisotropiebeitrag vor der Austauschskalierung.
Die Differenz der benutzerdefinierten Beiträge nach und vor der Skalierung
ergibt die Korrektur zum regulären MuMax-Austausch.

## Ergebnisse

Die Feldfehler sind die größten euklidischen Vektordifferenzen aller
768 Zellen im Startzustand. Die Energiefehler sind absolute Differenzen
der integrierten Energien geteilt durch das Probenvolumen.

| Größe | Uniaxial | Kubisch | Grenze |
|---|---:|---:|---:|
| Anisotropiefeld (µT) | 0,316 | 0,0334 | 2 |
| Austauschfeld mit Kornkorrektur (µT) | 1,157 | 0,934 | 10 |
| Anisotropieenergie (J/m³) | 0,0281 | 0,00145 | 1 |
| Austauschenergie (J/m³) | 0,0232 | 0,0174 | 2 |

Zur Kontrolle wurde auch das unskalierte MuMax-Austauschfeld mit der
skalierten OOMMF-Referenz verglichen. Dann steigt der maximale Fehler auf
0,471 T bzw. 1,207 T. Die gewählten Startzustände machen eine fehlende
Kornkorrektur damit deutlich sichtbar.

| DemagAccuracy | Max. ΔB_demag am Start (mT) | Max. ΔE/V am Start (J/m³) | Max. ΔE/V am Ende (J/m³) | Größter RMS-Fehler von m am Ende | Größter Zellfehler von m am Ende |
|---:|---:|---:|---:|---:|---:|
| 6 (MuMax-Standard) | 0,844 | 153,38 | 107,88 | 1,22 × 10⁻⁴ | 2,77 × 10⁻⁴ |
| 12 | 0,464 | 91,42 | 66,52 | 5,63 × 10⁻⁵ | 1,30 × 10⁻⁴ |
| 18 | 0,305 | 46,65 | 33,65 | 3,45 × 10⁻⁵ | 7,86 × 10⁻⁵ |
| Grenze | 2 | 1.000 | 1.000 | 5 × 10⁻⁴ | 2 × 10⁻³ |

Die Maxima je Zeile umfassen beide Modelle bei 100 mT und 1,5 T.
Der größte lokale Unterschied der normierten Magnetisierung entspricht
rund 0,016° und trat bei 100 mT im uniaxialen Fall auf. Die Abweichungen
des Entmagnetisierungsfelds und der Gesamtenergie gehen mit höherer
Integrationsgenauigkeit zurück. Die Fehler der Kornbeiträge bleiben gleich.

Die Grenzen sind Kriterien für diesen Regressionstest. Die Startvektoren
dürfen nach Float32-Ausgabe und Normierung um 2 × 10⁻⁷ abweichen.
Bei der Anisotropie und den Nachbardifferenzen erlauben die Grenzen
Rundungsfehler der Float32-Feldrechnung und Energiesummen. Das
Entmagnetisierungsfeld wird mit unterschiedlichen Integrationsverfahren
berechnet. Hier entsprechen 2 mT rund 0,11 % von μ₀Ms, und 1.000 J/m³
rund 0,08 % von μ₀Ms²/2. Für die Endzustände begrenzt der Test sowohl
den räumlichen RMS-Fehler als auch lokale Abweichungen auf höchstens
rund 0,115° pro Zelle.

MuMax minimiert bis zu einer maximalen Änderung von 10⁻⁶ über zehn
Schritte. Zusätzlich prüft das Skript max |m × B_eff| direkt aus den
Endfeldern gegen 50 µT. Gemessen wurden höchstens 9,75 µT. OOMMF
erreichte mit Oxs_CGEvolve maximal 0,098 A/m bei einem Grenzwert
von 0,1 A/m für max |m × H × m|.

## Aussagegrenzen

OOMMF verwendet die vorgegebene Kornkarte. Eine separate vollständige
Abstandssuche bestätigte für beide Karten die Zuordnung aller 768 Zellen
zu einem nächsten Zentrum. Bei 52 bzw. 151 Zellen lagen mehrere Zentren
gleich nah. Die Suche rekonstruiert die Zentren aus der Ziehungsreihenfolge
des GrainXL-CPU-Kerns und prüft daher die Abstandszuordnung unabhängig,
die Zufallsziehung selbst bleibt gemeinsam.

Die zwei kleinen Testproben prüfen weder die Materialparameter einer
realen Probe noch Hysteresekurven, die Eindeutigkeit des Minimums,
externe Streufelder oder die Konvergenz bei Verfeinerung des Zellgitters.

## Wiederholung

Verwendet wurden MuMax³ XL 3.12 auf einer RTX 4070 mit CUDA 13.4,
OOMMF Boxsi 2.1a2 mit zwei CPU-Threads, Tcl 8.6.16 und NumPy 2.5.4.
Der lokale Build enthielt Änderungen gegenüber dem Git-Stand.
Die SHA-256-Prüfsumme von `grainxl/mumax3-xl` war
`bd28318fe033982a40c7e89a8675296318aee26b637f901fec5a29d979c2ac47`.

Mit gebautem MuMax³ XL und funktionierendem OOMMF im Repository ausführen.

```bash
make -C grainxl test
python3 grainxl/tests/check_oommf.py /pfad/zu/oommf.tcl --accuracy 6 12 18 --check-centers
```

Ohne Optionen läuft der Kurztest mit DemagAccuracy 12 und vier
Vergleichsfällen. Das Skript meldet das temporäre Verzeichnis mit
MX3- und MIF-Dateien, Feldern und Protokollen. Bei einer Grenzwertverletzung
endet es mit einem Fehlercode. Die acht ergänzenden CPU-Tests aus
`make -C grainxl test` bestanden ebenfalls.
