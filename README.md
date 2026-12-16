# Veil (pracovní název) – filtry na webkameru, které drží

Desktopová appka pro Windows. Vezme webkameru, přidá filtry, které se otáčejí s hlavou a drží i z profilu, a pošle obraz dál jako kameru do Discordu, Teams, OBS, Zoomu atd.

## Jak tracking drží (i z profilu)
1. **Obličej**: MediaPipe Face Landmarker s 478 body. Je nejpřesnější, funguje zhruba do 60–70° otočení.
2. **Profil**: model těla (nos, oči, **uši**, pusa). Převezme sledování, když obličej zmizí.
3. **Pohyb**: optický tok na posledním místě hlavy, který překlene výpadky.
4. **Držení**: filtr zůstane a dopočítá pohyb. Teprve po nastaveném čase plynule zmizí, nikdy neskočí pryč.

Všechno se spojuje do jedné 3D polohy hlavy s vyhlazením (One Euro). Filtry se kreslí ve 3D kolem hlavy, takže se při otočení obtočí na bok.

## Build (bez instalace Pythonu)
Na GitHubu: **Actions → Build Veil (Windows) → poslední běh → Artifacts → Veil-windows**. Stáhni, rozbal a spusť `Veil.exe`.

## Virtuální kamera
Potřebuje nainstalované **OBS Studio** (nemusí běžet). V Discordu nebo Teams pak vyber kameru **OBS Virtual Camera**.

## Formát filtru (`.veil` = zip)
```
muj-filtr/
  filter.json
  overlay.png      (jen u typu image)
```
```json
{ "id": "muj-filtr", "name": "Můj filtr", "type": "image", "author": "Daniel",
  "tags": ["fun"], "image": "overlay.png",
  "params": { "size": 1.0, "anchor": "eyes", "offset_y": 0, "wrap": true } }
```
Typy: `glitch_censor`, `pixelate`, `blur`, `noise`, `visor`, `image`.

## Spuštění ze zdrojáku
`run.bat` (potřebuje Python 3.11).
