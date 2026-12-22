# PrintMyBricks

Turns parts and models from the [LDraw](https://www.ldraw.org) library into files you can 3D print, open in Blender or
edit in CAD, for printing your own LEGO®-compatible parts.

> PrintMyBricks is an independent, unofficial project. LEGO® is a trademark of the LEGO Group, which does not sponsor,
> authorize or endorse this project. It is meant for personal use, not for selling copies of parts.

![Single parts tab: a helmet as LDraw has it next to the smooth version for printing](docs/single-parts.png)

The focus is **fast, smooth, printable parts**:

* **Smooth STL is the default.** A part is rounded where LDraw means it to be round (helmets, heads, hair, round
  bricks, curved slopes) and kept sharp where LDraw marks hard edges, so flat faces, studs and rims keep their shape.
  The mesh is closed so it goes straight into the slicer. A part takes seconds.
* **Whole models print per colour.** Drop an `.ldr`, `.mpd` or Mecabricks `.zmbx` model and get one 3MF per colour,
  laid out on your printer's build plate, plus a parts list.
* **Prints in colour (optional).** For multicolour printers, printed parts (minifig faces and torsos, printed tiles
  and dishes) can keep their print as painted colours in a 3MF that Orca Slicer, Bambu Studio, Snapmaker Orca and
  PrusaSlicer read. STL has no colour, so this is 3MF only.
* **Prints as SVG.** The print of a tile, torso, slope or dish as a flat drawing in mm, with a layer per colour.
* **STEP is opt-in.** For a single part or a small assembly (a minifig) you can also make a STEP solid with true
  cylinders and merged flat faces, or an experimental *smooth STEP* made of real curved (NURBS) surfaces. These are
  slower (seconds to minutes per part), so they are only made when you ask.
* **Blender.** A quad OBJ, a smooth OBJ and a USD file with the hard edges already creased and a Subdivision modifier on.

Everything runs locally in a container with a simple web page: four tabs (Single parts, Models, Fit and Report
problems) in a dark theme, with a light one a click away (the sun button at the top right; your browser remembers it).
Nothing of yours is sent anywhere. The app only downloads: a library update or an OMR set from ldraw.org when you ask,
and a part that's missing from your library from a public LDraw mirror.

## Run it with Podman

You only need [Podman](https://podman.io/docs/installation) (Podman Desktop works too). There's no Python setup.

```bash
cd printmybricks                    # the folder with the Containerfile
podman build -t printmybricks .       # one time, takes a few minutes
podman run --rm -p 8080:8080 -v printmybricks-data:/data printmybricks
```

Open **http://localhost:8080** and stop it with Ctrl+C. Docker works with the same commands: replace `podman` with
`docker`.

* **The parts library.** The build downloads the official LDraw library (and the unofficial one, used for models)
  into the image. The **Update library** button on the page fetches the newest one.
* **The `/data` volume** keeps library updates, fit profiles, saved printers and the cache of converted model parts
  between runs. Without `-v printmybricks-data:/data` everything still works, but all of that lasts only until the
  container stops.
* **Your own library** (for example LeoCAD's unzipped `library.bin`, or an LDraw `complete.zip`): add
  `-v /path/to/ldraw:/ldraw:ro,Z`.
* **After pulling new code**, rebuild with `podman build -t printmybricks .`. `--no-cache` also bakes in the newest library.

If you prefer a named container that you start and stop:

```bash
podman run -d --name printmybricks -p 8080:8080 -v printmybricks-data:/data printmybricks
podman stop printmybricks
podman start printmybricks
```

After a rebuild, remove it with `podman rm -f printmybricks` and create it again.

## The tabs

### Single parts

Type a part number or name (`3001`, `brick 2 x 4`) and pick it, or drop your own `.dat` file. The screenshot at the
top of this page shows this tab.

Then say what you need it for. The page only shows the choices and downloads that go with it. An orange button with an
arrow is a file that's ready to download, a blue one still has to be made (STEP), and a faded one isn't available yet.

* **3D printing.** Choose the shape. *Smooth* (the default) rounds the part, and printed parts (a helmet with stripes,
  a head with a face) come out as smooth as the plain part. *Original shape* keeps LDraw's own facets, with finer circles
  and closed gaps so it can be printed; a few detailed parts can still have a small gap. The button follows that choice:
  **Download smooth STL** or **Download original STL**. Pick a fit profile and a print scale here too (see [Fit](#fit)); every download of the part uses them.
* **Parts with a print** get two more downloads there:
  * **Download colour 3MF** is the part with its print in colour, for multicolour printers: smooth or original shape,
    as chosen for the STL. Filament 1 is the part itself, then the print colours (the page lists them). Smoothing moves
    the surface at most a few tenths of a mm, and the print is laid onto the smooth surface itself, so it stays where
    it was.
  * **Download decal (SVG)** is the print as a flat drawing, true to size in mm and with a layer per colour, for
    Inkscape, a cutting plotter or your own decals. A part printed on two sides gives two files. The part's own colour
    is left see-through. Prints that go far round a curve (many minifig heads, helmets) can't be drawn yet; the page
    says so.
* **CAD.** **Make STEP file** makes the solid, which can take a few minutes; the same button then downloads it.
  *Standard* has true cylinders and flat faces and is best for bricks and Technic. *Curved* (experimental) turns the
  smooth part into real curved surfaces: flat faces stay planes, round walls become true cylinders, and each smooth area
  becomes one NURBS surface. It's meant for sculpted parts such as heads and helmets.
* **Blender.** **Download USD** is the easiest way in and needs no add-on: *File > Import > Universal Scene Description*
  brings in the part with creases and a Subdivision modifier. **Download smooth OBJ** is the finished smooth mesh.
  **Download original OBJ** is LDraw's own mesh as quads; with the Blender add-on (link on the page, or
  `printmybricks/static/printmybricks_import.py`) the creases come along.

![A torso with a striped print: the LDraw original next to the smooth part in colour, with the colour 3MF and decal downloads](docs/print-colours.png)

Also on this page:

* **Previews.** The LDraw original, the smooth part and, once made, the STEP side by side. In the STEP view grey faces
  are flat and blue faces are true curves.
* **Convert again** appears when you change the fit, the scale or an advanced setting after converting: the files still
  have the old settings until you press it.
* **Advanced.** *Make both halves of symmetric parts exactly alike* (on by default) builds a mirror-symmetric part from
  one half. LDraw often builds the two sides slightly differently. Parts that aren't symmetric are left as they are.
  *Show prints in colour in the previews* paints the print while converting, which is slower.
* **Every download is a zip** with the file and `<part>.credits.txt`, the authors and licence of the LDraw files it was
  made from (see [Licences and trademarks](#licences-and-trademarks)), so a bare STL, STEP, OBJ or USD never leaves the
  app without its credits.

### Models

Drop an LDraw model (`.ldr` or `.mpd` from LeoCAD, Studio, LDCad, …) or a Mecabricks model (`.zmbx`), or find an
official LEGO set with the search field at the top: it searches the
[LDraw Official Model Repository](https://library.ldraw.org/omr) (OMR) by set number or name. Nothing is bundled: the
set list (kept for a week) and the model you pick are downloaded from ldraw.org when you ask for them. Sets with more
than one model (alternate builds) let you pick one. Not every set has an OMR model yet.

![Models tab: a set found in the LDraw Official Model Repository, its parts list with colours and a quick 3D preview](docs/models.png)

1. **Parts list** with counts and colours. Submodels are followed, "~Moved to" parts are listed as their new number,
   and files that only place other parts (a minifig torso with arms and hands) are split into those parts.
   The whole model shows up in the 3D view straight away, as a quick preview with LDraw's own shapes.
2. **Each different part is converted once**, however often and in however many colours the model uses it, several
   at a time.
3. **Shape.** *Auto* (the default) smooths only parts meant to be round (boilers, wheels, round bricks, curved
   slopes, helmets) and keeps bricks and plates fast; for vehicles and trains this looks like *Smooth* at a fraction of
   the time and file size. *Fast mesh* is LDraw's own shape with fine circles, closed for printing, well under a
   second per part. *Smooth* rounds every part. *STEP solid* uses the CAD conversion and is slow.
4. **Printer.** Pick a printer (Bambu Lab, Prusa, Creality, Elegoo, Anycubic, Snapmaker, Qidi, Sovol, Flashforge,
   Voron) or type the plate size. *Save as my printer* keeps the size and your fit profile under your own name in
   the app (the `/data` volume), so you set them up once and every browser has them. Then press **Convert**. You get one 3MF per colour with the parts studs up and centred, split over several plates when needed.
   *One file per colour, arrange in slicer* puts all parts of a colour in one file instead: open it in Orca Slicer,
   Bambu Studio or Snapmaker Orca and use *Arrange all objects*, which adds as many plates as needed. There's also an
   all-colours 3MF of the model as built, the parts list (CSV and Excel) and the credits. **Download all** gives a zip;
   a single 3MF also downloads as a zip, with the credits file next to it.
5. **Fit and scale.** Pick a fit profile and a print scale (see [Fit](#fit)). Tune fit in your slicer first (X-Y
   hole and contour compensation, elephant foot).
6. **Prints in colour (multicolour printers).** Off by default. Tick it and printed parts keep their print, painted
   in its colours, in the plate files and the all-colours 3MF. The file list shows which filament is which colour
   (filament 1 is the plate's own colour). Orca Slicer and Snapmaker Orca say the file loads as *geometry only*
   (it's a PrusaSlicer-style 3MF) and add the filaments the paint needs; give them the colours from the list.

In the 3D view, hover over a part to see its number; click to copy it.

**Mecabricks (`.zmbx`).** Parts are matched to the LDraw library by number (with Mecabricks' suffixes removed,
LDraw's lettered variants and Rebrickable's list of renumbered moulds), and placed by comparing Mecabricks' mesh with
the LDraw part in every right-angle orientation, which also catches wrong matches. Colours come from LDraw's colour
table. Parts that aren't in LDraw keep Mecabricks' own mesh, so the model is complete. Under the model the page lists
what was not found or needs a look, and **Download parts list (Excel)** has the same. **Download as LDraw (.mpd)**
gives the converted model for LeoCAD, Studio or Blender.

### Fit

Printed studs and pins come out a little too fat and holes a little too small, and every printer and filament is
different. The **Fit** tab keeps fit profiles, one value per kind of connection: studs, tubes (under
bricks), bars, bar holes (hollow studs), Technic pins, pin holes, axles and axle holes. Each value is a change of
diameter in mm (positive: thinner studs, pins and axles, wider holes). The profile you pick there is used on every tab.
The app keeps the profiles in the `/data` volume, so every browser that opens it sees the same ones; which profile is
picked and the print scale stay with each browser. Without the volume they last until the container stops.

![Fit tab: the gauge strips on the build plate and the best cell picked per strip](docs/fit.png)

To find the values, print the **fit gauges**: one strip per kind of connection, made of a few cells in one piece
(plates and Technic bricks side by side, axles standing on a comb, beams on a rail). Only that connection changes from
cell to cell; cell 1 is at the arrow and is the tightest. Each arrow carries a raised letter (A, B, C, ...), and the Fit
tab shows a top view of the plate that says which strip and which partner piece is which. Try every cell with real LEGO® parts, choose the best cell
per strip, **Use my picks** and save the profile. **Finer round** makes new strips around your picks with half the
step. No LEGO at hand, or printed parts that must fit each other? Choose *Other printed parts* and partner pieces
(made with the profile as it is) are printed next to each strip. Only the pin, bar and axle strips are then on by
default: for printed parts the sum of a pin and its hole is what counts, and testing both sides at once makes them chase
each other. The gauges can be made at any print scale and with the
same shapes as a model export (fast mesh, auto, smooth), to check the fit of scaled or smoothed prints. A **fit code**
copies a profile as text, to keep or share it; paste one and press **Add** to bring it in. **Download .json** saves the active profile with its name (also for the
command line), **Back up all profiles** saves every profile in one file, and **Import .json** reads either kind back
in. Importing never overwrites a profile: one with the same name and other values is added as "Name (2)".

**Print scale** makes prints bigger or smaller (for example 120% for a larger model). The clearances stay the same in
real millimetres, so a profile keeps working at any scale.

Only the LEGO connections themselves change: the 3.2, 4.8 and 6.4 mm cylinders made of LDraw's circle primitives and
LDraw's axle primitives. Walls, clips, ball joints, hinges and other round shapes stay as they are.

### Report problems

![Report problems tab: two numbered marks on a minifig head, each with a note](docs/report-problems.png)

This tab is for making the tool better yourself (see the next section). Add the parts that convert wrong, then point at
the problems on the 3D model: click to put a mark, hold Shift and drag to paint an area, and write what's wrong next to
each mark. Switch between Smooth STL, STEP and the LDraw original to mark the one that's wrong. **Make report** turns it
into a Markdown report to paste into an AI assistant: your notes, each mark as a 3D point in mm (same frame as the
STL/STEP files), what the converter reported, your last model export, the library version, recent log lines and a
short guide to the code. Parts and marks stay in your browser until you remove them.

## Make your own version

This project is shared as it is, for people who want to fork it and adapt it. **I don't read GitHub issues or pull
requests**, so please don't open them. Instead:

1. **Fork** this repository on GitHub (or download it) and build it with Podman as above.
2. **Find what's wrong.** Convert your parts and models. On the **Report problems** tab, mark each problem on the 3D
   model and write a short note.
3. **Make the report** and paste it into an AI coding assistant (Claude Code, Codex, Copilot, …) that works in your
   fork. The report has the exact 3D positions, the converter's own notes and a guide to the code, so the AI knows
   where to look.
4. **Let it fix the code**, rebuild (`podman build -t printmybricks .`), and check the same parts again. Fixes should be
   general (they should help all similar parts, not just the one you marked), so convert a few other parts too.
5. Keep your changes in your fork and share them however you like. Under the AGPL your changes stay
   open: if you share your version or run it for others, publish its source too. Keep the LICENSE file and the
   trademark note (see [Licences and trademarks](#licences-and-trademarks)).

Where things live:

| File | What it does |
|---|---|
| `printmybricks/web.py`, `static/*.html` | Web server and the tabs (`fit.js`: fit profiles, kept by the server) |
| `parser.py`, `library.py` | Reading LDraw files and finding parts |
| `smooth.py`, `closing.py`, `declutter.py` | Smooth STL: subdivision, closing gaps, ignoring prints |
| `builder.py`, `solidify.py` | STEP solid (OpenCASCADE) |
| `curved.py` | Smooth STEP with NURBS surfaces |
| `meshexport.py` | OBJ, USD and STL writers |
| `assembly.py`, `xlsx.py` | Models tab: 3MF per colour, Excel list |
| `printcolours.py` | Prints in colour: the mesh cut along the print, a colour per triangle, for multicolour 3MF |
| `printsvg.py` | The print as a flat SVG drawing |
| `clearance.py`, `fittest.py` | Fit per kind of connection, print scale, the fit gauge strips |
| `mecabricks.py` | Mecabricks import |
| `omr.py` | Models tab: search and download sets from the LDraw Official Model Repository |
| `libupdate.py`, `credits.py` | Library updates, licence credits |

## Command line (optional)

The same image converts files in bulk:

```bash
podman run --rm -v "$PWD":/out:Z printmybricks python -m printmybricks.cli 3001.dat 973.dat -o /out --smooth --stl
```

The single-part command line always writes the STEP file (unlike the web page). Add `--smooth` for the smooth
STL/OBJ (`--smooth 4` for one more subdivision level), `--stl` (STL from the STEP), `--obj` (quad OBJ), `--usd`,
`--curved` (smooth STEP), `--svg` (the print as a drawing), `--no-mirror`, `--scale 1.2`, `--fit profile.json` (downloaded from the Fit tab) or
`--fit stud=0.1 --fit pinhole=0.15`, and `--stud-clearance` / `--hole-clearance` (everything at once). Each part prints
one JSON line with the result.

Whole models: `python -m printmybricks.assembly model.mpd --plate 256x256x256 -o out` (add `--shape
mesh|auto|solid|smooth`, `--one-file`, `--print-colours`, `--gap 3`, `--fit` and `--scale` as above, or `--list` for only the parts list).
Fit gauges: `python -m printmybricks.fittest -o out --fit profile.json` (`--rows`, `--cells 5`, `--step 0.06`, `--partners`, `--scale`, `--shape`).
Mecabricks: `python -m printmybricks.mecabricks model.zmbx` writes an `.mpd` and the report.

Without a container, Python 3.10+ works too: `pip install -e .`, then `printmybricks 3001.dat -l /path/to/ldraw -o out`.

## How it works

**Smooth STL.** LDraw already says which edges are hard: type 2 lines are drawn on hard edges, type 5 (conditional)
lines on curved surfaces. The smooth output is Loop subdivision of LDraw's triangles with every hard edge creased; flat
faces stay exactly flat. Before smoothing, the gaps in LDraw's mesh are closed: faces under studs and tubes are cut
along the circles, T-junctions are split and small holes are capped. Bricks and Technic parts move less than 0.1 mm;
sculpted parts round off by up to about 0.25 mm. Gaps that closing can't mend (decorated parts whose pieces don't
quite meet) get a small fan over each hole, so the smooth mesh is watertight too.

**STEP solid.** LDraw's circle primitives (studs, cylinders, discs, rings, cones) become true cylinders, cones and
arcs, coplanar triangles merge into one face, and the pieces are closed and united into one solid with OpenCASCADE.
LDraw's BFC winding decides what is inside. Parts with gaps are rebuilt from the closed mesh. Output is in millimetres
(1 LDU = 0.4 mm), Z up, with the LDraw part origin.

**Prints in colour.** LDraw draws a print as extra polygons in fixed colours on the part's surface. Each triangle of
the print mesh gets the colour of the nearest LDraw polygon that faces the same way. A smooth mesh is first cut along
the print's outlines: where colours meet, its triangles are split (to about 0.1 mm) and then cut at the border, so a
straight print edge stays straight. The surface doesn't move and stays closed; the file gets bigger (3961ps0: 133k to
650k triangles). LDraw's own shape already has its triangles along the outlines and is used as it is. The 3MF carries
the colours as `paint_color` (Orca, Bambu), `slic3rpe:mmu_segmentation` (PrusaSlicer) and 3MF colour groups.

**Prints as SVG.** The same polygons, looked at square onto each printed side and joined into one shape per colour.
Flat prints keep their exact size; on a slightly curved surface (dishes, the edges of a torso) the drawing is what you
see from there, so it gets a little narrower where the surface turns away. LDraw's curves are short straight lines,
and so are the ones in the drawing.

**Known limits.** Tori, spheres and hand-modelled curves stay faceted in the normal STEP. The minifig hand (3820) and
a few hats don't give a valid STEP solid. In a smooth colour 3MF, the edge of a print can have a tiny notch here and
there, mostly where it meets an edge of the part. Printed parts are converted as plain geometry (unless *prints in colour* is on), and a model's parts print in
their own orientation (studs up), which you may want to turn in the slicer.

## Licences and trademarks

**This project's code** is Copyright (C) 2026 PrintMyBricks contributors and licensed under the
[GNU Affero General Public License v3.0](LICENSE) or later (AGPL-3.0-or-later). You may use, change, share and even
sell it, but whoever passes on a changed version, or runs one as a service that others use over a network, must
publish the source of their changes under the same licence. The licence covers the code, not the files you make with
it: converted parts follow the LDraw licence below.

The repository holds only code: the data and libraries below are downloaded when the image is built or when you click
**Update library**, and keep their own licences. All of them can be used together with AGPL code.

| What | Licence | Where it's used |
|---|---|---|
| [LDraw parts library](https://www.ldraw.org) (official and unofficial) | CC BY 4.0 (a few files CC BY 2.0) | the part shapes everything is made from |
| [OCP](https://github.com/CadQuery/OCP) / [Open CASCADE Technology](https://dev.opencascade.org) | LGPL 2.1 (with OCCT's exception) | STEP solids; installed from PyPI, not changed |
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [NetworkX](https://networkx.org), [Shapely](https://shapely.readthedocs.io) (with [GEOS](https://libgeos.org), LGPL) | BSD | geometry |
| [three.js](https://threejs.org) | MIT | 3D previews in the browser |
| [Rebrickable](https://rebrickable.com) element list | Rebrickable's terms | matching renumbered Mecabricks parts |
| [LDraw Official Model Repository](https://library.ldraw.org/omr) models | CC BY 4.0 (older ones CC BY 2.0) | sets found with the Models search, downloaded when picked |
| Mecabricks meshes | belong to Mecabricks and the model's author | only taken from the `.zmbx` you open yourself |

**LDraw credits.** A mesh or CAD model converted from the LDraw library counts as an adaptation under CC BY. Every
conversion therefore comes with a credits file, `<part>.credits.txt`, which is in every download zip (single parts and
models)
listing the authors and licence of every library file used and what the converter changed. Keep it with the file when
you share or publish a part. A short credit line is also written into every exported file where the format has room for
it: the STEP header, the 3MF metadata (Designer, Copyright, LicenseTerms), a comment in OBJ and USD files and the
80-byte STL header.

**Model credits.** When the model file names its author or licence (`0 Author:` and `0 !LICENSE` lines, as every OMR
model does), the credits file and the 3MF metadata (Description) also credit the model: its author, licence and, for an
OMR set, the set and the ldraw.org address it came from.

**Mecabricks.** Parts that aren't in LDraw keep the mesh from your `.zmbx` file and end up in the `.mpd` and 3MF files
you export. Use those for yourself and don't publish them.

**Trademarks.** LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.
LDraw™ is a trademark of the Estate of James Jessiman. In line with the LEGO Group's
[Fair Play policy](https://www.lego.com/legal/legal-notice/fair-play), keep "LEGO" out of the name and logo of your
fork, call printed parts "LEGO®-compatible" rather than LEGO parts, and don't sell copies of LEGO parts.

This is a practical summary, not legal advice.

`tools/inspect_step.py file.step [preview.png]` prints a STEP file's face types and can render a preview.
