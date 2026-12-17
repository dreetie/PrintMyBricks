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
* **STEP is opt-in.** For a single part or a small assembly (a minifig) you can also make a STEP solid with true
  cylinders and merged flat faces, or an experimental *smooth STEP* made of real curved (NURBS) surfaces. These are
  slower (seconds to minutes per part), so they are only made when you ask.
* **Blender.** A quad OBJ, a smooth OBJ and a USD file with the hard edges already creased and a Subdivision modifier on.

Everything runs locally in a container with a simple web page. Nothing is sent anywhere.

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
* **The `/data` volume** keeps library updates and the cache of converted model parts between runs. Without
  `-v printmybricks-data:/data` everything still works, but updates and the cache last only until the container stops.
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

## The three tabs

### Single parts

Type a part number or name (`3001`, `brick 2 x 4`) and pick it, or drop your own `.dat` file. The screenshot at the
top of this page shows this tab.

* **Previews.** The LDraw original, the smooth part and, once made, the STEP side by side. Previews open on Smooth.
  In the STEP view grey faces are flat and blue faces are true curves.
* **Save smooth STL** for 3D printing. Printed parts (a helmet with stripes, a head with a face) come out as smooth
  as the plain part: the print is ignored. **Save smooth OBJ** is the same shape as quads.
* **Mirror symmetric parts** (on by default) builds a mirror-symmetric part from one half, so both sides are exactly
  alike. LDraw often builds the two sides slightly differently. Parts that aren't symmetric are left as they are.
* **Blender.** **Save USD (Blender)** is the easiest way in and needs no add-on: *File > Import > Universal Scene
  Description* brings in the part with creases and a Subdivision modifier. **Save OBJ (quads)** is LDraw's own mesh as
  quads; with the Blender add-on (link on the page, or `printmybricks/static/printmybricks_import.py`) the creases come along.
* **STEP (opt-in).** Click **Make STEP file**, or tick *Also make the STEP file* to always get it. Then **Save STEP
  file** and **Save STL (from STEP)** appear. **Make smooth STEP (curved)** (experimental, up to a minute or two) turns
  the smooth part into real curved surfaces: flat faces stay planes, round walls become true cylinders, and each
  smooth area becomes one NURBS surface. It's meant for sculpted parts; for bricks and Technic parts the normal STEP is
  usually better.
* **Every download is a zip** with the file and `<part>.credits.txt`, the authors and licence of the LDraw files it was
  made from (see [Licences and trademarks](#licences-and-trademarks)), so a bare STL, STEP, OBJ or USD never leaves the
  app without its credits. **Save credits** gives the credits file on its own.

### Models

Drop an LDraw model (`.ldr` or `.mpd` from LeoCAD, Studio, LDCad, …) or a Mecabricks model (`.zmbx`).

![Models tab: parts list with colours and the model in 3D](docs/models.png)

1. **Parts list** with counts and colours. Submodels are followed, "~Moved to" parts are listed as their new number,
   and files that only place other parts (a minifig torso with arms and hands) are split into those parts.
2. **Each different part is converted once**, however often and in however many colours the model uses it, several
   at a time.
3. **Shape.** *Fast mesh* (recommended) is LDraw's own shape with fine circles, closed for printing, well under a
   second per part. *Auto* smooths only parts meant to be round (boilers, wheels, round bricks, curved slopes,
   helmets) and keeps bricks and plates fast; for vehicles and trains this looks like *Smooth* at a fraction of the time
   and file size. *Smooth* rounds every part. *STEP solid* uses the CAD conversion and is slow.
4. **Printer.** Pick a printer (Bambu, Prusa, Creality, Snapmaker U1, …) or type the plate size, then **Make 3MF
   files**. You get one 3MF per colour with the parts studs up and centred, split over several plates when needed.
   *One file per colour, arrange in slicer* puts all parts of a colour in one file instead: open it in Orca Slicer,
   Bambu Studio or Snapmaker Orca and use *Arrange all objects*, which adds as many plates as needed. There's also an
   all-colours 3MF of the model as built, the parts list (CSV and Excel) and the credits. **Download all** gives a zip;
   a single 3MF also downloads as a zip, with the credits file next to it.
5. **Fit.** Tune fit in your slicer first (X-Y hole and contour compensation, elephant foot). When studs and holes
   need a different fit, *Studs, pins, tubes thinner by* and *Pin holes, tube insides wider by* change the round LEGO
   connections themselves (3.2, 4.8 and 6.4 mm cylinders) and leave walls and other round shapes alone. Both default
   to 0; a good first try is 0.1 and 0.2.

In the 3D view, hover over a part to see its number; click to copy it.

**Mecabricks (`.zmbx`).** Parts are matched to the LDraw library by number (with Mecabricks' suffixes removed,
LDraw's lettered variants and Rebrickable's list of renumbered moulds), and placed by comparing Mecabricks' mesh with
the LDraw part in every right-angle orientation, which also catches wrong matches. Colours come from LDraw's colour
table. Parts that aren't in LDraw keep Mecabricks' own mesh, so the model is complete. Under the model the page lists
what was not found or needs a look, and **Download parts list (Excel)** has the same. **Download as LDraw (.mpd)**
gives the converted model for LeoCAD, Studio or Blender.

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
| `printmybricks/web.py`, `static/*.html` | Web server and the three tabs |
| `parser.py`, `library.py` | Reading LDraw files and finding parts |
| `smooth.py`, `closing.py`, `declutter.py` | Smooth STL: subdivision, closing gaps, ignoring prints |
| `builder.py`, `solidify.py` | STEP solid (OpenCASCADE) |
| `curved.py` | Smooth STEP with NURBS surfaces |
| `meshexport.py` | OBJ, USD and STL writers |
| `assembly.py`, `clearance.py`, `xlsx.py` | Models tab: 3MF per colour, stud/hole fit, Excel list |
| `mecabricks.py` | Mecabricks import |
| `libupdate.py`, `credits.py` | Library updates, licence credits |

## Command line (optional)

The same image converts files in bulk:

```bash
podman run --rm -v "$PWD":/out:Z printmybricks python -m printmybricks.cli 3001.dat 973.dat -o /out --smooth --stl
```

The single-part command line always writes the STEP file (unlike the web page). Add `--smooth` for the smooth
STL/OBJ (`--smooth 4` for one more subdivision level), `--stl` (STL from the STEP), `--obj` (quad OBJ), `--usd`,
`--curved` (smooth STEP), `--no-mirror`, `--stud-clearance` / `--hole-clearance`. Each part prints one JSON line with
the result.

Whole models: `python -m printmybricks.assembly model.mpd --plate 256x256x256 -o out` (add `--shape
mesh|auto|solid|smooth`, `--one-file`, `--gap 3`, `--stud-clearance 0.1 --hole-clearance 0.2`, or `--list` for only
the parts list). Mecabricks: `python -m printmybricks.mecabricks model.zmbx` writes an `.mpd` and the report.

Without a container, Python 3.10+ works too: `pip install -e .`, then `printmybricks 3001.dat -l /path/to/ldraw -o out`.

## How it works

**Smooth STL.** LDraw already says which edges are hard: type 2 lines are drawn on hard edges, type 5 (conditional)
lines on curved surfaces. The smooth output is Loop subdivision of LDraw's triangles with every hard edge creased; flat
faces stay exactly flat. Before smoothing, the gaps in LDraw's mesh are closed: faces under studs and tubes are cut
along the circles, T-junctions are split and small holes are capped. Bricks and Technic parts move less than 0.1 mm;
sculpted parts round off by up to about 0.25 mm. Most parts come out watertight; some big or decorated parts with
overlapping surfaces keep small gaps that slicers repair on import.

**STEP solid.** LDraw's circle primitives (studs, cylinders, discs, rings, cones) become true cylinders, cones and
arcs, coplanar triangles merge into one face, and the pieces are closed and united into one solid with OpenCASCADE.
LDraw's BFC winding decides what is inside. Parts with gaps are rebuilt from the closed mesh. Output is in millimetres
(1 LDU = 0.4 mm), Z up, with the LDraw part origin.

**Known limits.** Tori, spheres and hand-modelled curves stay faceted in the normal STEP. The minifig hand (3820) and
a few hats don't give a valid STEP solid. Printed parts are converted as plain geometry, and a model's parts print in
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
| [NumPy](https://numpy.org), [SciPy](https://scipy.org), [NetworkX](https://networkx.org) | BSD | geometry |
| [three.js](https://threejs.org) | MIT | 3D previews in the browser |
| [Rebrickable](https://rebrickable.com) element list | Rebrickable's terms | matching renumbered Mecabricks parts |
| Mecabricks meshes | belong to Mecabricks and the model's author | only taken from the `.zmbx` you open yourself |

**LDraw credits.** A mesh or CAD model converted from the LDraw library counts as an adaptation under CC BY. Every
conversion therefore comes with a credits file, `<part>.credits.txt`, which is in every download zip (single parts and
models; **Save credits** also gives it on its own)
listing the authors and licence of every library file used and what the converter changed. Keep it with the file when
you share or publish a part. A short credit line is also written into every exported file where the format has room for
it: the STEP header, the 3MF metadata (Designer, Copyright, LicenseTerms), a comment in OBJ and USD files and the
80-byte STL header.

**Mecabricks.** Parts that aren't in LDraw keep the mesh from your `.zmbx` file and end up in the `.mpd` and 3MF files
you export. Use those for yourself and don't publish them.

**Trademarks.** LEGO® is a trademark of the LEGO Group, which does not sponsor, authorize or endorse this project.
LDraw™ is a trademark of the Estate of James Jessiman. In line with the LEGO Group's
[Fair Play policy](https://www.lego.com/legal/legal-notice/fair-play), keep "LEGO" out of the name and logo of your
fork, call printed parts "LEGO®-compatible" rather than LEGO parts, and don't sell copies of LEGO parts.

This is a practical summary, not legal advice.

`tools/inspect_step.py file.step [preview.png]` prints a STEP file's face types and can render a preview.
